"""Fine-tune DE-GAN on synthetic bleed pairs with the authors' conditional-GAN objective.

    uv run bleed/learned/train.py --name my_run   # ~3000 steps from the official weights
    uv run bleed/learned/train.py --steps 20 --name smoke

Generator loss = MSE(D(G(x), x), 1) + 100 * BCE(G(x), y); discriminator loss =
MSE(D(y, x), 1) + MSE(D(G(x), x), 0); Adam(1e-4) for both, as in the authors'
train.py. Our additions: the BCE is weighted per pixel inside synthetic bleed
(synth.loss_weight), the generator rate decays by cosine to 10 %, and an
exponential moving average of the generator is what gets validated and saved. Nothing here reads bleed/inputs: the checkpoint is the last step.
The saved binarisation threshold (0.35) and inference long side (3000 px) are the
values chosen on development sheets 4 and 8; the best threshold on held-out
synthetic patches is only logged.
"""
import argparse
import copy
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth
from degan import WEIGHTS, Discriminator, Generator, device, enhance, load_generator

THRESHOLDS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def f_measure(pred_ink, true_ink):
    tp = np.logical_and(pred_ink, true_ink).sum()
    precision, recall = tp / max(1, pred_ink.sum()), tp / max(1, true_ink.sum())
    return 2 * precision * recall / max(1e-9, precision + recall), precision, recall


def feed(seed, batch, photo_fraction, workers=3, depth=12):
    """Background threads producing batches (NumPy/OpenCV release the GIL)."""
    out = queue.Queue(depth)

    def work(k):
        for item in synth.batches(seed * 1000 + k, batch, photo_fraction):
            out.put(item)

    synth.build_assets(), synth.iam_lines()  # load the caches once before threads race for them
    for k in range(workers):
        threading.Thread(target=work, args=(k,), daemon=True).start()
    while True:
        yield out.get()


def validation_set(count=160, seed=987654321):
    """Fixed synthetic photo patches never produced by the training seeds."""
    rng, assets, lines = np.random.default_rng(seed), synth.build_assets(), synth.iam_lines()
    items = [synth.photo_sample(rng, assets, lines)[:2] for _ in range(count)]
    return np.stack([i[0] for i in items])[:, None], np.stack([i[1] for i in items])[:, None]


@torch.no_grad()
def validate(generator, val, dibco):
    was_training = generator.training
    generator.eval()
    dev = next(generator.parameters()).device
    x, y = val
    prob = np.concatenate([generator(torch.from_numpy(x[i:i + 16]).to(dev)).cpu().numpy() for i in range(0, len(x), 16)])
    truth = y < 0.5
    synthetic = {t: f_measure(prob <= t, truth)[0] for t in THRESHOLDS}
    best = max(synthetic, key=synthetic.get)
    real = [f_measure(enhance(generator, gray) <= 0.5, ink)[0] for gray, ink in dibco]
    generator.train(was_training)
    return {'synthetic_f1_by_threshold': synthetic, 'threshold': best, 'synthetic_f1': synthetic[best],
            'hdibco2018_f1_at_0.5': float(np.mean(real))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--name', default='degan_bleed_retrained', help='saved as weights/<name>.pt')
    parser.add_argument('--threshold', type=float, default=0.35, help='binarisation threshold stored with the weights')
    parser.add_argument('--long-side', type=int, default=3000, help='inference resolution stored with the weights')
    parser.add_argument('--init', type=Path, default=WEIGHTS / 'degan_official_binarization.pt',
                        help="generator start; 'none' trains from scratch")
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--photo-fraction', type=float, default=0.7)
    parser.add_argument('--l1-weight', type=float, default=100.0, help='weight of the BCE term (authors: 100)')
    parser.add_argument('--every', type=int, default=500, help='validate every N steps')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ema', type=float, default=0.998, help='decay of the averaged generator that is saved')
    parser.add_argument('--no-amp', action='store_true', help='full float32 (about 2.6x slower on Apple GPUs)')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    dev = device()
    amp = dev.type != 'cpu' and not args.no_amp
    generator = Generator().to(dev) if str(args.init) == 'none' else load_generator(args.init, dev)
    generator.train()
    discriminator = Discriminator().to(dev)
    ema = copy.deepcopy(generator).eval()  # averaged generator: what is validated and saved
    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr)
    val, dibco = validation_set(), synth.dibco_pairs(synth.DIBCO_VAL)
    log = {'args': {k: str(v) for k, v in vars(args).items()}, 'device': str(dev), 'history': []}
    log['history'].append({'step': 0, **validate(generator, val, dibco)})
    print(json.dumps(log['history'][-1]), flush=True)

    start, sums = time.time(), np.zeros(3)
    for step, (x, y, w) in enumerate(feed(args.seed, args.batch, args.photo_fraction), 1):
        x, y, w = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev), torch.from_numpy(w).to(dev)
        for group in opt_g.param_groups:  # cosine decay to 10 % of the starting rate
            group['lr'] = args.lr * (0.55 + 0.45 * np.cos(np.pi * (step - 1) / args.steps))
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            logits = generator(x, logits=True)
            fake = torch.sigmoid(logits)
            real_score, fake_score = discriminator(y, x).float(), discriminator(fake.detach(), x).float()
        loss_d = F.mse_loss(real_score, torch.ones_like(real_score)) + F.mse_loss(fake_score, torch.zeros_like(fake_score))
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()

        for p in discriminator.parameters():
            p.requires_grad_(False)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
            score = discriminator(fake, x).float()
        adversarial = F.mse_loss(score, torch.ones_like(score))
        bce = F.binary_cross_entropy_with_logits(logits.float(), y, weight=w)  # weighted BCE(sigmoid(logits), y)
        opt_g.zero_grad(set_to_none=True)
        (adversarial + args.l1_weight * bce).backward()
        opt_g.step()
        with torch.no_grad():
            for average, live in zip(ema.parameters(), generator.parameters()):
                average.lerp_(live, 1 - args.ema)
        for p in discriminator.parameters():
            p.requires_grad_(True)

        sums += (loss_d.item(), adversarial.item(), bce.item())
        if step % 50 == 0:
            d, a, b = sums / 50
            sums[:] = 0
            print(f'step {step}/{args.steps}  D {d:.3f}  G_adv {a:.3f}  BCE {b:.4f}  {(time.time() - start) / step:.2f}s/step', flush=True)
        if step % args.every == 0 or step == args.steps:
            log['history'].append({'step': step, **validate(ema, val, dibco)})
            print(json.dumps(log['history'][-1]), flush=True)
        if step >= args.steps:
            break

    final = log['history'][-1]
    log.update(threshold=args.threshold, long_side=args.long_side, synthetic_threshold=final['threshold'], minutes=(time.time() - start) / 60)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save({'generator': ema.state_dict(), 'threshold': args.threshold, 'long_side': args.long_side}, WEIGHTS / f'{args.name}.pt')
    torch.save(discriminator.state_dict(), WEIGHTS / f'{args.name}.discriminator.pt')
    (WEIGHTS / f'{args.name}.json').write_text(json.dumps(log, indent=2), encoding='utf-8')
    print(f"Saved {WEIGHTS / f'{args.name}.pt'}; threshold {args.threshold}, long side {args.long_side} px")


if __name__ == '__main__':
    main()
