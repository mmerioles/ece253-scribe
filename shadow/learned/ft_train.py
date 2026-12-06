"""Fine-tune BEDSR-Net on synthetic shadows over handwriting fonts plus real Jung pairs (FINETUNE_PLAN.md).

Starts from the pretrained Jung weights (hash-checked, weights_only loads); the repo's own training scripts
are never run.
  stage a  BE-Net: L1 on the clean paper colour.
  stage b  SR-Net generator with BE-Net frozen: L1, or L1 + gan * GAN with a discriminator.
L1 is the default because the repo's training never gave G a GAN gradient (its GAN term used
D(fake.detach())) and fed D's sigmoid into BCEWithLogitsLoss, which saturated the pretrained D (logits
about +-60). With --gan > 0, D is scored on its logits and starts fresh by default.

Checkpoints every --ckpt-every iterations; re-running the same command resumes, and --max-hours stops
cleanly. Validation is PSNR on fixed synthetic crops and whole 2048x1536 pages in held-out fonts; the best
page-PSNR weights go to <out>/weights/ with a SHA-256 manifest (read by run_bedsr.py --weights).

    python -I ft_train.py --name ft1                 # both stages
    python -I ft_train.py --name ft1 --preview 24    # only write example training pairs
    python -I ft_train.py --name t --selftest        # a few iterations of everything
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))            # ft_data; DataLoader workers need it too
import ft_data as fd  # noqa: E402

D_SHA = "716a0a4c170ac32bcd9b3b9e7db358e5c186176e98507b05742a1e4dbf40cb00"   # pretrained_d_srnet.prm

_spec = importlib.util.spec_from_file_location("run_bedsr", HERE / "run_bedsr.py")
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)


def build(bedsr, device, d_init="fresh"):
    rb.verify_files(bedsr)
    dpath = bedsr / "weights" / "pretrained_d_srnet.prm"
    if rb.sha256(dpath) != D_SHA:
        sys.exit(f"{dpath}: missing or modified (run setup_bedsr.sh)")
    m = rb.import_bedsr_models(bedsr / "repo" / "libs" / "models")
    benet, gen, disc = m.BENet(3, 3), m.Generator(7, 3), m.Discriminator(6)
    benet.load_state_dict(rb.load_state_dict(bedsr / "weights" / "pretrained_benet.prm"), strict=True)
    gen.load_state_dict(rb.load_state_dict(bedsr / "weights" / "pretrained_g_srnet.prm"), strict=True)
    if d_init == "pretrained":
        disc.load_state_dict(rb.load_state_dict(dpath), strict=True)
    for mod in gen.modules():                    # see run_bedsr.build_models
        if isinstance(mod, torch.nn.ConvTranspose2d):
            mod.output_padding = (0, 0)
    return benet.to(device), gen.to(device), disc.to(device)


def d_logits(disc, inp):
    """Discriminator.forward without its final sigmoid."""
    x = disc.Cv3(disc.Cv2(disc.Cv1(disc.Cv0(inp))))
    return disc.Cv4.conv(disc.Cv4.before(x))


def benet_inputs(benet, x):
    """rb.benet_colour_and_cam for a whole batch (exact: BE-Net has no BatchNorm) -> (SR-Net input, colour)."""
    with torch.no_grad():
        feats = benet.features(x)
    feats.requires_grad_(True)
    with torch.enable_grad():
        score = benet.classifier(torch.flatten(benet.global_maxpool(feats), 1))
        idx = torch.softmax(score, 1).argmax(1)
        (grad,) = torch.autograd.grad(score.gather(1, idx[:, None]).sum(), feats)
    with torch.no_grad():
        alpha = grad.mean((2, 3))
        del grad
        cam = F.relu(torch.einsum("bchw,bc->bhw", feats, alpha))[:, None]
        lo = cam.amin((2, 3), keepdim=True)
        hi = cam.amax((2, 3), keepdim=True)
        cam = torch.nan_to_num((cam - lo) / (hi - lo), nan=0.0)
        att = torch.nan_to_num((cam - 0.5) / 0.5, nan=0.0)
        bg = score.detach()[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
    return torch.cat([x, att, bg], 1), score.detach()


class FromIndex(torch.utils.data.Sampler):
    def __init__(self, start):
        self.start = start

    def __iter__(self):
        i = self.start
        while True:
            yield i
            i += 1


def loader(ds, batch, start_iter, workers):
    return iter(torch.utils.data.DataLoader(
        ds, batch_size=batch, sampler=FromIndex(start_iter * batch), num_workers=workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0, drop_last=True))


def make_batch(it, syn_it, jung_it, device, seed):
    """Synthetic crops, shadowed on the device, plus real Jung crops; values in [0, 1]."""
    s = next(syn_it)
    clean = s["clean"].to(device, non_blocking=True)
    g = torch.Generator(device=device).manual_seed(seed * 1_000_003 + it)
    obs = fd.synth_shadow(clean, g)
    paper = s["paper"].to(device)
    if jung_it is not None:
        j = next(jung_it)
        obs = torch.cat([obs, j["obs"].to(device)])
        clean = torch.cat([clean, j["clean"].to(device)])
        paper = torch.cat([paper, j["paper"].to(device)])
    return obs, clean, paper


def psnr(a, b):
    lum = torch.tensor([0.299, 0.587, 0.114], device=a.device).view(1, 3, 1, 1)
    mse = (((a - b) * lum).sum(1) ** 2).mean((1, 2))
    return (10 * torch.log10(1 / mse.clamp_min(1e-10))).mean().item()


def to_u8(t):
    return (t.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


class Val:
    """Fixed synthetic validation set: 64 crops and 4 whole pages in held-out fonts."""

    def __init__(self, device, n_crops=64, n_pages=4, page_hw=(2048, 1536)):
        ds = fd.FontCrops("val", seed=12345)
        clean = torch.stack([ds[i]["clean"] for i in range(n_crops)]).to(device)
        self.crops = (fd.synth_shadow(clean, torch.Generator(device=device).manual_seed(777)), clean)
        self.pages = []
        for k in range(n_pages):
            page, _ = fd.render_page(1000 + k, page_hw, "val")
            c = torch.from_numpy(page.transpose(2, 0, 1))[None].to(device)
            self.pages.append((fd.synth_shadow(c, torch.Generator(device=device).manual_seed(900 + k)), c))

    @torch.no_grad()
    def run(self, benet, gen, out_png=None):
        gen.eval()
        obs, clean = self.crops
        outs = []
        for i in range(0, len(obs), 16):
            inp, _ = benet_inputs(benet, obs[i:i + 16] * 2 - 1)
            outs.append((gen(inp) * 0.5 + 0.5).clamp(0, 1))
        res = {"crop_psnr_in": psnr(obs, clean), "crop_psnr": psnr(torch.cat(outs), clean)}
        pin, pout, shown = [], [], []
        for o, c in self.pages:
            inp, _ = benet_inputs(benet, o * 2 - 1)
            y = (gen(inp) * 0.5 + 0.5).clamp(0, 1)
            pin.append(psnr(o, c))
            pout.append(psnr(y, c))
            shown.append(torch.cat([o, y, c], 3))
        res["page_psnr_in"], res["page_psnr"] = float(np.mean(pin)), float(np.mean(pout))
        if out_png is not None:
            a = to_u8(torch.cat(shown[:2], 2)[0])
            Image.fromarray(a).resize((a.shape[1] // 4, a.shape[0] // 4), Image.LANCZOS).save(out_png)
        gen.train()
        return res


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def export_weights(out, benet_sd, gen_sd, info):
    wdir = out / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    save_atomic(benet_sd, wdir / "benet.pt")
    save_atomic(gen_sd, wdir / "g_srnet.pt")
    man = dict(info, sha256={f: rb.sha256(wdir / f) for f in ("benet.pt", "g_srnet.pt")})
    (wdir / "manifest.json").write_text(json.dumps(man, indent=2))
    return man


def cpu_sd(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def log_row(path, **kw):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kw))
        if new:
            w.writeheader()
        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in kw.items()})


def cosine_lr(base, it, total, warmup=200, floor=0.01):
    if it < warmup:
        return base * (it + 1) / warmup
    t = (it - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def data_iters(args, start, seed):
    nj = int(round(args.batch * args.jung_frac))
    syn = loader(fd.FontCrops("train", seed=seed), args.batch - nj, start, args.workers)
    jung = loader(fd.JungPairs("train", seed=seed + 1), nj, start, max(1, args.workers // 4)) if nj else None
    return syn, jung


def stage_a(args, out, benet, device, deadline):
    ck = out / "ckpt_a.pt"
    opt = torch.optim.Adam(benet.parameters(), lr=args.lr_a)
    start = 0
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=True)
        benet.load_state_dict(st["benet"])
        opt.load_state_dict(st["opt"])
        start = st["it"]
        print(f"stage a: resumed at {start}", flush=True)
    if start >= args.iters_a:
        return
    syn, jung = data_iters(args, start, args.seed)
    benet.train().requires_grad_(True)
    t0 = t_last = time.time()
    for it in range(start, args.iters_a):
        for gr in opt.param_groups:
            gr["lr"] = cosine_lr(args.lr_a, it, args.iters_a)
        obs, clean, paper = make_batch(it, syn, jung, device, args.seed)
        loss = F.l1_loss(benet(obs * 2 - 1), paper * 2 - 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (it + 1) % args.log_every == 0 or it == start:
            dt = (time.time() - t_last) / (args.log_every if it > start else 1)
            t_last = time.time()
            print(f"[a {it + 1:5d}/{args.iters_a}] L1(colour) {loss.item():.4f}  {dt:.3f} s/it", flush=True)
            log_row(out / "log_a.csv", it=it + 1, l1=loss.item(), s_per_it=dt, lr=opt.param_groups[0]["lr"])
        done = it + 1 == args.iters_a
        if (it + 1) % args.ckpt_every == 0 or done or time.time() > deadline:
            save_atomic(dict(benet=benet.state_dict(), opt=opt.state_dict(), it=it + 1), ck)
            if time.time() > deadline and not done:
                print("stage a: time budget reached, stopping after checkpoint", flush=True)
                return
    print(f"stage a done in {(time.time() - t0) / 60:.1f} min", flush=True)


def stage_b(args, out, benet, gen, disc, device, deadline, val):
    ck = out / "ckpt_b.pt"
    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.999))
    start, best = 0, -1.0
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=True)
        gen.load_state_dict(st["gen"])
        disc.load_state_dict(st["disc"])
        opt_g.load_state_dict(st["opt_g"])
        opt_d.load_state_dict(st["opt_d"])
        start, best = st["it"], st["best"]
        print(f"stage b: resumed at {start} (best val page PSNR {best:.2f} dB)", flush=True)
    if start >= args.iters_b:
        return
    benet.eval().requires_grad_(False)
    gen.train()
    disc.train()
    syn, jung = data_iters(args, start, args.seed + 10)
    bce = torch.nn.BCEWithLogitsLoss()

    def validate(it):
        r = val.run(benet, gen, out / f"val_it{it:07d}.png")
        log_row(out / "val_b.csv", it=it, **r)
        print(f"[val {it}] {json.dumps({k: round(v, 2) for k, v in r.items()})}", flush=True)
        return r

    if start == 0:                               # baseline: the pretrained G
        validate(0)
    t0 = t_last = time.time()
    for it in range(start, args.iters_b):
        for o, base in ((opt_g, args.lr_g), (opt_d, args.lr_d)):
            for gr in o.param_groups:
                gr["lr"] = cosine_lr(base, it, args.iters_b)
        obs, clean, _ = make_batch(it, syn, jung, device, args.seed + 10)
        x, gt = obs * 2 - 1, clean * 2 - 1
        inp, _ = benet_inputs(benet, x)
        fake = gen(inp)
        l_d = torch.zeros((), device=device)
        l_gan = torch.zeros((), device=device)
        if args.gan > 0:
            disc.requires_grad_(True)
            d_real = d_logits(disc, torch.cat([x, gt], 1))
            d_fake = d_logits(disc, torch.cat([x, fake.detach()], 1))
            l_d = bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake))
            opt_d.zero_grad(set_to_none=True)
            l_d.backward()
            opt_d.step()
            disc.requires_grad_(False)
            d_g = d_logits(disc, torch.cat([x, fake], 1))
            l_gan = bce(d_g, torch.ones_like(d_g))
        l_l1 = F.l1_loss(fake, gt)
        loss_g = l_l1 + args.gan * l_gan
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        if (it + 1) % args.log_every == 0 or it == start:
            dt = (time.time() - t_last) / (args.log_every if it > start else 1)
            t_last = time.time()
            eta = dt * (args.iters_b - it - 1) / 3600
            print(f"[b {it + 1:6d}/{args.iters_b}] L1 {l_l1.item():.4f}  GAN {l_gan.item():.3f}  "
                  f"D {l_d.item():.3f}  {dt:.3f} s/it  ETA {eta:.2f} h", flush=True)
            log_row(out / "log_b.csv", it=it + 1, l1=l_l1.item(), gan=l_gan.item(), d=l_d.item(), s_per_it=dt,
                    lr=opt_g.param_groups[0]["lr"])
        done = it + 1 == args.iters_b
        stop = time.time() > deadline
        if (it + 1) % args.val_every == 0 or done or stop:
            r = validate(it + 1)
            if r["page_psnr"] > best:
                best = r["page_psnr"]
                man = export_weights(out, cpu_sd(benet), cpu_sd(gen),
                                     dict(name=args.name, it=it + 1, val=r,
                                          args={k: str(v) for k, v in vars(args).items()}))
                print(f"  new best page PSNR {best:.2f} dB -> {out / 'weights'} "
                      f"(g_srnet {man['sha256']['g_srnet.pt'][:12]})", flush=True)
        if (it + 1) % args.ckpt_every == 0 or done or stop:
            save_atomic(dict(gen=gen.state_dict(), disc=disc.state_dict(), opt_g=opt_g.state_dict(),
                             opt_d=opt_d.state_dict(), it=it + 1, best=best), ck)
            if stop and not done:
                print("stage b: time budget reached, stopping after checkpoint", flush=True)
                return
    print(f"stage b done in {(time.time() - t0) / 3600:.2f} h; best val page PSNR {best:.2f} dB", flush=True)


def preview(args, out, device):
    ds = fd.FontCrops("train", seed=args.seed)
    clean = torch.stack([ds[i]["clean"] for i in range(args.preview)]).to(device)
    obs = fd.synth_shadow(clean, torch.Generator(device=device).manual_seed(args.seed))
    j = fd.JungPairs("train", seed=args.seed + 1)
    js = [j[i] for i in range(4)]
    obs = torch.cat([obs, torch.stack([s["obs"] for s in js]).to(device)])
    clean = torch.cat([clean, torch.stack([s["clean"] for s in js]).to(device)])
    tiles = [torch.cat([o, c], 2) for o, c in zip(obs, clean)]     # observed | clean
    rows = [torch.cat(tiles[r * 4:(r + 1) * 4], 2) for r in range(len(tiles) // 4)]
    Image.fromarray(to_u8(torch.cat(rows, 1))).save(out / "preview_pairs.png")
    page, _ = fd.render_page(0, (2048, 1536), "val")
    c = torch.from_numpy(page.transpose(2, 0, 1))[None].to(device)
    o = fd.synth_shadow(c, torch.Generator(device=device).manual_seed(args.seed))
    a = to_u8(torch.cat([o, c], 3)[0])
    Image.fromarray(a).resize((a.shape[1] // 3, a.shape[0] // 3), Image.LANCZOS).save(out / "preview_page.png")
    print(f"wrote {out / 'preview_pairs.png'} and {out / 'preview_page.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune BEDSR-Net on synthetic handwriting shadows.")
    ap.add_argument("--name", default="ft1")
    ap.add_argument("--bedsr", type=Path, default=fd.BASE / "third_party" / "bedsr")
    ap.add_argument("--out", type=Path, default=None, help="default: <outputs>/bedsr_ft/<name>")
    ap.add_argument("--stage", choices=["a", "b", "all"], default="all")
    ap.add_argument("--iters-a", type=int, default=3000)
    ap.add_argument("--iters-b", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--jung-frac", type=float, default=0.2)
    ap.add_argument("--lr-a", type=float, default=1e-4)
    ap.add_argument("--lr-g", type=float, default=2e-4)
    ap.add_argument("--lr-d", type=float, default=2e-4)
    ap.add_argument("--gan", type=float, default=0.0, help="GAN weight (default 0 = L1 only; paper: 0.01)")
    ap.add_argument("--d-init", choices=["fresh", "pretrained"], default="fresh",
                    help="discriminator start when --gan > 0 (the pretrained D has saturated logits)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--max-hours", type=float, default=4.5, help="stop cleanly after this long")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preview", type=int, default=0, help="write N example pairs and exit")
    ap.add_argument("--selftest", action="store_true", help="tiny run of every step (minutes)")
    args = ap.parse_args()
    if args.selftest:
        args.iters_a, args.iters_b, args.batch, args.workers = 4, 6, 5, 0
        args.log_every = args.val_every = args.ckpt_every = 2
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        sys.exit("no CUDA GPU visible (run on a GPU node, or --device cpu for a selftest)")
    out = args.out or fd.BASE / "outputs" / "bedsr_ft" / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    try:                                         # TF32 for training speed
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        torch.backends.cuda.matmul.fp32_precision = "tf32"
    except AttributeError:
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    if args.preview:
        preview(args, out, device)
        return
    gpu = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
    print(f"torch {torch.__version__} on {device}{gpu}; output {out}", flush=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))
    deadline = time.time() + args.max_hours * 3600
    benet, gen, disc = build(args.bedsr, device, args.d_init)
    if args.stage in ("a", "all"):
        stage_a(args, out, benet, device, deadline)
    if args.stage in ("b", "all"):
        cka = out / "ckpt_a.pt"
        if cka.exists():
            benet.load_state_dict(torch.load(cka, map_location="cpu", weights_only=True)["benet"])
        else:
            print("note: no stage-a checkpoint, using pretrained BE-Net", flush=True)
        if time.time() < deadline:
            val = Val(device, n_crops=8 if args.selftest else 64, n_pages=1 if args.selftest else 4,
                      page_hw=(512, 512) if args.selftest else (2048, 1536))
            stage_b(args, out, benet, gen, disc, device, deadline, val)
    if not (out / "weights" / "manifest.json").exists():
        sys.exit("no exported weights (stage b did not reach a validation step)")
    print(f"weights: {out / 'weights'}", flush=True)


if __name__ == "__main__":
    main()
