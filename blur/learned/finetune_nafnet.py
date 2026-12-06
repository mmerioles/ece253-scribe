#!/usr/bin/env python
"""Fine-tune NAFNet (GoPro-pretrained) on synthetic blurred/sharp handwriting pairs.

STATUS: this script was WRITTEN but NOT EXECUTED in the authoring environment,
which has no PyTorch, no GPU and no NAFNet checkout.  ``--help`` and the
argument parsing work without torch; everything else imports torch lazily.
Run ``--dry_run`` on a machine with torch + the NAFNet clone first: it builds
the model, runs one optimisation step on random tensors and exits.

Inputs
------
* ``--manifest``: the CSV written by ``scripts/build_synthetic_blur_dataset.py``
  (columns ``sharp_path, blur_path, ..., split``).  Rows with
  ``split == val`` form the validation set; everything else is training.
* ``--nafnet_repo``: path to a clone of https://github.com/megvii-research/NAFNet.
  The ``NAFNet`` class is imported from
  ``basicsr/models/archs/NAFNet_arch.py``.  We first try the normal package
  import; if ``basicsr/__init__.py`` cannot be imported (e.g. the generated
  ``version.py`` is missing because ``setup.py develop`` was not run), we fall
  back to registering lightweight namespace packages so only the arch files
  are executed.
* ``--pretrained``: GoPro checkpoint (``NAFNet-GoPro-width32.pth`` or
  ``NAFNet-GoPro-width64.pth`` from the NAFNet model zoo).  The file is a dict
  with a ``params`` key holding the state dict.

Architecture configs (from ``options/test/GoPro/NAFNet-width{32,64}.yml``)
------------------------------------------------------------------------
``width32``: img_channel=3, width=32, enc_blk_nums=[1, 1, 1, 28],
             middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1]
``width64``: img_channel=3, width=64, enc_blk_nums=[1, 1, 1, 28],
             middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1]

Training recipe
---------------
Paired random crops of ``--patch`` px (same crop in blur and sharp), random
horizontal/vertical flips and 90-degree rotations, ``PSNRLoss`` as in NAFNet
(``10/ln(10) * mean(ln(MSE + 1e-8))``) or L1 via ``--loss l1``, AdamW
(``betas=(0.9, 0.9)``, ``weight_decay=0`` as in the NAFNet GoPro config) with a
cosine schedule from ``--lr`` to ``--lr_min``, mixed precision optional,
checkpoint every epoch plus ``best.pth`` on validation PSNR.  Greyscale
handwriting images are replicated to 3 channels because the GoPro weights
expect RGB input.

Example
-------
    python scripts/finetune_nafnet.py \\
        --manifest data/synth_blur/manifest.csv \\
        --nafnet_repo ~/src/NAFNet --arch width32 \\
        --pretrained ~/ckpt/NAFNet-GoPro-width32.pth \\
        --epochs 20 --lr 1e-4 --patch 128 --batch 8 --out runs/nafnet_hw
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import time
import types
from pathlib import Path

# Block layouts transcribed from the NAFNet repo's GoPro test options.  width32
# is the configuration used for the paper's GoPro result; the width64 layout
# below MUST be confirmed against options/test/GoPro/NAFNet-width64.yml in the
# clone you use before loading NAFNet-GoPro-width64.pth (a mismatch shows up
# as missing/unexpected keys in load_state_dict, which this script treats as an
# error unless --allow_missing).
ARCH_CONFIGS = {
    "width32": dict(img_channel=3, width=32, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1]),
    "width64": dict(img_channel=3, width=64, enc_blk_nums=[1, 1, 1, 28], middle_blk_num=1, dec_blk_nums=[1, 1, 1, 1]),
}


# ---------------------------------------------------------------------------
# Argument parsing (torch-free)
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--manifest", help="CSV from build_synthetic_blur_dataset.py")
    ap.add_argument("--nafnet_repo", help="path to the NAFNet git clone")
    ap.add_argument("--arch", choices=sorted(ARCH_CONFIGS), default="width32")
    ap.add_argument("--pretrained", default="", help="GoPro .pth checkpoint (optional)")
    ap.add_argument("--allow_missing", action="store_true",
                    help="tolerate missing keys when loading --pretrained (default: error)")
    ap.add_argument("--resume", default="", help="resume from a checkpoint written by this script")
    ap.add_argument("--out", default="runs/nafnet_finetune", help="output directory")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_min", type=float, default=1e-7)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--patch", type=int, default=128, help="training crop size (px)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--loss", choices=["psnr", "l1"], default="psnr")
    ap.add_argument("--amp", action="store_true", help="use torch.autocast fp16 mixed precision -- NOT recommended: NAFNet overflows in fp16 (loss=nan, steps skipped)")
    ap.add_argument("--device", default="", help="cuda / cpu (default: auto)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_every", type=int, default=1, help="validate every N epochs")
    ap.add_argument("--max_val", type=int, default=0, help="cap on validation images (0 = all)")
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="build the model and run one step on random tensors, then exit",
    )
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# NAFNet import
# ---------------------------------------------------------------------------
def _stub_optional_basicsr_deps() -> None:
    """basicsr.utils imports lmdb (and friends) at package import time even
    though NAFNet's architecture never uses them; stub what is missing so a
    bare clone of the NAFNet repo works without its full requirements.txt."""
    import types
    for name in ("lmdb", "addict", "yapf"):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)


def load_nafnet_class(repo: str):
    """Return the ``NAFNet`` class from a NAFNet clone at ``repo``.

    Tries ``from basicsr.models.archs.NAFNet_arch import NAFNet`` first.  If
    that fails because ``basicsr``'s package ``__init__`` cannot be executed,
    installs namespace stand-ins for ``basicsr``, ``basicsr.models`` and
    ``basicsr.models.archs`` whose ``__path__`` points into the clone, so that
    only ``NAFNet_arch.py``, ``arch_util.py`` and ``local_arch.py`` run.
    """
    _stub_optional_basicsr_deps()
    repo_path = Path(repo).expanduser().resolve()
    if not (repo_path / "basicsr" / "models" / "archs" / "NAFNet_arch.py").exists():
        raise FileNotFoundError(
            f"{repo_path} does not look like a NAFNet clone "
            "(missing basicsr/models/archs/NAFNet_arch.py)"
        )
    if str(repo_path) not in sys.path:
        sys.path.insert(0, str(repo_path))
    try:
        from basicsr.models.archs.NAFNet_arch import NAFNet  # type: ignore

        return NAFNet
    except Exception as first_err:  # noqa: BLE001 - fall back to namespace import
        for name in ["basicsr.models.archs", "basicsr.models", "basicsr"]:
            sys.modules.pop(name, None)
        parts = ["basicsr", "models", "archs"]
        for i in range(1, len(parts) + 1):
            name = ".".join(parts[:i])
            mod = types.ModuleType(name)
            mod.__path__ = [str(repo_path.joinpath(*parts[:i]))]
            mod.__package__ = name
            sys.modules[name] = mod
        try:
            from basicsr.models.archs.NAFNet_arch import NAFNet  # type: ignore
        except Exception as second_err:  # noqa: BLE001
            raise ImportError(
                f"could not import NAFNet from {repo_path}: {first_err!r}; "
                f"namespace fallback also failed: {second_err!r}"
            ) from second_err
        return NAFNet


# ---------------------------------------------------------------------------
# torch-dependent pieces (defined inside a factory so --help works without torch)
# ---------------------------------------------------------------------------
def _torch_components():
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset

    try:
        import cv2
    except ImportError:  # pragma: no cover
        cv2 = None
    from PIL import Image

    def imread_rgb_float(path: str) -> np.ndarray:
        """Load an image as float32 RGB in [0, 1] (grey replicated to 3 ch)."""
        if cv2 is not None:
            im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if im is None:
                raise RuntimeError(f"cannot read {path}")
            if im.ndim == 2:
                im = np.stack([im] * 3, axis=-1)
            elif im.shape[2] == 4:
                im = im[..., :3]
            im = im[..., ::-1]  # BGR -> RGB
        else:
            im = np.asarray(Image.open(path).convert("RGB"))
        if im.dtype == np.uint16:
            return im.astype(np.float32) / 65535.0
        return im.astype(np.float32) / 255.0

    class PairedBlurDataset(Dataset):
        """Blurred/sharp pairs with identical random crops and flips."""

        def __init__(self, rows, patch: int | None, augment: bool):
            self.rows = rows
            self.patch = patch
            self.augment = augment

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            blur = imread_rgb_float(r["blur_path"])
            sharp = imread_rgb_float(r["sharp_path"])
            if blur.shape != sharp.shape:
                raise RuntimeError(f"shape mismatch for {r['blur_path']}")
            h, w = blur.shape[:2]
            if self.patch:
                p = self.patch
                if h < p or w < p:  # pad small line images with white
                    ph, pw = max(0, p - h), max(0, p - w)
                    blur = np.pad(blur, ((0, ph), (0, pw), (0, 0)), constant_values=1.0)
                    sharp = np.pad(sharp, ((0, ph), (0, pw), (0, 0)), constant_values=1.0)
                    h, w = blur.shape[:2]
                y = random.randint(0, h - p)
                x = random.randint(0, w - p)
                blur = blur[y : y + p, x : x + p]
                sharp = sharp[y : y + p, x : x + p]
            if self.augment:
                if random.random() < 0.5:
                    blur, sharp = blur[:, ::-1], sharp[:, ::-1]
                if random.random() < 0.5:
                    blur, sharp = blur[::-1], sharp[::-1]
                k = random.randint(0, 3)
                if k:
                    blur, sharp = np.rot90(blur, k), np.rot90(sharp, k)
            to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float()
            return to_t(blur), to_t(sharp)

    class PSNRLoss(nn.Module):
        """NAFNet's PSNR loss: ``10/ln(10) * mean_b ln(MSE_b + 1e-8)``."""

        def __init__(self, loss_weight: float = 1.0):
            super().__init__()
            self.loss_weight = loss_weight
            self.scale = 10.0 / math.log(10.0)

        def forward(self, pred, target):
            mse = ((pred - target) ** 2).mean(dim=(1, 2, 3))
            return self.loss_weight * self.scale * torch.log(mse + 1e-8).mean()

    def psnr_batch(pred, target) -> float:
        mse = ((pred.clamp(0, 1) - target) ** 2).mean(dim=(1, 2, 3))
        return float((-10.0 * torch.log10(mse + 1e-10)).mean())

    def pad_to_multiple(x, m: int = 32):
        """Reflect-pad H and W up to a multiple of ``m`` (NAFNet has 4 downsamplings)."""
        h, w = x.shape[-2:]
        ph = (m - h % m) % m
        pw = (m - w % m) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return x, (h, w)

    return types.SimpleNamespace(
        np=np,
        torch=torch,
        nn=nn,
        F=F,
        DataLoader=DataLoader,
        PairedBlurDataset=PairedBlurDataset,
        PSNRLoss=PSNRLoss,
        psnr_batch=psnr_batch,
        pad_to_multiple=pad_to_multiple,
    )


def read_manifest(path: str):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r.get("split", "train") != "val"]
    val = [r for r in rows if r.get("split", "train") == "val"]
    return train, val


def build_model(T, args):
    NAFNet = load_nafnet_class(args.nafnet_repo)
    model = NAFNet(**ARCH_CONFIGS[args.arch])
    if args.pretrained:
        ckpt = T.torch.load(args.pretrained, map_location="cpu")
        state = ckpt.get("params", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"loaded pretrained weights: {len(missing)} missing, {len(unexpected)} unexpected keys")
        if missing and not args.allow_missing:
            raise RuntimeError(
                f"{len(missing)} parameter(s) missing from {args.pretrained} (first: {missing[:3]}); "
                "check --arch against the checkpoint or pass --allow_missing"
            )
    return model


def save_ckpt(T, path: Path, model, opt, sched, epoch: int, best: float, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    T.torch.save(
        {
            "params": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "epoch": epoch,
            "best_psnr": best,
            "arch": args.arch,
            "args": vars(args),
        },
        path,
    )


def validate(T, model, loader, device) -> float:
    model.eval()
    tot, n = 0.0, 0
    with T.torch.no_grad():
        for blur, sharp in loader:
            blur, sharp = blur.to(device), sharp.to(device)
            x, (h, w) = T.pad_to_multiple(blur)
            out = model(x)[..., :h, :w]
            tot += T.psnr_batch(out, sharp) * blur.shape[0]
            n += blur.shape[0]
    model.train()
    return tot / max(n, 1)


def dry_run(T, args) -> int:
    device = args.device or ("cuda" if T.torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    model = build_model(T, args).to(device)
    crit = T.PSNRLoss() if args.loss == "psnr" else T.nn.L1Loss()
    opt = T.torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.9), weight_decay=args.weight_decay)
    x = T.torch.rand(2, 3, args.patch, args.patch, device=device)
    y = T.torch.rand(2, 3, args.patch, args.patch, device=device)
    with T.torch.autocast(device_type="cuda", enabled=args.amp and use_cuda):
        pred = model(x)
    loss = crit(pred.float(), y)  # loss in fp32, outside autocast
    loss.backward()
    opt.step()
    print(f"dry run OK: arch={args.arch} device={device} loss={float(loss):.4f}")
    return 0


def train(T, args) -> int:
    torch = T.torch
    random.seed(args.seed)
    T.np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows = read_manifest(args.manifest)
    if not train_rows:
        print("no training rows in manifest", file=sys.stderr)
        return 1
    if args.max_val:
        val_rows = val_rows[: args.max_val]
    train_ds = T.PairedBlurDataset(train_rows, patch=args.patch, augment=True)
    val_ds = T.PairedBlurDataset(val_rows, patch=None, augment=False)
    train_dl = T.DataLoader(
        train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True, pin_memory=use_cuda
    )
    val_dl = T.DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(2, args.workers))

    model = build_model(T, args).to(device)
    crit = T.PSNRLoss() if args.loss == "psnr" else T.nn.L1Loss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.9), weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_dl))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr_min)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and use_cuda)

    start_epoch, best = 0, -math.inf
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["params"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        best = float(ck.get("best_psnr", -math.inf))
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    log_path = out / "train_log.csv"
    new_log = not log_path.exists()
    with log_path.open("a", newline="") as logf:
        log = csv.writer(logf)
        if new_log:
            log.writerow(["epoch", "train_loss", "val_psnr", "lr", "seconds"])
        model.train()
        for epoch in range(start_epoch, args.epochs):
            t0 = time.time()
            running, nb, skipped = 0.0, 0, 0
            for blur, sharp in train_dl:
                blur, sharp = blur.to(device, non_blocking=True), sharp.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=args.amp and use_cuda):
                    pred = model(blur)
                # PSNR loss takes a log of the MSE: compute it in fp32 outside autocast
                loss = crit(pred.float(), sharp)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01)  # as in NAFNet options
                scaler.step(opt)
                scaler.update()
                if not math.isfinite(float(loss)):
                    skipped += 1
                    continue
                sched.step()
                running += float(loss)
                nb += 1
            train_loss = running / max(nb, 1)
            val_psnr = float("nan")
            if val_rows and ((epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs):
                val_psnr = validate(T, model, val_dl, device)
                if val_psnr > best:
                    best = val_psnr
                    save_ckpt(T, out / "best.pth", model, opt, sched, epoch, best, args)
            save_ckpt(T, out / "last.pth", model, opt, sched, epoch, best, args)
            lr_now = opt.param_groups[0]["lr"]
            dt = time.time() - t0
            log.writerow([epoch, f"{train_loss:.5f}", f"{val_psnr:.3f}", f"{lr_now:.3e}", f"{dt:.1f}"])
            logf.flush()
            skip_note = f" NON-FINITE LOSS on {skipped} batches (disable --amp)" if skipped else ""
            print(f"epoch {epoch+1}/{args.epochs} loss {train_loss:.4f} val_psnr {val_psnr:.2f} lr {lr_now:.2e} ({dt:.0f}s){skip_note}")
    print(f"done. best val PSNR {best:.2f} dB; checkpoints in {out}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        T = _torch_components()
    except ImportError as e:
        print(
            "This script needs PyTorch (and numpy/opencv or Pillow). "
            f"Import failed: {e}. Install torch, then re-run.",
            file=sys.stderr,
        )
        return 2
    if not args.nafnet_repo:
        print("--nafnet_repo is required", file=sys.stderr)
        return 2
    if args.dry_run:
        return dry_run(T, args)
    if not args.manifest:
        print("--manifest is required for training", file=sys.stderr)
        return 2
    return train(T, args)


if __name__ == "__main__":
    sys.exit(main())
