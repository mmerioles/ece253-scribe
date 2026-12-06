"""Restore blurred page photos with a (fine-tuned) NAFNet and write them next to
the originals as ``<stem>__nafnet.jpg`` (+ copies of ``.txt`` / ``.boxes.json``)
so ``uv run main.py blur`` scores them like every other method.

Pre-processing mirrors the classical v2 pipeline so the two branches are
compared on equal footing: the photo is downscaled to ``--work`` px on the long
side, converted to grayscale, contrast-normalised per page (paper -> 1, ink ->
0 from robust percentiles of the page interior) and fed as a 3-channel image.
Inference is tiled (``--tile`` px with ``--overlap`` px blending, each tile
padded to a multiple of 32) so a 2800-px page fits in a few GB of GPU memory.
The output is upscaled to ``--out_long`` px like the ``__l0v2`` files.

Run on a Colab T4 on Dec 3-6 (see README.md); ``restore_gray`` is the in-memory
entry point used by blur/removers.py. ``--selftest`` runs the tiling and
padding code on a random array with an identity "model" and needs numpy only.

    python blur/learned/restore_with_nafnet.py --nafnet_repo NAFNet \
        --ckpt runs/nafnet_lines/best.pth --arch width32 \
        blur/inputs/justin_p*_blur_*.jpg
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

NAME = re.compile(r"^(?P<writer>[a-z]+)_(?P<page>p\d+)_(?P<cond>[a-z_]+?)(?:__(?P<method>[a-z0-9]+))?$")


# ----------------------------------------------------------------------------- image prep
def load_gray(path: Path, work: int) -> tuple[np.ndarray, tuple[int, int]]:
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    W, H = img.size
    s = min(1.0, work / max(W, H))
    g = np.asarray(img.resize((round(W * s), round(H * s)), Image.LANCZOS), dtype=np.float32) / 255.0
    return g, (W, H)


def normalise(g: np.ndarray, inset: float = 0.08) -> tuple[np.ndarray, float, float]:
    """Paper -> 1, ink -> 0 from robust percentiles of the page interior."""
    h, w = g.shape
    core = g[int(inset * h): int((1 - inset) * h), int(inset * w): int((1 - inset) * w)]
    paper = float(np.percentile(core, 70))
    ink = float(np.percentile(core, 3))
    contrast = max(paper - ink, 0.05)
    return np.clip((g - (paper - contrast)) / contrast, 0, 1), paper, contrast


def pad_to_multiple(x: np.ndarray, m: int = 32) -> tuple[np.ndarray, tuple[int, int]]:
    """Reflect-pad HxW(xC) so H and W are multiples of m. Returns (padded, (ph, pw))."""
    h, w = x.shape[:2]
    ph, pw = (-h) % m, (-w) % m
    pads = [(0, ph), (0, pw)] + [(0, 0)] * (x.ndim - 2)
    return np.pad(x, pads, mode="reflect"), (ph, pw)


def tiled_apply(fn, img: np.ndarray, tile: int = 512, overlap: int = 64) -> np.ndarray:
    """Run ``fn`` (HxWx3 float -> HxWx3 float) over overlapping tiles with a
    linear blending window. Each tile is padded to a multiple of 32."""
    h, w, _ = img.shape
    out = np.zeros_like(img)
    wsum = np.zeros((h, w, 1), dtype=np.float32)
    step = max(tile - overlap, 1)
    ys = sorted(set(list(range(0, max(h - tile, 0) + 1, step)) + [max(h - tile, 0)]))
    xs = sorted(set(list(range(0, max(w - tile, 0) + 1, step)) + [max(w - tile, 0)]))

    def ramp(n: int, lo_edge: bool, hi_edge: bool) -> np.ndarray:
        """Linear fade-in/out over ``overlap`` px, except on sides that touch
        the image border (where no other tile contributes)."""
        r = np.ones(n, dtype=np.float32)
        if overlap <= 0 or n <= 2 * overlap:
            return r
        t = np.linspace(1.0 / overlap, 1, overlap, dtype=np.float32)
        if not lo_edge:
            r[:overlap] = t
        if not hi_edge:
            r[-overlap:] = t[::-1]
        return r

    for y in ys:
        for x in xs:
            crop = img[y: y + tile, x: x + tile]
            ch, cw = crop.shape[:2]
            padded, (ph, pw) = pad_to_multiple(crop)
            res = fn(padded)[:ch, :cw]
            wnd = (ramp(ch, y == 0, y + ch >= h)[:, None] * ramp(cw, x == 0, x + cw >= w)[None, :])[..., None]
            out[y: y + ch, x: x + cw] += res * wnd
            wsum[y: y + ch, x: x + cw] += wnd
    return out / np.maximum(wsum, 1e-6)


# ----------------------------------------------------------------------------- model
def load_model(nafnet_repo: Path, arch: str, ckpt: Path, device: str):
    import torch
    from finetune_nafnet import ARCH_CONFIGS, load_nafnet_class

    NAFNet = load_nafnet_class(nafnet_repo)
    model = NAFNet(**ARCH_CONFIGS[arch])
    state = torch.load(ckpt, map_location="cpu")
    if isinstance(state, dict):
        for key in ("params", "model", "state_dict"):
            if key in state:
                state = state[key]
                break
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"[warn] load_state_dict: {len(missing)} missing / {len(unexpected)} unexpected keys")
    model.eval().to(device)

    @torch.no_grad()
    def fn(tile_np: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(tile_np.transpose(2, 0, 1)))[None].to(device)
        y = model(x).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)
        return y

    return fn


def identity_fn(tile_np: np.ndarray) -> np.ndarray:
    return tile_np


# ----------------------------------------------------------------------------- main
def restore_gray(g_full: np.ndarray, fn, work: int = 1400, tile: int = 512, overlap: int = 64):
    """In-memory core: grayscale float page in [0, 1] (any size) -> (restored
    page in [0, 1] at the ``work`` resolution, paper level, ink contrast)."""
    H, W = g_full.shape
    s = min(1.0, work / max(W, H))
    g = cv2.resize(g_full.astype(np.float32), (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else g_full.astype(np.float32)
    g_n, paper, contrast = normalise(g)
    rgb = np.repeat(g_n[..., None], 3, axis=2).astype(np.float32)
    y = tiled_apply(fn, rgb, tile=tile, overlap=overlap)
    return np.clip(y.mean(axis=2), 0, 1), paper, contrast


def restore_one(path: Path, fn, args) -> dict:
    t0 = time.time()
    g, (W, H) = load_gray(path, args.work)
    out, paper, contrast = restore_gray(g, fn, work=args.work, tile=args.tile, overlap=args.overlap)
    s = args.out_long / max(out.shape)
    out_img = Image.fromarray((out * 255).round().astype(np.uint8)).resize(
        (round(out.shape[1] * s), round(out.shape[0] * s)), Image.LANCZOS)
    stem = f"{path.stem}__{args.tag}"
    out_path = path.with_name(stem + ".jpg")
    out_img.save(out_path, quality=95)
    for suf in (".txt", ".boxes.json"):
        src = path.with_suffix(suf)
        if src.exists():
            shutil.copyfile(src, path.with_name(stem + suf))
    rec = dict(photo=path.name, out=out_path.name, out_size=f"{out_img.width}x{out_img.height}",
               paper=round(paper, 3), contrast=round(contrast, 3), seconds=round(time.time() - t0, 1))
    print(" ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
    return rec


def selftest() -> int:
    rng = np.random.default_rng(0)
    img = rng.random((700, 530, 3), dtype=np.float32)
    out = tiled_apply(identity_fn, img, tile=256, overlap=32)
    err = float(np.abs(out - img).max())
    p, (ph, pw) = pad_to_multiple(img[:33, :65])
    assert p.shape[0] % 32 == 0 and p.shape[1] % 32 == 0 and (ph, pw) == (31, 31), p.shape
    assert err < 1e-5, err
    g = rng.random((300, 200), dtype=np.float32) * 0.5 + 0.3
    n, paper, c = normalise(g)
    assert 0 <= n.min() and n.max() <= 1 and 0.05 <= c <= 1
    print(f"selftest ok: tiled identity max err {err:.2e}, pad -> {p.shape}, normalise paper={paper:.2f} contrast={c:.2f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="*", type=Path)
    ap.add_argument("--nafnet_repo", type=Path, default=Path("NAFNet"))
    ap.add_argument("--ckpt", type=Path, default=None, help="fine-tuned .pth (or GoPro .pth for zero-shot)")
    ap.add_argument("--arch", default="width32", choices=["width32", "width64"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="nafnet", help="output suffix: <stem>__<tag>.jpg")
    ap.add_argument("--work", type=int, default=1400, help="long side fed to the network")
    ap.add_argument("--out_long", type=int, default=2800, help="long side of the written image (matches __l0v2)")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--identity", action="store_true", help="skip the network (pre-processing only; debugging)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    photos = [p for p in args.photos if NAME.match(p.stem) and "__" not in p.stem]
    if not photos:
        ap.error("no original photos given (names like justin_p01_blur_motion_mild.jpg)")
    if args.identity:
        fn = identity_fn
    else:
        if args.ckpt is None:
            ap.error("--ckpt is required unless --identity")
        fn = load_model(args.nafnet_repo, args.arch, args.ckpt, args.device)
    recs = [restore_one(p, fn, args) for p in photos]
    if args.csv:
        import csv
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0]))
            w.writeheader()
            w.writerows(recs)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
