"""BEDSR-Net inference on the 30 shadow photos (meant for the GPU cluster).

Model: IsHYuhi's unofficial PyTorch port of BEDSR-Net (Lin et al., CVPR 2020), see README.md. The model
classes are imported by file path from the files setup_bedsr.sh downloads; code and weights are checked
against pinned SHA-256 hashes, and weights load with torch.load(weights_only=True).

Per photo (as in the repo's demo): resize to the network size, BE-Net -> background colour and Grad-CAM
attention, SR-Net on cat[photo, attention, colour] -> output resized back to the photo
(--mode ratio: the network's paper gain is applied to the full-resolution photo instead).

Works in the repo (shadow/learned/) or in a flat cluster folder next to inputs/, third_party/, outputs/:
    python -I run_bedsr.py --selftest --name selftest_v1    # synthetic page only
    python -I run_bedsr.py --name v1 [--size 2048x1536] [--weights DIR --tag ft1 --mode ratio]
    python -I run_bedsr.py --name kligler --inputs DIR --pattern '.*\.jpg' --size long2048   # another dataset
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import re
import sys
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
BASE = HERE.parent if HERE.name == "learned" and (HERE.parent / "inputs").is_dir() else HERE
DEFAULT_BEDSR = BASE / "third_party" / "bedsr"
DEFAULT_INPUTS = BASE / "inputs"
DEFAULT_OUT = BASE / "outputs" / "bedsr"
DEFAULT_SIZES = ["1024x768", "full"]

CODE_SHA = {  # repo/libs/models at commit e9a90a8, read before the first import
    "__init__.py": "ee0d79689faea547f0b5af5c5f00533cf79595905d06ec305c11a9bc3d9cb725",
    "models.py": "cadfac56e3e7aba230a4e3980ecbd0da626599cbe61e7316ba3b40cca9fb5441",
    "cam.py": "3ff9c2c9c468ecdd61453c1227b6a9cead21d536773010b681f0274b322f830f",
    "fix_weight_dict.py": "3702bd4dcb1702c06bd23064721ef0c9434b4b026cc765021322cb8a641f9043",
}
WEIGHT_SHA = {
    "pretrained_benet.prm": "d6376410bec3e622cd252e57193cf91b6e0b6afac6691acdc04066b059f8a273",
    "pretrained_g_srnet.prm": "371cb61800f89e29f65749da12189fc7502558543efc1020caccc4a6c58a39ed",
}
PHOTO_RE = re.compile(r"sheet\d+_distorted\d+\.png")
SUMMARY_FIELDS = ["photo", "variant", "in_h", "in_w", "net_h", "net_w", "bg_r", "bg_g", "bg_b",
                  "cam_channel", "seconds", "peak_gpu_mib", "out_mean", "in_mean"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_files(bedsr, pretrained=True):
    checks = [(bedsr / "repo" / "libs" / "models" / f, h) for f, h in CODE_SHA.items()]
    if pretrained:
        checks += [(bedsr / "weights" / f, h) for f, h in WEIGHT_SHA.items()]
    bad = [str(p) for p, h in checks if not p.is_file() or sha256(p) != h]
    if bad:
        sys.exit("missing or modified BEDSR files (run shadow/learned/setup_bedsr.sh):\n  " + "\n  ".join(bad))
    return {p.name: h for p, h in checks}


def verify_finetuned(weights_dir):
    """Fine-tuned weights from ft_train.py, checked against the run's manifest.json."""
    man = json.loads((weights_dir / "manifest.json").read_text())
    for f in ("benet.pt", "g_srnet.pt"):
        p = weights_dir / f
        if not p.is_file() or sha256(p) != man["sha256"][f]:
            sys.exit(f"{p}: missing or does not match {weights_dir / 'manifest.json'}")
    return {f"ft/{k}": v for k, v in man["sha256"].items()}


def import_bedsr_models(models_dir):
    """Import repo/libs/models as the package 'bedsr_models' without touching sys.path."""
    spec = importlib.util.spec_from_file_location("bedsr_models", models_dir / "__init__.py",
                                                  submodule_search_locations=[str(models_dir)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["bedsr_models"] = pkg
    spec.loader.exec_module(pkg)
    return pkg.models


def load_state_dict(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    return OrderedDict((k[7:] if k.startswith("module.") else k, v) for k, v in sd.items())


def build_models(bedsr, device, weights_dir=None):
    m = import_bedsr_models(bedsr / "repo" / "libs" / "models")
    benet = m.BENet(in_channels=3, out_channels=3)
    gen = m.Generator(in_channels=7, out_channels=3)
    if weights_dir is None:
        wb, wg = bedsr / "weights" / "pretrained_benet.prm", bedsr / "weights" / "pretrained_g_srnet.prm"
    else:
        wb, wg = weights_dir / "benet.pt", weights_dir / "g_srnet.pt"
    benet.load_state_dict(load_state_dict(wb), strict=True)
    gen.load_state_dict(load_state_dict(wg), strict=True)
    # The port's CvTi passes `bias` positionally into output_padding, giving (False, False) == 0.
    # Store real ints so conv_transpose2d never sees bools.
    for mod in gen.modules():
        if isinstance(mod, torch.nn.ConvTranspose2d):
            assert not any(mod.output_padding), mod.output_padding
            mod.output_padding = (0, 0)
    benet.eval().requires_grad_(False)
    gen.eval().requires_grad_(False)
    return benet.to(device), gen.to(device)


def fp32_strict():
    """Plain fp32 (no TF32) so results don't depend on GPU defaults."""
    try:
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    except AttributeError:  # older torch
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def benet_colour_and_cam(benet, x):
    """BE-Net background colour and Grad-CAM on features[3], as the repo's GradCAM computes it.
    Gradients are taken w.r.t. the features only (all Grad-CAM needs), which saves memory."""
    with torch.no_grad():
        feats = benet.features(x)
    feats.requires_grad_(True)
    with torch.enable_grad():
        score = benet.classifier(torch.flatten(benet.global_maxpool(feats), 1))
        idx = int(torch.softmax(score, dim=1).argmax(dim=1))
        (grad,) = torch.autograd.grad(score[0, idx], feats)
    with torch.no_grad():
        alpha = grad.mean(dim=(2, 3)).view(1, -1, 1, 1)
        del grad
        cam = F.relu(F.conv2d(feats, alpha))
        cam = cam - cam.min()
        cam = cam / cam.max()  # NaN if flat; set to 0 later, like the repo
    return score.detach(), cam, idx


def parse_size(s):
    if s == "full":
        return "full"
    if s.startswith("long"):
        n = int(s[4:])
        if n % 256:
            raise argparse.ArgumentTypeError(f"--size {s}: the long side must be a multiple of 256")
        return ("long", n)
    h, w = (int(v) for v in s.lower().split("x"))
    if h % 256 or w % 256:
        raise argparse.ArgumentTypeError(f"--size {s}: H and W must be multiples of 256")
    return (h, w)


def net_size(size, shape):
    """("long", n): the image's long side goes to n and the short side to the nearest multiple of 256,
    so landscape and portrait pages keep their shape. Other sizes are used as given."""
    if size == "full" or size[0] != "long":
        return size
    n, (H, W) = size[1], shape[:2]
    short = max(256, round(min(H, W) * n / max(H, W) / 256) * 256)
    return (n, short) if H >= W else (short, n)


def variant_name(size, tag=None, mode="direct"):
    base = "bedsr" + (f"_{tag}" if tag else "")
    s = "full" if size == "full" else f"long{size[1]}" if size[0] == "long" else f"{size[0]}x{size[1]}"
    return f"{base}_{s}" + ("_ratio" if mode == "ratio" and size != "full" else "")


def _gauss(x, sigma):
    r = max(1, int(3 * sigma))
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).repeat(x.shape[1], 1)[:, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k[..., None, :], groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k[..., :, None], groups=x.shape[1])


def ratio_gain(x01, y01, sigma=3.0):
    """Per-channel gain y/x measured on paper pixels only and smoothed by normalised convolution (holes
    filled from a 4x wider kernel). Ink gets the gain of the paper around it, like the classical paper map."""
    lum = torch.tensor([0.299, 0.587, 0.114], device=x01.device).view(1, 3, 1, 1)
    w = (((y01 * lum).sum(1, keepdim=True) > 0.5) & ((x01 * lum).sum(1, keepdim=True) > 0.02)).float()
    gain = y01 / x01.clamp_min(1 / 255)
    num, den = _gauss(w * gain, sigma), _gauss(w, sigma)
    num4, den4 = _gauss(w * gain, 4 * sigma), _gauss(w, 4 * sigma)
    g = torch.where(den > 0.05, num / den.clamp_min(1e-6), num4 / den4.clamp_min(1e-6))
    fallback = (w * gain).sum((2, 3), keepdim=True) / w.sum((2, 3), keepdim=True).clamp_min(1)
    return torch.where((den <= 0.05) & (den4 <= 0.01), fallback.expand_as(g), g)


def run_one(benet, gen, rgb_u8, size, device, antialias, mode="direct"):
    H0, W0 = rgb_u8.shape[:2]
    x = torch.from_numpy(rgb_u8).to(device).permute(2, 0, 1)[None].float() / 255.0
    if size == "full":
        h, w = -(-H0 // 256) * 256, -(-W0 // 256) * 256
        x = F.pad(x, (0, w - W0, 0, h - H0), mode="replicate")
    else:
        h, w = size
        # the repo resizes with cv2 INTER_LINEAR, i.e. no antialiasing
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False, antialias=antialias)
    x = (x - 0.5) / 0.5

    colour, cam, idx = benet_colour_and_cam(benet, x)
    with torch.no_grad():
        att = torch.nan_to_num((cam - 0.5) / 0.5, nan=0.0)
        bg = colour.view(1, 3, 1, 1).expand(1, 3, h, w)
        y01 = (gen(torch.cat([x, att, bg], dim=1)) * 0.5 + 0.5).clamp(0, 1)
        if size == "full":
            y_photo = y01[..., :H0, :W0]
            cam = cam[..., :H0, :W0]
        elif mode == "ratio":
            g = F.interpolate(ratio_gain(x * 0.5 + 0.5, y01), size=(H0, W0), mode="bilinear", align_corners=False)
            full = torch.from_numpy(rgb_u8).to(device).permute(2, 0, 1)[None].float() / 255.0
            y_photo = (full * g).clamp(0, 1)
            del full, g
        else:
            y_photo = F.interpolate(y01, size=(H0, W0), mode="bicubic", align_corners=False).clamp(0, 1)

    def to_u8(t):
        return (t[0].permute(1, 2, 0) * 255).round().to(torch.uint8).cpu().numpy()

    return {
        "photo": to_u8(y_photo),
        "model_res": None if size == "full" or mode == "ratio" else to_u8(y01),
        "attention": to_u8(torch.nan_to_num(cam, nan=0.0))[..., 0],
        "net_hw": (h, w), "bg": ((colour[0] * 0.5 + 0.5) * 255).tolist(), "cam_channel": idx,
    }


def find_photos(inputs, only=None, limit=None, pattern=PHOTO_RE):
    photos = sorted(p for p in inputs.rglob("*") if pattern.fullmatch(p.name))
    names = [p.name for p in photos]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        sys.exit(f"same photo name in several places under {inputs}: {dups}")
    if only:
        photos = [p for p in photos if p.stem in only]
    return photos[:limit] if limit else photos


def save_png(path, arr, icc=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr)
    img.save(path, icc_profile=icc) if icc else img.save(path)


def env_info(device, hashes, args):
    info = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "numpy": np.__version__,
        "device": str(device),
        "file_sha256": hashes,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        info.update(gpu=torch.cuda.get_device_name(device), capability=f"sm_{major}{minor}",
                    arch_list=torch.cuda.get_arch_list(),
                    gpu_mem_gib=round(torch.cuda.get_device_properties(device).total_memory / 2**30, 1))
    return info


def check_arch(info):
    """Stop early if this torch build has neither kernels nor PTX for the GPU.
    (torch 2.14.1 x86_64: cu126 covers sm_50-90, e.g. the A40; cu130 covers sm_75-120.)"""
    cap = info.get("capability")
    if not cap or cap in info["arch_list"]:
        return
    num = lambda s: int(re.match(r"(?:sm|compute)_(\d+)", s).group(1))  # noqa: E731
    if any(a.startswith("compute_") and num(a) <= num(cap) for a in info["arch_list"]):
        print(f"note: no native kernels for {cap}; using PTX JIT (first call is slow)", flush=True)
        return
    sys.exit(f"torch {torch.__version__} has no kernels for the {info['gpu']} ({cap}); "
             f"it supports {' '.join(info['arch_list'])}. Install a build that includes {cap}.")


def synthetic_page(h=1300, w=1000, seed=0):
    """Off-white paper, dark pseudo-handwriting, a soft cast shadow on the left."""
    rng = np.random.default_rng(seed)
    page = np.ones((h, w, 3), np.float32) * np.array([232, 226, 214], np.float32)
    for row in range(120, h - 100, 95):
        x = 80
        while x < w - 120:
            sw, sh = int(rng.integers(8, 40)), int(rng.integers(18, 40))
            y0 = row + int(rng.integers(-6, 6))
            page[y0:y0 + sh, x:x + 3] = (40, 45, 70)
            page[y0 + sh // 2:y0 + sh // 2 + 3, x:x + sw] = (40, 45, 70)
            x += sw + int(rng.integers(6, 30))
    yy, xx = np.mgrid[0:h, 0:w]
    edge = 0.55 * w + 0.15 * (yy - h / 2)
    shade = 1.0 - 0.55 / (1.0 + np.exp((xx - edge) / 25.0))
    return np.clip(page * shade[..., None], 0, 255).astype(np.uint8)


def selftest(benet, gen, sizes, device, args, out):
    page = synthetic_page()
    save_png(out / "selftest_input.png", page)
    for size in sizes + [(256, 256)]:
        t0 = time.time()
        r = run_one(benet, gen, page, net_size(size, page.shape), device, args.antialias, args.mode)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        y = r["photo"]
        assert y.shape == page.shape and y.dtype == np.uint8, (y.shape, y.dtype)
        left, right = slice(None, page.shape[1] // 3), slice(-page.shape[1] // 3, None)
        var = variant_name(size, args.tag, args.mode)
        save_png(out / f"selftest_{var}.png", y)
        print(f"selftest {var:<16} net {r['net_hw']}  {time.time() - t0:6.2f}s  bg {[round(v) for v in r['bg']]}  "
              f"shadow-side mean {page[:, left].mean():.0f}->{y[:, left].mean():.0f}  "
              f"lit-side mean {page[:, right].mean():.0f}->{y[:, right].mean():.0f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="BEDSR-Net inference on the shadow photos.")
    ap.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    ap.add_argument("--bedsr", type=Path, default=DEFAULT_BEDSR)
    ap.add_argument("--name", help="run name: output goes to outputs/bedsr/<name> (default: a timestamp)")
    ap.add_argument("--out", type=Path, help="explicit output folder (overrides --name)")
    ap.add_argument("--size", action="append", type=parse_size,
                    help="1024x768 | full | HxW | longN (long side N, aspect kept); repeatable")
    ap.add_argument("--only", help="comma-separated photo stems, e.g. sheet01_distorted1")
    ap.add_argument("--pattern", default=PHOTO_RE.pattern, help="regex for input file names (default: our photos)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda", help="cuda (default; stops if no GPU is visible) or cpu")
    ap.add_argument("--antialias", action="store_true", help="antialiased downscale (the repo doesn't)")
    ap.add_argument("--overwrite", action="store_true", help="redo photos already in the output folder")
    ap.add_argument("--weights", type=Path, help="fine-tuned weights from ft_train.py (benet.pt, g_srnet.pt, manifest.json)")
    ap.add_argument("--tag", help="name inserted in the variant: ft1 -> bedsr_ft1_2048x1536")
    ap.add_argument("--mode", choices=["direct", "ratio"], default="direct",
                    help="ratio: apply the network's smoothed paper gain to the full-res photo")
    ap.add_argument("--selftest", action="store_true", help="synthetic page only, to check the setup")
    args = ap.parse_args()
    sizes = args.size or [parse_size(s) for s in DEFAULT_SIZES]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        sys.exit(f"no CUDA GPU visible to torch {torch.__version__} (CUDA {torch.version.cuda}). Run on a GPU node, "
                 "check that nvidia-smi's driver supports this CUDA version, or pass --device cpu (slow).")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out or DEFAULT_OUT / (args.name or (f"selftest_{stamp}" if args.selftest else stamp))
    out.mkdir(parents=True, exist_ok=True)
    env_name = "env.json" if not args.tag and args.mode == "direct" else f"env_{args.tag or 'pre'}_{args.mode}.json"

    fp32_strict()
    hashes = verify_files(args.bedsr)
    if args.weights is not None:
        hashes.update(verify_finetuned(args.weights))
    info = env_info(device, hashes, args)
    print(json.dumps({k: v for k, v in info.items() if k not in ("file_sha256", "args")}), flush=True)
    check_arch(info)
    benet, gen = build_models(args.bedsr, device, args.weights)
    print("models loaded (weights_only=True, strict=True); hashes verified", flush=True)

    if args.selftest:
        selftest(benet, gen, sizes, device, args, out)
        info["selftest"] = "passed"
        (out / env_name).write_text(json.dumps(info, indent=2))
        print(f"SELFTEST PASSED -> {out}", flush=True)
        return

    photos = find_photos(args.inputs, set(args.only.split(",")) if args.only else None, args.limit,
                         re.compile(args.pattern))
    if not photos:
        sys.exit(f"no files matching {args.pattern} under {args.inputs}")
    (out / env_name).write_text(json.dumps(info, indent=2))
    summary = out / "summary.csv"
    new_file = not summary.exists()
    with open(summary, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        if new_file:
            wr.writeheader()
        for i, p in enumerate(photos, 1):
            im = Image.open(p)
            icc = im.info.get("icc_profile")
            rgb = np.array(im.convert("RGB"))  # writable, for torch.from_numpy
            for size in sizes:
                var = variant_name(size, args.tag, args.mode)
                dst = out / "restored" / var / f"{p.stem}.png"
                if dst.exists() and not args.overwrite:
                    print(f"[{i:2d}/{len(photos)}] {p.stem} {var}: exists, skipped", flush=True)
                    continue
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                t0 = time.time()
                r = run_one(benet, gen, rgb, net_size(size, rgb.shape), device, args.antialias, args.mode)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                secs = time.time() - t0
                peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else float("nan")
                save_png(dst, r["photo"], icc)
                if r["model_res"] is not None:
                    save_png(out / "model_res" / var / f"{p.stem}.png", r["model_res"], icc)
                save_png(out / "attention" / var / f"{p.stem}.png", r["attention"])
                wr.writerow({
                    "photo": p.stem, "variant": var, "in_h": rgb.shape[0], "in_w": rgb.shape[1],
                    "net_h": r["net_hw"][0], "net_w": r["net_hw"][1],
                    "bg_r": f"{r['bg'][0]:.1f}", "bg_g": f"{r['bg'][1]:.1f}", "bg_b": f"{r['bg'][2]:.1f}",
                    "cam_channel": r["cam_channel"], "seconds": f"{secs:.2f}",
                    "peak_gpu_mib": f"{peak:.0f}", "out_mean": f"{r['photo'].mean():.1f}",
                    "in_mean": f"{rgb.mean():.1f}",
                })
                fh.flush()
                print(f"[{i:2d}/{len(photos)}] {p.stem} {var}: net {r['net_hw']} {secs:6.2f}s "
                      f"peak {peak:,.0f} MiB  bg {[round(v) for v in r['bg']]}", flush=True)
    print(f"done -> {out}", flush=True)


if __name__ == "__main__":
    main()
