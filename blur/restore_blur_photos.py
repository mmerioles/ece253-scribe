#!/usr/bin/env python
"""Restore real blurred phone photos with the classical blur module and write
them next to the originals as extra OCR inputs (``<stem>__l0.jpg`` + copies of
the ``.txt`` / ``.boxes.json``), so the team's ``main.py blur`` scores
"no preprocessing" and "L0 blind deblur" on identical line crops.

Pipeline per photo (grayscale, [0,1]):
  1. downscale to ``--work`` px long side for kernel estimation
  2. pick the highest-ink patch (our modification: estimate k on a patch, not the
     mostly-blank page); blind L0 kernel estimation (Pan et al. 2014) with
     ``pencil_adapt``; kernel support ``--ksize`` at work resolution
  3. upsample the kernel to the output resolution and run the non-blind
     hyper-Laplacian deconvolution on the full page at ``--out_long`` px
  4. also write ``<stem>__ctrl.jpg``: the same photo merely resized to
     ``--out_long`` (the fair "without restoration" control at equal resolution)

Variant v2 (default) adds the pencil fix: ink contrast is measured on the
pixels inside the photo's line boxes (paper 80th pct minus ink 2nd pct),
the page is contrast-normalised before kernel estimation
and deconvolution (the L0 prior assumes dark ink), the hyper-Laplacian weight
grows as 1/contrast (lower SNR -> stronger prior), and a guard rejects
restorations that add more Laplacian energy on blank paper than on text.
``--write_cn`` writes the contrast-stretch-only control so the two effects can
be separated in the OCR table.

Writes a CSV with the LAPV sharpness before/after and the estimated kernel's
support size. These are sanity numbers, not results; OCR CER from main.py is
the result.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Team-repo copy: the vendored `blur/scribe_blur/` package and `make_boxes.py` sit next to this file.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scribe_blur import detect, l0_deblur, nonblind, patch, psf  # noqa: E402


def page_masked(g: np.ndarray, inset: float = 0.06):
    """Copy of ``g`` with everything outside the (inset) page quadrilateral set
    to the paper level, plus the quad's bounding box. The page is usually
    rotated in the frame, so an axis-aligned crop still contains desk; the desk
    edge is the strongest gradient in the photo and would be picked as the
    kernel-estimation patch, and it breaks the Otsu ink/paper split."""
    try:
        from make_boxes import page_corners  # type: ignore
        c = page_corners(g * 255.0).astype(np.float64)
    except Exception:
        return g.copy(), (0, 0, g.shape[0], g.shape[1])
    ctr = c.mean(axis=0)
    quad = (ctr + (1 - 2 * inset) * (c - ctr)).astype(np.int32)
    mask = np.zeros(g.shape, np.uint8)
    cv2.fillPoly(mask, [quad], 1)
    inside = g[mask.astype(bool)]
    paper = float(np.percentile(inside, 70)) if inside.size else 1.0
    out = np.where(mask.astype(bool), g, paper).astype(np.float32)
    x0, y0 = quad.min(axis=0); x1, y1 = quad.max(axis=0)
    return out, (int(y0), int(x0), int(y1), int(x1))


def page_interior(g: np.ndarray, inset: float = 0.08):
    """(y0, x0, y1, x1) of the page interior: bright page on a dark desk,
    corners from the team's make_boxes.page_corners, inset by ``inset`` of the
    page size so the page edge (huge gradient, no text) can never be picked
    as the kernel-estimation patch. Falls back to the whole image."""
    try:
        from make_boxes import page_corners  # type: ignore
        c = page_corners(g * 255.0)
        x0, y0 = c.min(axis=0); x1, y1 = c.max(axis=0)
        dx, dy = inset * (x1 - x0), inset * (y1 - y0)
        return int(y0 + dy), int(x0 + dx), int(y1 - dy), int(x1 - dx)
    except Exception:
        h, w = g.shape
        return 0, 0, h, w


def load_gray(path: Path) -> np.ndarray:
    """EXIF-rotated grayscale float image in [0,1] (same orientation main.py uses)."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("L")
    return np.asarray(im, dtype=np.float32) / 255.0


def resize_long(img: np.ndarray, long_side: int) -> np.ndarray:
    h, w = img.shape
    s = long_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def upsample_kernel(k: np.ndarray, factor: float) -> np.ndarray:
    n = int(round(k.shape[0] * factor)) | 1
    ku = cv2.resize(k.astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    ku = np.clip(ku, 0, None)
    return psf.center_kernel(ku / ku.sum())


def ink_contrast(inner: np.ndarray) -> tuple[float, float]:
    """(paper level, ink contrast) from robust percentiles of the page interior."""
    paper = float(np.percentile(inner, 60))
    ink = float(np.percentile(inner, 1))
    return paper, max(paper - ink, 1e-3)


def flatten_illumination(g: np.ndarray, frac: float = 0.12) -> np.ndarray:
    """Divide by a smooth paper-brightness estimate so shadows and vignetting
    do not survive the global contrast stretch. The estimate is a grey closing
    (window = ``frac`` of the long side, wide enough to swallow defocus-widened
    strokes) followed by a Gaussian of a quarter of that window, computed on
    the page-masked image (outside the page -> paper level) so the dark desk
    cannot pull the estimate down near the page edges. Returns the image
    rescaled so the median paper level is unchanged."""
    masked, _ = page_masked(g, inset=0.0)
    k = max(9, int(frac * max(g.shape)) | 1)
    closed = cv2.morphologyEx(masked.astype(np.float32), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.GaussianBlur(closed, (0, 0), max(3.0, k / 4.0))
    bg = np.maximum(bg, 0.05)
    out = g / bg * float(np.median(bg))
    return np.clip(out, 0, 1).astype(np.float32)


def stretch(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Affine map [lo, hi] -> [0, 1], clipped. Makes faint pencil look two-tone
    for the L0 kernel estimation (the prior assumes dark ink)."""
    return np.clip((img - lo) / max(hi - lo, 1e-3), 0, 1)


def lapv_regions(img: np.ndarray, text_boxes, blank_boxes) -> tuple[float, float]:
    """(text sharpness, blank roughness): variance of the Laplacian averaged
    over the text windows and over the blank windows."""
    def lv(b):
        y, x, h, w = b
        return float(cv2.Laplacian(img[y:y + h, x:x + w], cv2.CV_32F).var())
    return (float(np.mean([lv(b) for b in text_boxes])), float(np.mean([lv(b) for b in blank_boxes])))


def blank_patches(inner: np.ndarray, size: int, n: int = 3):
    """Lowest-ink windows of the page interior: where restoration can only add noise."""
    from scribe_blur.patch import patch_scores
    sc, ink, _grad, _hf = patch_scores(inner, size)
    sc = ink  # rank by ink fraction only: the blankest windows
    out = []
    flat = np.argsort(sc, axis=None)
    H = sc.shape[1]
    for idx in flat:
        y, x = divmod(int(idx), H)
        if all(abs(y - yy) > size // 2 or abs(x - xx) > size // 2 for yy, xx, _, _ in out):
            out.append((y, x, size, size))
        if len(out) == n:
            break
    return out


def restore_gray(g_full: np.ndarray, args, boxes_frac=None) -> dict:
    """Restore one grayscale page given as a float32 array in [0, 1] (any size).

    ``boxes_frac``: optional list of fractional line boxes [l, t, r, b] (as in
    the .boxes.json files) used for the ink-contrast estimate; without them the
    estimate falls back to the chosen text patch. Returns a dict with
    ``x_hat`` (restored page in [0, 1] at ``args.out_long``), ``g_out``
    (resized input), ``g_out_n`` (contrast-stretched input, the v2 fallback),
    ``k_out`` (kernel at output resolution) and the log fields.
    """
    t0 = time.time()
    g_out = resize_long(g_full, args.out_long)
    g_work = resize_long(g_full, args.work)
    if args.flatten:
        g_out = flatten_illumination(g_out)
        g_work = flatten_illumination(g_work)
    lapv_in = detect.variance_of_laplacian_normalized(g_out)

    g_masked, (iy0, ix0, iy1, ix1) = page_masked(g_work)
    inner = g_masked[iy0:iy1, ix0:ix1]
    by, bx, bh, bw = patch.select_high_ink_patch(inner, args.patch, n=1)[0]
    boxes = [(by + iy0, bx + ix0, bh, bw)]
    # ink contrast: paper (80th pct) minus ink core (2nd pct) over the pixels
    # inside the photo's own line boxes (.boxes.json) -- the text we will OCR.
    # A global percentile can hit a dark object or the page edge (pen-like
    # contrast on pencil), and a single 256-px patch on faint pencil can be
    # nearly blank (p09 mild: 0.05 -> over-binarised output). Falls back to the
    # chosen text patch when the photo has no boxes.
    px = None
    if boxes_frac:
        try:
            hh, ww = g_work.shape
            px = np.concatenate([g_work[int(t * hh):int(b * hh), int(l * ww):int(r * ww)].ravel()
                                 for l, t, r, b in boxes_frac])
        except Exception:
            px = None
    if px is None or px.size < 1000:
        px = g_work[boxes[0][0]:boxes[0][0] + bh, boxes[0][1]:boxes[0][1] + bw].ravel()
    paper = float(np.percentile(px, 80))
    contrast = max(paper - float(np.percentile(px, 2)), 0.08)
    lam = args.lam
    guard = ""
    if args.variant == "v1":
        k_work = l0_deblur.estimate_kernel(g_work, args.ksize, patch=boxes[0], pencil_adapt=True,
                                           levels=args.levels, iters=args.iters, beta_g_max=1e3)
        factor = max(g_out.shape) / max(g_work.shape)
        k_out = upsample_kernel(k_work, factor) if factor > 1.01 else k_work
        x_hat = nonblind.hyper_laplacian_deconv(g_out, k_out, lam=lam)
        g_out_n = g_out
    else:
        # v2: (a) contrast-normalise the page so faint pencil becomes two-tone for
        # the L0 intensity prior; (b) regularisation weight grows with 1/contrast^2
        # (the prior must match the signal-to-noise ratio, which pencil lowers by
        # 3-5x); (c) a guard rejects restorations that add more noise on blank
        # paper than sharpness on text.
        lo = paper - contrast

        def kernel_input(pb):
            """Image used for kernel estimation on patch ``pb``. ``box``: the
            page-wide normalisation. ``patch``: a harder, local two-tone stretch
            (patch 70th/3rd pct; window never below half the page contrast) --
            the L0 intensity prior wants near-binary text, and a line written
            with lighter pressure than the page median is otherwise too grey."""
            if args.kernel_contrast == "box":
                return g_work_n
            y, x, h, w = pb
            pt = g_work[y:y + h, x:x + w]
            p_paper = float(np.percentile(pt, 70))
            c_loc = max(p_paper - float(np.percentile(pt, 3)), 0.5 * contrast)
            return stretch(g_work, p_paper - c_loc, p_paper)

        g_work_n = stretch(g_work, lo, paper)
        k_work = l0_deblur.estimate_kernel(kernel_input(boxes[0]), args.ksize, patch=boxes[0], pencil_adapt=False,
                                           levels=args.levels, iters=args.iters, beta_g_max=1e3)
        # consistency check: a second, independent high-ink patch must give the
        # same kernel. Disagreement means the estimate is unreliable (faint
        # pencil, a double image from a paused shake) or the blur is spatially
        # varying -- either way one global deconvolution would do harm.
        kernel_ncc = float("nan")
        cands = patch.select_high_ink_patch(inner, args.patch, n=2)
        if len(cands) > 1:
            by2, bx2, bh2, bw2 = cands[1]
            pb2 = (by2 + iy0, bx2 + ix0, bh2, bw2)
            k2 = l0_deblur.estimate_kernel(kernel_input(pb2), args.ksize, patch=pb2,
                                           pencil_adapt=False, levels=args.levels, iters=args.iters, beta_g_max=1e3)
            kernel_ncc = float(psf.kernel_ncc(k_work, k2))
        factor = max(g_out.shape) / max(g_work.shape)
        k_out = upsample_kernel(k_work, factor) if factor > 1.01 else k_work
        lam = float(np.clip(args.lam * (args.ref_contrast / contrast), args.lam, args.lam_max))
        g_out_n = stretch(g_out, lo, paper)
        x_n = np.clip(nonblind.hyper_laplacian_deconv(g_out_n, k_out, lam=lam), 0, 1)
        # keep the OCR input contrast-normalised (faint pencil -> dark ink); the
        # matching control is the stretch-only image written as __cn
        x_hat = x_n
        # guard, evaluated at work resolution on the page interior
        sw = max(g_work.shape) / max(g_out.shape)
        x_work = cv2.resize(x_hat.astype(np.float32), (g_work.shape[1], g_work.shape[0]), interpolation=cv2.INTER_AREA)
        text_b = [(y + iy0, x + ix0, h, w) for y, x, h, w in patch.select_high_ink_patch(inner, args.patch // 2, n=3)]
        blank_b = [(y + iy0, x + ix0, h, w) for y, x, h, w in blank_patches(inner, args.patch // 2, n=3)]
        g_masked_n, _ = page_masked(g_work_n)  # gains relative to the stretched input: deconvolution only
        t0_, b0_ = lapv_regions(g_masked_n, text_b, blank_b)
        x_masked, _ = page_masked(x_work)
        t1_, b1_ = lapv_regions(x_masked, text_b, blank_b)
        gain_text, gain_blank = t1_ / max(t0_, 1e-9), b1_ / max(b0_, 1e-9)
        # blank/text roughness of the OUTPUT (absolute, quantisation-free): a
        # restoration that leaves blank paper nearly as rough as the text has
        # amplified noise (or a wrong kernel) more than it sharpened strokes
        blank_frac = b1_ / max(t1_, 1e-9)
        nzw = k_work > 0.02 * k_work.max()
        yw, xw = np.nonzero(nzw)
        support_work = int(max(yw.max() - yw.min(), xw.max() - xw.min()) + 1) if yw.size else 0
        if support_work >= args.ksize - 1:
            # the estimate fills the whole search window: no kernel was found
            # (defocus on faint pencil, p10) -- deconvolving with it destroys the text
            guard = f"rejected(kernel fills window {support_work}/{args.ksize} px)"
            x_hat = g_out_n
        elif kernel_ncc == kernel_ncc and kernel_ncc < args.min_kernel_ncc:
            guard = f"rejected(kernels disagree ncc={kernel_ncc:.2f})"
            x_hat = g_out_n
        elif blank_frac > args.guard_ratio or gain_text < args.min_text_gain:
            guard = (f"rejected(blank/text roughness {blank_frac:.2f}, text gain x{gain_text:.1f}, "
                     f"in {b0_ / max(t0_, 1e-9):.2f})")
            x_hat = g_out_n
        else:
            guard = (f"ok(ncc={kernel_ncc:.2f}, blank/text roughness {blank_frac:.2f}, text gain x{gain_text:.1f}, "
                     f"in {b0_ / max(t0_, 1e-9):.2f})")
    x_hat = np.clip(x_hat, 0, 1)
    lapv_out = detect.variance_of_laplacian_normalized(x_hat)
    nz = k_out > 0.02 * k_out.max()
    ys, xs = np.nonzero(nz)
    support = int(max(ys.max() - ys.min(), xs.max() - xs.min()) + 1) if ys.size else 0
    info = dict(variant=args.variant, out_size=f"{g_out.shape[1]}x{g_out.shape[0]}", patch=boxes[0],
                contrast=round(contrast, 3), lam=round(lam, 4), guard=guard,
                lapv_in=round(lapv_in, 1), lapv_l0=round(lapv_out, 1), lapv_gain=round(lapv_out / max(lapv_in, 1e-6), 2),
                kernel_support_px=support, seconds=round(time.time() - t0, 1))
    return dict(x_hat=x_hat, g_out=g_out, g_out_n=g_out_n, k_out=k_out, **info)


def restore_one(path: Path, args, rng=None) -> dict:
    """File wrapper around restore_gray: reads <stem>.jpg (+ .boxes.json), writes
    <stem>__<tag>.jpg (and __cn / __ctrl controls), copies .txt/.boxes.json."""
    g_full = load_gray(path)
    boxes_frac = None
    boxes_file = path.with_suffix(".boxes.json")
    if boxes_file.exists():
        try:
            boxes_frac = json.loads(boxes_file.read_text())
        except Exception:
            boxes_frac = None
    res = restore_gray(g_full, args, boxes_frac)
    x_hat, g_out, g_out_n, k_out = res["x_hat"], res["g_out"], res["g_out_n"], res["k_out"]

    stem = path.stem
    tag = "__l0" if args.variant == "v1" else f"__{args.tag}"
    out_l0 = path.with_name(f"{stem}{tag}.jpg")
    out_ctrl = path.with_name(f"{stem}__ctrl.jpg")
    cv2.imwrite(str(out_l0), (x_hat * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if args.write_cn and args.variant != "v1":
        out_cn = path.with_name(f"{stem}__{args.cn_tag}.jpg")
        cv2.imwrite(str(out_cn), (g_out_n * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        for suf in (".txt", ".boxes.json"):
            if path.with_suffix(suf).exists():
                shutil.copy(path.with_suffix(suf), out_cn.with_suffix(suf))
    if args.write_ctrl:
        cv2.imwrite(str(out_ctrl), (g_out * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    for suf in (".txt", ".boxes.json"):
        src = path.with_suffix(suf)
        if src.exists():
            shutil.copy(src, out_l0.with_suffix(suf))
            if args.write_ctrl:
                shutil.copy(src, out_ctrl.with_suffix(suf))
    # kernel image for the slide / report
    kimg = cv2.resize((k_out / k_out.max() * 255).astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST)
    kdir = args.kernel_dir
    kdir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(kdir / f"{stem}{tag}_kernel.png"), kimg)
    row = dict(photo=path.name, **{k: v for k, v in res.items() if k not in ("x_hat", "g_out", "g_out_n", "k_out")})
    print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    return row


def default_args(**overrides) -> argparse.Namespace:
    """The CLI defaults as a Namespace, for callers that use restore_gray directly."""
    args = _build_parser().parse_args(["dummy.jpg"])
    for k, v in overrides.items():
        if not hasattr(args, k):
            raise TypeError(f"unknown option {k!r}")
        setattr(args, k, v)
    return args


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--work", type=int, default=1400, help="long side for kernel estimation")
    ap.add_argument("--out_long", type=int, default=2800, help="long side of the restored output (and control)")
    ap.add_argument("--ksize", type=int, default=25, help="kernel support at work resolution (odd)")
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--lam", type=float, default=4e-3)
    ap.add_argument("--kernel_dir", type=Path, default=Path("outputs/kernels"))
    ap.add_argument("--variant", choices=["v1", "v2"], default="v2",
                    help="v1 = fixed lam, raw-intensity kernel estimation (the first submission); "
                         "v2 = contrast-normalised kernel estimation + SNR-adaptive lam + noise guard")
    ap.add_argument("--tag", default="l0v2", help="output suffix for v2 (file is <stem>__<tag>.jpg)")
    ap.add_argument("--flatten", action="store_true",
                    help="divide by a smooth paper-brightness estimate first (shadows / vignetting); experimental, "
                         "NOT used for the Nov-23 __cn/__l0v2 inputs")
    ap.add_argument("--kernel_contrast", choices=["box", "patch"], default="patch",
                    help="normalisation used for kernel estimation: page-wide (box) or local per-patch two-tone (patch)")
    ap.add_argument("--ref_contrast", type=float, default=0.65, help="ink contrast of a typical pen page (lam reference)")
    ap.add_argument("--lam_max", type=float, default=0.03)
    ap.add_argument("--write_cn", action="store_true", help="also write the contrast-stretch-only control (__cn)")
    ap.add_argument("--cn_tag", default="cn", help="suffix of the contrast-stretch-only control")
    ap.add_argument("--min_kernel_ncc", type=float, default=0.75,
                    help="reject if kernels estimated on two different patches correlate below this")
    ap.add_argument("--guard_ratio", type=float, default=0.5,
                    help="reject if blank-paper Laplacian variance of the output exceeds this fraction of the text's")
    ap.add_argument("--min_text_gain", type=float, default=0.0,
                    help="reject if the restoration does not raise text Laplacian variance by at least this factor "
                         "(off by default: on faint pencil the useful effect is denoising, which LOWERS the variance)")
    ap.add_argument("--write_ctrl", action="store_true", help="also write the resize-only control")
    ap.add_argument("--csv", type=Path, default=Path("outputs/restore_log.csv"))
    return ap


def main(argv=None):
    args = _build_parser().parse_args(argv)
    rng = np.random.default_rng(0)
    rows = []
    for p in args.photos:
        try:
            rows.append(restore_one(p, args, rng))
        except Exception as e:  # keep going; report at the end
            print(f"FAILED {p.name}: {type(e).__name__}: {e}", flush=True)
            rows.append(dict(photo=p.name, error=f"{type(e).__name__}: {e}"))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with args.csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
