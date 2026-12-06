"""Evaluation helpers. There is no shadow-free photo, only 1-bit scans, so the ground truth is the
scan's ink warped into each photo with the homography in .align.json.

    stroke P/R/F  binarised output vs warped scan ink, within r px
    E             exposure map of the raw photo (paper brightness / lit level): shadow E < 0.5, lit E >= 0.8
    H             worst |paper level / far field - 1| within 100 px of the E = 0.65 contour (seams, halos)
    rho, tint     median paper level in shadow / in lit, per channel; tint = rho_B / rho_R
    NAF           noise of the output paper in shadow / in lit
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deshadow as ds  # noqa: E402

SHADOW = ds.SHADOW
REPO = SHADOW.parent
CACHE = SHADOW / "outputs" / "cache"


def photos():
    out = []
    for p in sorted((SHADOW / "inputs").glob("sheet*/distorted-*/sheet*_distorted*.png")):
        if p.stem.endswith(".overlay"):
            continue
        sheet = p.parent.parent.name
        out.append(dict(name=p.stem, sheet=sheet, sheet_id=int(sheet[5:]), path=p,
                        align=json.loads(p.with_suffix(".align.json").read_text()),
                        scan=p.parent.parent / "perfect.png"))
    return out


def gt_ink(photo_shape, H_scan2photo, scan_path):
    """Scan ink warped into the photo (nearest neighbour), and the scan's footprint."""
    scan = np.asarray(Image.open(scan_path).convert("L")) < 128
    Hh, W = photo_shape
    Hinv = np.linalg.inv(np.asarray(H_scan2photo, np.float64))
    ink = np.zeros((Hh, W), bool)
    foot = np.zeros((Hh, W), bool)
    xs = np.arange(W, dtype=np.float64)
    for y0 in range(0, Hh, 512):
        ys = np.arange(y0, min(Hh, y0 + 512), dtype=np.float64)
        X, Y = np.meshgrid(xs, ys)
        q = Hinv @ np.stack([X.ravel(), Y.ravel(), np.ones(X.size)])
        sx, sy = q[0] / q[2], q[1] / q[2]
        inside = (sx >= 0) & (sx <= scan.shape[1] - 1) & (sy >= 0) & (sy <= scan.shape[0] - 1)
        v = np.zeros(X.size, bool)
        v[inside] = scan[np.rint(sy[inside]).astype(int), np.rint(sx[inside]).astype(int)]
        ink[y0:y0 + len(ys)] = v.reshape(len(ys), W)
        foot[y0:y0 + len(ys)] = inside.reshape(len(ys), W)
    return ink, foot


def photo_masks(ph, rgb=None):
    """Per-photo masks and exposure map, from the ground truth and the raw photo only (cached)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{ph['name']}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    if rgb is None:
        rgb, _ = ds.load_rgb(ph["path"])
    shape = rgb.shape[:2]
    gt, foot = gt_ink(shape, ph["align"]["H_scan_px_to_photo_px"], ph["scan"])
    corners = ph["align"]["page_corners_photo_px"]
    poly = ds.page_mask(shape, corners, erode_frac=0.0)
    omega = ds.page_mask(shape, corners)
    region = (ndi.distance_transform_edt(foot) > 0.02 * min(shape)) & poly
    paper = region & (ndi.distance_transform_edt(~gt) > 6)
    # exposure: normalised Gaussian convolution of raw luma over paper, at 1/4 resolution
    Y4 = ds.down2(ds.down2(ds.luma(rgb)))
    p4 = ds.down2(ds.down2(paper.astype(np.float32))) > 0.999
    num = ndi.gaussian_filter(Y4 * p4, 4)
    den = ndi.gaussian_filter(p4.astype(np.float32), 4)
    E4 = num / np.maximum(den, 1e-3)
    # away from paper the ratio decays to 0, which would add a false E = 0.65 contour: fill from good pixels
    idx = ndi.distance_transform_edt(~(den > 0.2), return_distances=False, return_indices=True)
    E4 = E4[idx[0], idx[1]]
    E4 = E4 / np.percentile(E4[p4], 95)
    E = ds.up_to(E4, shape, order=1)
    out = dict(gt=gt, region=region, paper=paper, omega=omega, E=E.astype(np.float32), E4=E4.astype(np.float32),
               p4=p4)
    np.savez_compressed(f, **out)
    return out


def to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def otsu_ink(Y8, omega):
    """Global Otsu on 8-bit luma over the page; outside the page counts as paper."""
    hist = np.bincount(Y8[omega].ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * np.arange(256))
    sb = (m0[-1] * w0 - m0) ** 2 / (w0 * (1 - w0) + 1e-12)
    t = int(np.argmax(sb))
    return (Y8 <= t) & omega, t


def sauvola_ink(Y8, omega, window, k, R=128.0):
    Y = Y8.astype(np.float32)
    m = ndi.uniform_filter(Y, window, mode="reflect")
    m2 = ndi.uniform_filter(Y * Y, window, mode="reflect")
    s = np.sqrt(np.maximum(m2 - m * m, 0))
    return (Y < m * (1 + k * (s / R - 1))) & omega


def stroke_prf(pred, gt, region, r=3.0, d_gt=None, shadow=None):
    """Stroke precision/recall/F within r px inside region; R_S = recall inside shadow."""
    pred = pred & region
    g = gt & region
    if d_gt is None:
        d_gt = ndi.distance_transform_edt(~gt)
    d_pr = ndi.distance_transform_edt(~pred)
    P = float((d_gt[pred] <= r).mean()) if pred.any() else 0.0
    R = float((d_pr[g] <= r).mean()) if g.any() else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    out = dict(P=P, R=R, F=F)
    if shadow is not None:
        gs = g & shadow
        out["R_S"] = float((d_pr[gs] <= r).mean()) if gs.sum() > 100 else float("nan")
    return out


def despeckle(ink, min_area=40):
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    if n == 0:
        return ink
    keep = np.bincount(lab.ravel()) >= min_area
    keep[0] = False
    return keep[lab]


def signed_distance(E4):
    """Distance (full-res px) to the E = 0.65 contour at 1/4 resolution, positive on the lit side."""
    lit = E4 >= 0.65
    return 4.0 * np.where(lit, ndi.distance_transform_edt(lit), -ndi.distance_transform_edt(~lit))


def boundary_profile(Yf4, p4, sd4, lo=-100, hi=100, step=10):
    """Median paper level per 10-px distance bin, plus the lit and shadow far fields."""
    bins = np.arange(lo, hi, step)
    prof, counts = [], []
    for d in bins:
        m = p4 & (sd4 >= d) & (sd4 < d + step)
        counts.append(int(m.sum()))
        prof.append(float(np.median(Yf4[m])) if m.sum() else np.nan)
    fl = p4 & (sd4 >= 150) & (sd4 < 300)
    fs = p4 & (sd4 >= -300) & (sd4 < -150)
    FL = float(np.median(Yf4[fl])) if fl.sum() else np.nan
    FS = float(np.median(Yf4[fs])) if fs.sum() else np.nan
    return bins, np.array(prof), np.array(counts), FL, FS, int(fl.sum()), int(fs.sum())


def halo_metric(Yf4, p4, sd4, min_far=125, min_bin=12):
    """H, plus its signed lit-side and shadow-side parts. Counts are at 1/4 resolution."""
    bins, prof, counts, FL, FS, nL, nS = boundary_profile(Yf4, p4, sd4)
    nan = dict(H=np.nan, H_lit=np.nan, H_shadow=np.nan, FL=FL, FS=FS)
    if nL < min_far or nS < min_far or not (np.isfinite(FL) and np.isfinite(FS)):
        return nan
    ok = counts >= min_bin
    lit = ok & (bins >= 0)
    sh = ok & (bins < 0)
    if not lit.any() or not sh.any():
        return nan
    dl = prof[lit] / FL - 1
    dsd = prof[sh] / FS - 1
    il, is_ = np.argmax(np.abs(dl)), np.argmax(np.abs(dsd))
    return dict(H=float(max(abs(dl[il]), abs(dsd[is_]))), H_lit=float(dl[il]), H_shadow=float(dsd[is_]),
                FL=FL, FS=FS)


def shading_metrics(out, masks):
    """rho (luma and per channel), tint, NAF and H on the unclipped float output."""
    E = masks["E"]
    paper = masks["paper"]
    S = paper & (E < 0.5)
    L = paper & (E >= 0.8)
    res = {"n_shadow_px": int(S.sum()), "n_lit_px": int(L.sum())}
    Yf = ds.luma(out)
    enough = S.sum() > 0.01 * paper.sum() and L.sum() > 0.01 * paper.sum()
    for name, ch in (("Y", Yf), ("R", out[..., 0]), ("G", out[..., 1]), ("B", out[..., 2])):
        res[f"rho_{name}"] = float(np.median(ch[S]) / np.median(ch[L])) if enough else np.nan
    res["tint"] = res["rho_B"] / res["rho_R"] if enough else np.nan
    if enough:
        r = Yf - ndi.median_filter(Yf, size=5)
        mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))  # noqa: E731
        res["NAF"] = float(mad(r[S]) / max(mad(r[L]), 1e-6))
    else:
        res["NAF"] = np.nan
    res.update(halo_metric(ds.down2(ds.down2(Yf)), masks["p4"], signed_distance(masks["E4"])))
    return res


def photo_labels(masks):
    """Shadow-edge sharpness (P99.5 of |grad log E|) and shadow / lit fractions."""
    E4, p4 = masks["E4"], masks["p4"]
    lg = np.log(np.maximum(ndi.gaussian_filter(E4, 2), 1e-3))   # sigma 8 full-res px
    g = np.hypot(*np.gradient(lg)) / 4.0
    return dict(edge_sharpness=float(np.percentile(g[p4], 99.5)),
                shadow_frac=float((E4[p4] < 0.5).mean()), lit_frac=float((E4[p4] >= 0.8).mean()))


def line_category(E, paper, box, shape):
    """lit (< 5 % of the line's paper in shadow), shadowed (> 95 %) or partial."""
    H, W = shape
    l, t, r, b = box
    sl = (slice(int(t * H), int(b * H)), slice(int(l * W), int(r * W)))
    v = E[sl][paper[sl]]
    if v.size < 100:
        return "unknown"
    frac = float((v < 0.5).mean())
    if frac < 0.05:
        return "lit"
    if frac > 0.95:
        return "shadowed"
    return "partial"


def crofton_width(ink):
    A = ink.sum()
    N = (ink[:, 1:] != ink[:, :-1]).sum() + (ink[1:] != ink[:-1]).sum()
    return 2.0 * A / ((np.pi / 4) * max(N, 1))


def gt_width(ph):
    """Scan stroke width times the local scale of the homography at the scan centre."""
    scan = np.asarray(Image.open(ph["scan"]).convert("L")) < 128
    # the scans are dithered; filling the 1-px holes stops them inflating the boundary count ~1.8x
    scan = ndi.gaussian_filter(scan.astype(np.float32), 1.0) > 0.5
    H = np.asarray(ph["align"]["H_scan_px_to_photo_px"], np.float64)

    def proj(q):
        v = H @ np.r_[q, 1.0]
        return v[:2] / v[2]

    c = np.array([scan.shape[1] / 2, scan.shape[0] / 2])
    J = np.c_[proj(c + [1, 0]) - proj(c), proj(c + [0, 1]) - proj(c)]
    return crofton_width(scan) * np.sqrt(abs(np.linalg.det(J))), crofton_width(scan)


def segment_lines(Y8, omega, corners, window, k, n_lines=10, despeckle_px=40, ink=None):
    """End-to-end line boxes, the same for every condition: Sauvola ink -> despeckle -> page rectified
    from its corners -> blur's line_layout -> trim_dots -> boxes as photo fractions.
    `ink` replaces the binariser. Raises ValueError if n_lines bands aren't found."""
    mb, smb = ds.make_boxes()
    if ink is None:
        ink = sauvola_ink(Y8, omega, window, k)
    ink = despeckle(ink, despeckle_px)
    grey = np.where(ink, 0.0, 255.0).astype(np.float32)
    H, W = Y8.shape
    rect = np.array([[0, 0], [mb.PAGE_W, 0], [mb.PAGE_W, mb.PAGE_H], [0, mb.PAGE_H]], np.float64)
    Hp = mb.homography(rect, np.asarray(corners, np.float64))
    page = mb.warp_to_page(grey, Hp)
    layout = mb.line_layout(page, n_lines, False, 0.008)
    layout = smb.trim_dots(page, layout, 0.008)
    boxes = []
    for x0, y0, x1, y1 in layout:
        q = mb.apply_h(Hp, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        (l, t), (r, b) = q.min(0), q.max(0)
        boxes.append([max(l, 0) / W, max(t, 0) / H, min(r, W) / W, min(b, H) / H])
    return boxes


def vertical_iou(a, b):
    inter = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = max(a[3], b[3]) - min(a[1], b[1])
    return inter / union if union > 0 else 0.0


def line_recall(pred_boxes, ref_boxes, thr=0.5):
    hits = sum(sum(vertical_iou(pb, rb) >= thr for pb in pred_boxes) == 1 for rb in ref_boxes)
    return hits / len(ref_boxes)


def paired_stats(diff):
    """Exact two-sided sign-flip test and 95 % BCa CI of the mean paired difference."""
    from scipy import stats
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return dict(n=len(d), mean=float(np.mean(d)) if len(d) else np.nan, p=np.nan, lo=np.nan, hi=np.nan)
    res = dict(n=len(d), mean=float(d.mean()))
    if np.allclose(d, 0):
        return dict(res, p=1.0, lo=0.0, hi=0.0)
    pt = stats.permutation_test((d,), np.mean, permutation_type="samples", n_resamples=np.inf,
                                alternative="two-sided")
    res["p"] = float(pt.pvalue)
    try:
        bs = stats.bootstrap((d,), np.mean, method="BCa", n_resamples=10000, random_state=0)
    except Exception:  # BCa fails on degenerate samples
        bs = stats.bootstrap((d,), np.mean, method="percentile", n_resamples=10000, random_state=0)
    res["lo"], res["hi"] = float(bs.confidence_interval.low), float(bs.confidence_interval.high)
    return res
