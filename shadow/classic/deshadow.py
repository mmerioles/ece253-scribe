"""Classical shadow removal: Bako et al. (ACCV 2016) plus our two modifications.

Bako, Darabi, Shechtman, Wang, Sunkavalli, Sen, "Removing Shadows from Images of Documents",
ACCV 2016, LNCS 10113, pp. 173-183. Reimplemented from the paper in numpy/scipy/torch; no code is
copied from the authors' C++ code (github.com/tigerdeeda/Removing-Shadows-from-Images-of-Documents-by-Steve-Bako,
BSD-3-style, non-commercial). Code-only details follow it; deviations are listed in README.md.

Bako: per block, the brightest of three GMM colour clusters is the local paper colour l, and the
output is c * g / l for a global paper reference g.
Mod 1: block size b = odd(k * stroke width), with the stroke width measured on the photo.
Mod 2: find the shadow boundary, re-estimate the paper colour on each side, blend with a matte.

    uv run --group shadow shadow/classic/deshadow.py IN.png OUT.png [--method region]
"""
import argparse
import functools
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

SHADOW = Path(__file__).resolve().parents[1]
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
T_WHITE = 235.0      # output paper level
G_MAX = 12.0         # cap on the local gain: l -> max(l, g / G_MAX)
N_SAMPLES = 150      # samples per block (Bako)
K = 3                # GMM components (Bako)
METHODS = ("raw", "global", "closediv", "bako", "adaptive", "region", "region_hard")
TORCH_THREADS = 4    # experiments.py lowers this per worker
DEFAULT_W = 14.9     # stroke width (px) if it can't be measured: the mean over our 30 photos
K_STAR, DELTA_STAR = 1.5, 0.7   # Mod-1 k and Mod-2 gate, chosen by CV (same in all 5 folds)


def luma(rgb):
    return rgb @ LUMA


def odd(x):
    x = int(round(x))
    return x if x % 2 else x + 1


def load_rgb(path):
    im = Image.open(path)
    return np.asarray(im.convert("RGB"), np.float32), im.info.get("icc_profile")


def save_rgb(path, out, icc=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))
    img.save(path, icc_profile=icc) if icc else img.save(path)


@functools.cache
def make_boxes():
    """(blur/make_boxes.py, shadow/make_boxes.py). The shadow one imports the blur one as `make_boxes`."""
    spec = importlib.util.spec_from_file_location("blur_make_boxes", SHADOW.parent / "blur" / "make_boxes.py")
    blur = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(blur)
    sys.modules.setdefault("make_boxes", blur)
    spec = importlib.util.spec_from_file_location("shadow_make_boxes", SHADOW / "make_boxes.py")
    shadow = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shadow)
    return blur, shadow


def page_corners(image):
    """Page corners (TL, TR, BR, BL) from the photo alone; the same values make_boxes.py wrote to .align.json."""
    gray = Image.fromarray(image).convert("L")
    W, H = gray.size
    s = 1600 / max(W, H)
    small = np.asarray(gray.resize((round(W * s), round(H * s)), Image.BILINEAR), np.float32)
    return np.round(make_boxes()[1].photo_corners(small) / s, 1).tolist()


def page_mask(shape, corners, erode_frac=0.01):
    """Page polygon eroded by 1 % of the short side; keeps the desk out of the clustering (Bako's user mask)."""
    H, W = shape
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).polygon([tuple(map(float, c)) for c in corners], fill=1)
    return ndi.distance_transform_edt(np.asarray(m, bool)) > erode_frac * min(H, W)


def down2(a):
    H, W = a.shape[:2]
    a = a[: H // 2 * 2, : W // 2 * 2]
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def up_to(a, shape, order=1):
    zy, zx = shape[0] / a.shape[0], shape[1] / a.shape[1]
    out = ndi.zoom(a, (zy, zx), order=order, mode="nearest", grid_mode=True)
    return out[: shape[0], : shape[1]]


def otsu(values, bins=256):
    """Otsu threshold of a float array -> (t, mean below, mean above)."""
    v = values[np.isfinite(values)]
    lo, hi = float(v.min()), float(v.max())
    if hi - lo < 1e-9:
        return lo, lo, hi
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    p = hist / hist.sum()
    centers = 0.5 * (edges[1:] + edges[:-1])
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * centers)
    sb = (m0[-1] * w0 - m0) ** 2 / (w0 * (1 - w0) + 1e-12)
    t = edges[1:][np.argmax(sb)]
    return t, float(v[v < t].mean()), float(v[v >= t].mean())


def gmm_paper(X, wt, iters=100, eps=0.1, var_floor=1.0, threads=None):
    """Paper colour per block: brightest (max R+G+B) mean of a weighted diagonal 3-component GMM.

    X [N, n, 3] colours, wt [N, n] weights (0 = masked out). Batched EM over blocks; a block stops
    once max |delta mu| < eps. Init from the samples nearest the 1/6, 1/2, 5/6 luma quantiles.
    Returns (paper [N, 3], EM iterations [N]).
    """
    torch.set_num_threads(threads or TORCH_THREADS)
    X = torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32)
    w = torch.as_tensor(np.ascontiguousarray(wt), dtype=torch.float32)
    N, n, D = X.shape
    lum = X @ torch.as_tensor(LUMA)
    lum_nan = torch.where(w > 0, lum, torch.full_like(lum, float("nan")))
    q = torch.nanquantile(lum_nan, torch.tensor([1 / 6, 0.5, 5 / 6]), dim=1).T
    dist = (lum[:, None, :] - q[:, :, None]).abs() + (w[:, None, :] == 0) * 1e9
    mu = torch.gather(X, 1, dist.argmin(-1)[..., None].expand(-1, -1, D)).clone()
    wsum = w.sum(1).clamp_min(1)
    xm = (X * w[..., None]).sum(1) / wsum[:, None]
    var0 = ((X - xm[:, None]) ** 2 * w[..., None]).sum(1) / wsum[:, None] + var_floor
    var = var0[:, None, :].expand(N, K, D).clone()
    pi = torch.full((N, K), 1.0 / K)
    active = torch.ones(N, dtype=torch.bool)
    used = torch.full((N,), iters, dtype=torch.int32)
    for it in range(iters):
        a = active.nonzero().squeeze(1)
        if a.numel() == 0:
            break
        x, ww, m, v, p = X[a], w[a], mu[a], var[a], pi[a]
        logp = torch.stack([
            -0.5 * ((x - m[:, k, None]) ** 2 / v[:, k, None] + torch.log(2 * np.pi * v[:, k, None])).sum(-1)
            + torch.log(p[:, k, None] + 1e-12) for k in range(K)], -1)
        r = torch.softmax(logp, -1) * ww[..., None]
        nk = r.sum(1) + 1e-6
        mn = torch.einsum("aik,aid->akd", r, x) / nk[..., None]
        vn = torch.stack([(r[..., k, None] * (x - mn[:, k, None]) ** 2).sum(1) for k in range(K)], 1)
        vn = vn / nk[..., None] + var_floor
        delta = (mn - m).abs().amax((1, 2))
        mu[a], var[a], pi[a] = mn, vn, nk / ww.sum(1, keepdim=True).clamp_min(1)
        done = delta < eps
        used[a[done]] = it + 1
        active[a[done]] = False
    paper = mu[torch.arange(N), mu.sum(-1).argmax(1)]
    return paper.numpy(), used.numpy()


def grid_centers(n_pix, s):
    n = int(np.ceil((n_pix - 1) / s)) + 1
    return np.linspace(0, n_pix - 1, n)


def sample_offsets(b, n=N_SAMPLES, seed=0):
    """One fixed random sample pattern inside a b x b block, reused for every block."""
    yy, xx = np.mgrid[-(b // 2): b // 2 + 1, -(b // 2): b // 2 + 1]
    allo = np.c_[yy.ravel(), xx.ravel()]
    if len(allo) <= n:
        return allo
    return allo[np.random.default_rng(seed).choice(len(allo), n, replace=False)]


def block_samples(rgb, b, s):
    H, W, _ = rgb.shape
    cy, cx = grid_centers(H, s), grid_centers(W, s)
    off = sample_offsets(b)
    iy = np.clip(np.round(cy).astype(int)[:, None, None] + off[None, None, :, 0], 0, H - 1)
    ix = np.clip(np.round(cx).astype(int)[None, :, None] + off[None, None, :, 1], 0, W - 1)
    iy = np.broadcast_to(iy, (len(cy), len(cx), len(off))).reshape(-1, len(off))
    ix = np.broadcast_to(ix, (len(cy), len(cx), len(off))).reshape(-1, len(off))
    return dict(cy=cy, cx=cx, iy=iy, ix=ix, X=rgb[iy, ix], b=b, s=s)


def local_paper(S, wt, min_count):
    """GMM paper colour for every block with weight >= min_count; the others are holes."""
    valid = wt.sum(1) >= min_count
    paper = np.zeros((len(wt), 3), np.float32)
    iters = np.zeros(len(wt), np.int32)
    if valid.any():
        paper[valid], iters[valid] = gmm_paper(S["X"][valid], wt[valid])
    shape = (len(S["cy"]), len(S["cx"]))
    return paper.reshape(*shape, 3), valid.reshape(shape), iters.reshape(shape)


def fill_holes(grid, valid):
    if valid.all() or not valid.any():
        return grid
    idx = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return grid[idx[0], idx[1]]


_G3 = np.exp(-np.arange(-1, 2) ** 2 / (2 * 2.5 ** 2))
GAUSS3 = np.outer(_G3, _G3) / np.outer(_G3, _G3).sum()


def smooth_grid(grid):
    """Bako's grid filter: 3x3 median, then 3x3 Gaussian (sigma 2.5), per channel."""
    if grid.ndim == 2:
        return ndi.convolve(ndi.median_filter(grid, size=3, mode="nearest"), GAUSS3, mode="nearest")
    return np.stack([smooth_grid(grid[..., c]) for c in range(grid.shape[-1])], -1)


def lanczos_matrix(n_out, centers, a=4):
    """[n_out, n] Lanczos-a interpolation from evenly spaced centres starting at pixel 0 (border taps clamped)."""
    n = len(centers)
    step = centers[1] - centers[0] if n > 1 else 1.0
    u = np.arange(n_out) / step
    base = np.floor(u).astype(int)
    M = np.zeros((n_out, n), np.float32)
    rows = np.arange(n_out)
    for t in range(-a + 1, a + 1):
        j = base + t
        x = u - j
        wgt = np.sinc(x) * np.sinc(x / a) * (np.abs(x) < a)
        np.add.at(M, (rows, np.clip(j, 0, n - 1)), wgt.astype(np.float32))
    return M / M.sum(1, keepdims=True)


def upsample(grid, cy, cx, shape):
    My, Mx = lanczos_matrix(shape[0], cy), lanczos_matrix(shape[1], cx)
    if grid.ndim == 2:
        return My @ grid.astype(np.float32) @ Mx.T
    return np.stack([My @ grid[..., c].astype(np.float32) @ Mx.T for c in range(grid.shape[-1])], -1)


def global_reference(rgb, page, paper_full, n=1000, seed=1):
    """Bako's g: the paper map at the pixel nearest the brightest mean mu* of a GMM on 1000 page pixels.
    Returns (g, mu*)."""
    ys, xs = np.nonzero(page)
    pick = np.random.default_rng(seed).choice(len(ys), min(n, len(ys)), replace=False)
    mu_star = gmm_paper(rgb[ys[pick], xs[pick]][None], np.ones((1, len(pick)), np.float32))[0][0]
    sub = (slice(None, None, 2), slice(None, None, 2))
    d = ((rgb[sub] - mu_star) ** 2).sum(-1) + (~page[sub]) * 1e12
    y, x = np.unravel_index(np.argmin(d), d.shape)
    return paper_full[2 * y, 2 * x].copy(), mu_star


def bako(rgb, page, b=21, s=None):
    """Bako's paper-colour map at block size b, stride b - 1."""
    s = s or b - 1
    S = block_samples(rgb, b, s)
    wt = page[S["iy"], S["ix"]].astype(np.float32)
    raw, valid, iters = local_paper(S, wt, min_count=0.5 * wt.shape[1])
    grid = smooth_grid(fill_holes(raw, valid))
    paper = np.maximum(upsample(grid, S["cy"], S["cx"], rgb.shape[:2]), 1.0)
    g, mu_star = global_reference(rgb, page, paper)
    return dict(paper=paper, g=g, mu_star=mu_star, grid=grid, raw_grid=raw, valid=valid,
                em_iters=iters, samples=S, b=b, s=s)


def apply_gain(rgb, paper, g, page, T=T_WHITE, gmax=G_MAX):
    """c * T / max(l, g / gmax) on the page (Bako's c * g / l times the constant T / g), c * T / g off it."""
    out = rgb * (T / np.maximum(paper, g / gmax))
    return np.where(page[..., None], out, rgb * (T / g))


def stroke_width(rgb, page, rel=0.5):
    """Stroke width (px) measured on the photo: Crofton estimate 2A / ((pi/4) N) on a contrast ink mask,
    counted only where the background is lit and flat. A ink pixels, N ink/paper neighbour pairs."""
    Y = luma(rgb)
    H, W = Y.shape
    m = odd(0.02 * max(H, W))
    M0 = ndi.gaussian_filter(ndi.maximum_filter(Y, size=m), m / 4)
    C = 1.0 - Y / np.maximum(M0, 1.0)
    inner = ndi.binary_erosion(page, iterations=3)
    ink = C > 0.5 * np.percentile(C[inner], 99)
    ink = ndi.median_filter(ink.astype(np.uint8), size=3).astype(bool)
    flat = ndi.minimum_filter(M0, size=m) / np.maximum(M0, 1.0) >= 0.85
    info = {}
    for r in (rel, 0.3):
        R = inner & (M0 >= r * np.percentile(M0[inner], 95)) & flat
        A = int((ink & R).sum())
        Nh = ((ink[:, 1:] != ink[:, :-1]) & R[:, 1:] & R[:, :-1]).sum()
        Nv = ((ink[1:] != ink[:-1]) & R[1:] & R[:-1]).sum()
        N = int(Nh + Nv)
        info.update(A=A, N=N, rel=r, reliable_frac=float(R.mean()))
        if A >= 5000 and N > 0:
            return 2.0 * A / ((np.pi / 4) * N), info
    return float("nan"), info


def block_from_width(w, k=K_STAR):
    if w is None or not np.isfinite(w):
        w = DEFAULT_W
    return int(np.clip(odd(k * w), 7, 151))


def mod2_applies(delta, shadow_frac, delta_thr):
    """Mod-2 gate: clear shadow/lit contrast, and the shadow covers 2-98 % of the page."""
    return bool(np.isfinite(delta) and delta >= delta_thr and 0.02 <= shadow_frac <= 0.98)


def closing_bg(chan, w, mult=3.0):
    """Ink-free background: grey closing at half resolution (element ~ mult * w full-res px), Gaussian w/4,
    back up. Removes strokes but keeps the step edges of shadows."""
    h = down2(chan)
    c = ndi.grey_closing(h, size=(odd(mult * w / 2),) * 2, mode="nearest")
    c = ndi.gaussian_filter(c, w / 4)
    return np.maximum(up_to(c, chan.shape, order=1), 1.0)


def _side_pipeline(raw_grid, valid, S, shape):
    g = smooth_grid(fill_holes(raw_grid, valid))
    return upsample(g, S["cy"], S["cx"], shape)


def _remove_small(mask, min_area):
    """Drop components and holes smaller than min_area px."""
    lab, n = ndi.label(mask)
    if n:
        sizes = ndi.sum(mask, lab, np.arange(1, n + 1))
        mask = mask & np.isin(lab, 1 + np.flatnonzero(sizes >= min_area))
    lab, n = ndi.label(~mask)
    if n:
        sizes = ndi.sum(~mask, lab, np.arange(1, n + 1))
        mask = mask | np.isin(lab, 1 + np.flatnonzero(sizes < min_area))
    return mask


def region_refine(rgb, page, base, w, matte=True, P=None):
    """Mod 2 on top of a Mod-1 Bako result `base`.

    1. Coarse shadow mask: Otsu on log-luma of the Mod-1 grid; delta = shadow/lit log contrast.
    2. Ink-free background P (closing), pi = log P.
    3. In a band around the coarse boundary, a fine mask M from P's own Otsu threshold.
    4. Paper colour re-estimated on each side of M (GMM on each side's samples of straddling blocks)
       -> l_S, l_L, and P's per-side levels pi_S, pi_L.
    5. Matte W = (pi_L - pi) / (pi_L - pi_S) near the boundary, feathered into M;
       l = exp(W log l_S + (1 - W) log l_L).
    The caller applies the gate (mod2_applies).
    """
    shape = rgb.shape[:2]
    S = base["samples"]
    s = base["s"]
    grid0 = base["grid"]
    valid0 = base["valid"]

    x = np.log(np.maximum(luma(grid0), 1.0))
    t, mu_s, mu_l = otsu(x[valid0])
    delta = mu_l - mu_s
    Sg = fill_holes(x < t, valid0)
    Sg = ndi.binary_closing(ndi.binary_opening(Sg, np.ones((3, 3))), np.ones((3, 3)))
    shadow_frac = float(Sg[valid0].mean())

    Y = luma(rgb)
    if P is None:
        P = closing_bg(Y, w)
    if Sg.all() or not Sg.any():
        return dict(paper=base["paper"], W=np.zeros(shape, np.float32), M=np.zeros(shape, bool), delta=float(delta),
                    shadow_frac=shadow_frac, h=float("nan"), penumbra_w=0.0, otsu_t=float(t), n_valid_S=0,
                    n_valid_L=0, P=P, no_boundary=True)
    pi = np.log(np.maximum(P, 1.0))

    # masks and distances at half resolution
    hshape = (shape[0] // 2, shape[1] // 2)
    step_y = (shape[0] - 1) / max(len(S["cy"]) - 1, 1)
    step_x = (shape[1] - 1) / max(len(S["cx"]) - 1, 1)
    yy = np.clip(np.rint(np.arange(hshape[0]) * 2 / step_y).astype(int), 0, Sg.shape[0] - 1)
    xx = np.clip(np.rint(np.arange(hshape[1]) * 2 / step_x).astype(int), 0, Sg.shape[1] - 1)
    Sup = Sg[yy[:, None], xx[None, :]]
    d_c = 2.0 * np.where(Sup, ndi.distance_transform_edt(Sup), ndi.distance_transform_edt(~Sup))
    pi_h = down2(pi)
    pageh = down2(page.astype(np.float32)) > 0.5
    grad = np.hypot(*np.gradient(ndi.gaussian_filter(pi_h, w / 2)))
    near = (d_c <= 2 * s) & pageh
    if near.sum() > 100 and delta > 0:
        wp = delta / max(np.percentile(grad[near], 95) / 2.0, 1e-6)   # penumbra width, full-res px
    else:
        wp = 0.0
    h = float(np.clip(max(2 * s, wp / 2), 2 * s, 8 * s))
    band = d_c <= h

    M = Sup.copy()
    inb = band & pageh
    if inb.sum() > 100:
        tb, _, _ = otsu(pi_h[inb])
        Mb = pi_h < tb
        r = max(1, int(round(s / 4)))
        disk = (np.add.outer(np.arange(-r, r + 1) ** 2, np.arange(-r, r + 1) ** 2) <= r * r)
        Mb = ndi.binary_closing(ndi.binary_opening(Mb, disk), disk)
        M = np.where(band, Mb, Sup)
        M = _remove_small(M, (2 * s) ** 2 / 4)
    M_full = up_to(M.astype(np.float32), shape, order=0) > 0.5
    if M.all() or not M.any():
        return dict(paper=base["paper"], W=np.zeros(shape, np.float32), M=M_full, delta=float(delta),
                    shadow_frac=shadow_frac, h=h, penumbra_w=float(wp), otsu_t=float(t), n_valid_S=0, n_valid_L=0,
                    P=P, no_boundary=True)
    d_M = 2.0 * np.where(M, ndi.distance_transform_edt(M), ndi.distance_transform_edt(~M))

    on_page = page[S["iy"], S["ix"]]
    side = M_full[S["iy"], S["ix"]]
    wS = (on_page & side).astype(np.float32)
    wL = (on_page & ~side).astype(np.float32)
    nS, nL = wS.sum(1), wL.sum(1)
    raw0 = base["raw_grid"].reshape(-1, 3)
    v0 = valid0.ravel()
    straddle = (nS >= 1) & (nL >= 1)
    gshape = valid0.shape
    pis = pi[S["iy"], S["ix"]]
    out = {}
    for name, wX, nX in (("S", wS, nS), ("L", wL, nL)):
        grid = raw0.copy()
        valid = v0 & (nX >= 1) & ~straddle          # one-sided blocks keep their Mod-1 estimate
        st = straddle & (nX >= 30)
        if st.any():
            grid[st] = gmm_paper(S["X"][st], wX[st])[0]
        valid = valid | st
        pmed = np.full(len(nX), np.nan, np.float32)
        ok = valid & (nX >= 1)
        masked = np.where(wX[ok] > 0, pis[ok], np.nan)
        pmed[ok] = np.nanmedian(masked, axis=1)
        valid = valid & np.isfinite(pmed)
        if not valid.any():
            valid = v0.copy()
            pmed = np.where(np.isfinite(pmed), pmed, np.nanmedian(pmed))
        lX = np.maximum(_side_pipeline(grid.reshape(*gshape, 3), valid.reshape(gshape), S, shape), 1.0)
        piX = _side_pipeline(pmed.reshape(gshape), valid.reshape(gshape), S, shape)
        out[name] = (lX, piX, int(valid.sum()))
    lS, piS, nvS = out["S"]
    lL, piL, nvL = out["L"]

    Mf = M_full.astype(np.float32)
    if matte:
        dpi = piL - piS
        Wm = np.clip((piL - pi) / np.where(np.abs(dpi) < 1e-6, 1e-6, dpi), 0.0, 1.0)
        Wm = np.where(dpi >= 0.1, Wm, ndi.gaussian_filter(Mf, s))
        beta = np.clip(2.0 - 2.0 * up_to(d_M, shape, order=1) / h, 0.0, 1.0)
        Wt = beta * Wm + (1.0 - beta) * Mf
        Wt = ndi.gaussian_filter(Wt, w / 2)
    else:                                            # "M2-hard" ablation: no matte
        Wt = ndi.gaussian_filter(Mf, w)
    paper = np.exp(Wt[..., None] * np.log(lS) + (1.0 - Wt[..., None]) * np.log(lL))
    return dict(paper=paper.astype(np.float32), W=Wt.astype(np.float32), M=M_full, delta=float(delta),
                shadow_frac=shadow_frac, h=h, penumbra_w=float(wp), otsu_t=float(t),
                n_valid_S=nvS, n_valid_L=nvL, P=P)


def restore(rgb, corners, method, block=21, w=None, k=K_STAR, close_mult=3.0):
    """(float output, info) for one photo and one method in METHODS.
    For region*, info also holds the Mod-1 output, so the caller can apply the gate."""
    if method == "raw":
        return rgb.copy(), {}
    page = page_mask(rgb.shape[:2], corners)
    info = {}
    if method in ("adaptive", "region", "region_hard", "closediv"):
        if w is None or not np.isfinite(w):
            w, info["width_info"] = stroke_width(rgb, page)
        if not np.isfinite(w):
            w = DEFAULT_W
            info["w_fallback"] = True
        info["w"] = float(w)
    if method == "global":
        _, mu_star = global_reference(rgb, page, np.zeros_like(rgb))
        return rgb * (T_WHITE / mu_star), {"mu_star": mu_star}
    if method == "closediv":
        P = np.stack([closing_bg(rgb[..., c], w, close_mult) for c in range(3)], -1)
        _, mu_star = global_reference(rgb, page, np.zeros_like(rgb))
        return apply_gain(rgb, P, mu_star, page), dict(info, mu_star=mu_star)
    b = block if method == "bako" else block_from_width(w, k)
    base = bako(rgb, page, b)
    info.update(b=b, g=base["g"], mu_star=base["mu_star"],
                em_iter_p50=float(np.median(base["em_iters"][base["valid"]])),
                em_iter_max=int(base["em_iters"].max()),
                cap_frac=float((base["paper"] < base["g"] / G_MAX).any(-1)[page].mean()),
                unrecoverable_frac=float((luma(base["paper"]) < 8)[page].mean()))
    out1 = apply_gain(rgb, base["paper"], base["g"], page)
    if method in ("bako", "adaptive"):
        return out1, info
    rr = region_refine(rgb, page, base, w, matte=(method == "region"))
    info.update({key: rr[key] for key in ("delta", "shadow_frac", "h", "penumbra_w", "n_valid_S", "n_valid_L")})
    info.update(mod1_output=out1, W=rr["W"], M=rr["M"], paper_mod1=base["paper"], paper_mod2=rr["paper"])
    return apply_gain(rgb, rr["paper"], base["g"], page), info


def remove_shadow(rgb, corners, k=K_STAR, delta=DELTA_STAR):
    """Our method, Mod 1 + Mod 2: Mod 2 is used only where its gate passes, otherwise the Mod-1 output."""
    out, info = restore(rgb, corners, "region", k=k)
    info["mod2"] = mod2_applies(info["delta"], info["shadow_frac"], delta)
    return (out if info["mod2"] else info["mod1_output"]), info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--method", choices=METHODS, default="region")
    ap.add_argument("--align", type=Path, help="the photo's .align.json; default: found from the photo")
    ap.add_argument("--block", type=int, default=21, help="block size for --method bako")
    ap.add_argument("--k", type=float, default=K_STAR, help="Mod 1: block size = odd(k * stroke width)")
    ap.add_argument("--delta", type=float, default=DELTA_STAR, help="Mod 2 gate on the shadow/lit log contrast")
    ap.add_argument("--close-mult", type=float, default=3.0, help="closediv: closing element = mult * w")
    args = ap.parse_args()
    rgb, icc = load_rgb(args.input)
    align = args.align or args.input.with_suffix(".align.json")
    if align.exists():
        corners = json.loads(align.read_text())["page_corners_photo_px"]
    else:
        corners = page_corners(rgb.astype(np.uint8))
    if args.method == "region":
        out, info = remove_shadow(rgb, corners, args.k, args.delta)
        if not info["mod2"]:
            print(f"gate: delta {info['delta']:.2f} or shadow fraction {info['shadow_frac']:.2f} -> Mod 1 output")
    else:
        out, info = restore(rgb, corners, args.method, block=args.block, k=args.k, close_mult=args.close_mult)
    save_rgb(args.output, out, icc)
    print({key: v for key, v in info.items() if np.isscalar(v)})


if __name__ == "__main__":
    main()
