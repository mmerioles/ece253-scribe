"""Training data for fine-tuning BEDSR-Net (see FINETUNE_PLAN.md).

FontCrops     clean handwriting-like crops rendered from OFL fonts, stroke width matched to inference
              at 2048x1536 (our photos: ~8.5 px there).
synth_shadow  random cast shadow, lighting and camera model applied to a batch on the GPU (or CPU).
JungPairs     the 57 real Jung training pairs as random resized crops.
Everything is seeded by (seed, sample index) or (seed, iteration), so a resumed run sees the same data.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
BASE = HERE.parent if HERE.name == "learned" and (HERE.parent / "inputs").is_dir() else HERE
FTDATA = BASE / "third_party" / "ftdata"

VAL_FONTS = ("Handlee-Regular.ttf", "Neucha.ttf", "SueEllenFrancisco-Regular.ttf")
STROKE_PX = (6.0, 10.5)          # stroke width at the 2048x1536 inference scale
WORDS = (
    "the of and to in is was it for on are with as his they be at one have this from or had by "
    "hot word but what some we can out other were all there when up use your how said an each "
    "she which do their time if will way about many then them write would like so these her "
    "long make thing see him two has look more day could go come did number sound no most "
    "people my over know water than call first who may down side been now find any new work "
    "part take get place made live where after back little only round man year came show every "
    "good me give our under name very through just form sentence great think say help low line "
    "differ turn cause much mean before move right boy old too same tell does set three want air "
    "well also play small end put home read hand port large spell add even land here must big "
    "high such follow act why ask men change went light kind off need house picture try us again "
    "animal point mother world near build self earth father head stand own page should country "
    "found answer school grow study still learn plant cover food sun four between state keep eye "
    "never last let thought city tree cross farm hard start might story saw far sea draw left late "
    "run while press close night real life few north open seem together next white children begin "
    "got walk example ease paper group always music those both mark often letter until mile river "
    "car feet care second book carry took science eat room friend began idea fish mountain stop "
    "once base hear horse cut sure watch color face wood main enough plain girl usual young ready "
    "above ever red list though feel talk bird soon body dog family direct pose leave song measure "
    "door product black short numeral class wind question happen complete ship area half rock "
    "order fire south problem piece told knew pass since top whole king space heard best hour "
    "better true during hundred five remember step early hold west ground interest reach fast verb "
    "sing listen six table travel less morning ten simple several vowel toward war lay against "
    "pattern slow center love person money serve appear road map rain rule govern pull cold notice "
    "voice unit power town fine certain fly fall lead cry dark machine note wait plan figure star "
    "box noun field rest correct able pound done beauty drive stood contain front teach week final "
    "gave green oh quick develop ocean warm free minute strong special mind behind clear tail "
    "produce fact street inch multiply nothing course stay wheel full force blue object decide "
    "surface deep moon island foot system busy test record boat common gold possible plane stead "
    "dry wonder laugh thousand ago ran check game shape equate miss brought heat snow tire bring "
    "yes distant fill east paint language among"
).split()


def font_paths(split):
    fonts = sorted((FTDATA / "fonts").glob("*.ttf"))
    if not fonts:
        raise SystemExit(f"no fonts in {FTDATA / 'fonts'} (run ft_get_data.sh)")
    val = [p for p in fonts if p.name in VAL_FONTS]
    return val if split == "val" else [p for p in fonts if p.name not in VAL_FONTS]


def crofton_width(mask):
    """Stroke width 2A / ((pi/4) N) of a binary ink mask, as in deshadow.stroke_width."""
    a = float(mask.sum())
    n = float((mask[:, 1:] != mask[:, :-1]).sum() + (mask[1:, :] != mask[:-1, :]).sum())
    return 2 * a / ((math.pi / 4) * n) if n else float("nan")


@functools.lru_cache(maxsize=512)
def _font(path, size):
    return ImageFont.truetype(path, size)


@functools.cache
def _natural_width(path):
    f = ImageFont.truetype(path, 100)
    im = Image.new("L", (2600, 220), 0)
    ImageDraw.Draw(im).text((20, 40), "The quick brown fox jumps over the lazy dog 12345", font=f, fill=255)
    return crofton_width(np.asarray(im) > 127)


def natural_width(path):
    """Stroke width (px) of the font at size 100, no thickening."""
    return _natural_width(str(path))


def random_line(rng, numbered):
    words = [WORDS[i] for i in rng.integers(0, len(WORDS), int(rng.integers(2, 7)))]
    if rng.random() < 0.3:
        words[0] = words[0].capitalize()
    s = " ".join(words)
    if rng.random() < 0.15:
        s += rng.choice([".", ",", "!", "?"])
    return (f"{int(rng.integers(1, 11))}. " if numbered else "") + s


def paper_and_ink(rng):
    lum = rng.uniform(0.84, 0.93)
    tint = rng.uniform(-0.025, 0.03)                       # > 0 warm, < 0 cool
    paper = np.clip(np.array([lum + tint, lum + 0.3 * tint, lum - tint]), 0, 1)
    kind = rng.choice(["black", "blue", "pencil"], p=[0.5, 0.35, 0.15])
    if kind == "black":
        ink = rng.uniform(0.06, 0.2, 3)
    elif kind == "blue":
        ink = np.array([rng.uniform(0.1, 0.25), rng.uniform(0.15, 0.3), rng.uniform(0.4, 0.65)])
    else:
        ink = np.full(3, rng.uniform(0.3, 0.45))
    opacity = rng.uniform(0.55, 0.85) if kind == "pencil" else rng.uniform(0.85, 1.0)
    return paper.astype(np.float32), ink.astype(np.float32), float(opacity)


def render_text_mask(rng, size_hw, fonts, stroke_px, n_lines=None, numbered_p=0.3, margin_x=None,
                     pitch=None, y0=None):
    """Antialiased ink coverage (H, W) in [0, 1]: lines of random words. margin_x set = page mode."""
    H, W = size_hw
    path = fonts[int(rng.integers(len(fonts)))]
    w_t = rng.uniform(*stroke_px)
    fsize = int(rng.uniform(10.0, 15.0) * w_t)
    thick = int(max(0, round((w_t - natural_width(path) * fsize / 100.0) / 2)))
    font = _font(str(path), fsize)
    pitch = pitch or rng.uniform(1.5, 2.6) * fsize
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    y = y0 if y0 is not None else rng.uniform(-pitch, 0.3 * pitch)
    count = 0
    while y < H and (n_lines is None or count < n_lines):
        x = margin_x if margin_x is not None else rng.uniform(-0.6 * W, 0.2 * W)
        text = random_line(rng, rng.random() < numbered_p)
        if margin_x is not None:                           # keep the line on the page
            x += rng.normal(0, 0.01 * W)
            while " " in text and font.getlength(text) > W - x - margin_x:
                text = text.rsplit(" ", 1)[0]
        d.text((x, y + rng.normal(0, 0.05 * fsize)), text, font=font, fill=255, stroke_width=thick,
               stroke_fill=255)
        y += pitch * rng.uniform(0.9, 1.1)
        count += 1
    im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    return np.asarray(im, np.float32) / 255.0, pitch


def compose(mask, paper, ink, opacity, rng, pitch=None, ruled_p=0.15):
    """Paper (sometimes with light blue ruled lines) with ink over it -> (H, W, 3) float32 in [0, 1]."""
    H, W = mask.shape
    img = np.broadcast_to(paper, (H, W, 3)).copy()
    if pitch and rng.random() < ruled_p:
        col = np.array([0.62, 0.72, 0.88], np.float32) * paper
        t = max(1, int(round(pitch * 0.03)))
        for yy in np.arange(rng.uniform(0, pitch), H, pitch):
            img[int(yy):int(yy) + t] = col
    a = (mask * opacity)[..., None]
    return img * (1 - a) + ink * a


class FontCrops(torch.utils.data.Dataset):
    """Endless clean crops; item i depends only on (seed, i)."""

    def __init__(self, split="train", size=256, seed=0, length=10 ** 9):
        self.fonts = font_paths(split)
        self.size, self.seed, self.length = size, seed, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, int(i)])
        S = self.size
        paper, ink, op = paper_and_ink(rng)
        if rng.random() < 0.08:                            # blank paper
            mask, pitch = np.zeros((S, S), np.float32), None
        else:
            mask, pitch = render_text_mask(rng, (S, S), self.fonts, STROKE_PX)
        clean = compose(mask, paper, ink, op, rng, pitch)
        return dict(clean=torch.from_numpy(np.ascontiguousarray(clean.transpose(2, 0, 1))),
                    paper=torch.from_numpy(paper))


def render_page(seed, hw=(2048, 1536), split="val"):
    """A whole sheet like ours (10 numbered lines, margins), for page-level validation."""
    rng = np.random.default_rng([seed, 7])
    H, W = hw
    paper, ink, op = paper_and_ink(rng)
    pitch = H * rng.uniform(0.075, 0.095)
    mask, pitch = render_text_mask(rng, hw, font_paths(split), (7.5, 9.5), n_lines=10, numbered_p=1.0,
                                   margin_x=0.06 * W, pitch=pitch, y0=0.05 * H)
    return compose(mask, paper, ink, op, rng, pitch).astype(np.float32), paper


def _phi(z):
    return 0.5 * (1 + torch.erf(z / math.sqrt(2)))


@torch.no_grad()
def synth_shadow(clean, g, return_shade=False):
    """clean (B, 3, H, W) in [0, 1] -> observed photo (B, 3, H, W), quantised to 8 bit.

    1-3 occluders (half-plane, ellipse or smooth blob), penumbra sigma 1-60 px (may vary along the edge),
    8 % no shadow and 8 % all shadow; tinted transmittance, exposure, light gradient, white balance,
    paper texture, optical blur, read + shot noise.
    """
    B, _, H, W = clean.shape
    dev = clean.device
    S = float(min(H, W))
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    xx, yy = xx[None, None], yy[None, None]
    b4 = (B, 1, 1, 1)

    def U(shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, generator=g, device=dev)

    free = torch.ones(B, 1, H, W, device=dev)
    q = torch.rand(b4, generator=g, device=dev)
    n_occ = 1 + (q > 0.55).long() + (q > 0.85).long()      # 1, 2 or 3 occluders
    for k in range(3):
        sigma0 = torch.exp(U(b4, math.log(1.0), math.log(60.0)))
        kind = torch.rand(b4, generator=g, device=dev)
        th = U(b4, 0, 2 * math.pi)
        px, py = U(b4, -0.2 * W, 1.2 * W), U(b4, -0.2 * H, 1.2 * H)
        nx, ny = torch.cos(th), torch.sin(th)
        d_half = (xx - px) * nx + (yy - py) * ny
        along = ((xx - W / 2) * (-ny) + (yy - H / 2) * nx) / S
        vary = (torch.rand(b4, generator=g, device=dev) < 0.3) * U(b4, -1.5, 1.5)
        s_half = _phi(d_half / (sigma0 * torch.exp(vary * along)))
        cx, cy = U(b4, -0.2 * W, 1.2 * W), U(b4, -0.2 * H, 1.2 * H)
        ax, ay = U(b4, 0.15 * S, 0.9 * S), U(b4, 0.15 * S, 0.9 * S)
        ph = U(b4, 0, math.pi)
        u = (xx - cx) * torch.cos(ph) + (yy - cy) * torch.sin(ph)
        v = -(xx - cx) * torch.sin(ph) + (yy - cy) * torch.cos(ph)
        r = torch.sqrt((u / ax) ** 2 + (v / ay) ** 2)
        s_ell = _phi((1 - r) * torch.sqrt(ax * ay) / sigma0)
        # blob: threshold a smooth noise field, distance ~ value / |gradient|
        gh = int(torch.randint(1, 4, (1,), generator=g, device=dev))
        f = torch.randn(B, 1, gh + 1, gh + 1, generator=g, device=dev)
        f = F.interpolate(f, size=(H, W), mode="bicubic", align_corners=False)
        f = (f - f.mean((2, 3), keepdim=True)) / (f.std((2, 3), keepdim=True) + 1e-6)
        gy_, gx_ = torch.gradient(f, dim=(2, 3))
        t = U(b4, -0.3, 0.9)
        s_blob = _phi((f - t) / (torch.sqrt(gx_ ** 2 + gy_ ** 2) + 1e-4) / sigma0)
        s_k = torch.where(kind < 0.55, s_half, torch.where(kind < 0.85, s_ell, s_blob))
        free = free * (1 - s_k * (n_occ > k).float())
    occ = 1 - free
    mode = torch.rand(b4, generator=g, device=dev)
    occ = torch.where(mode < 0.08, torch.zeros_like(occ), torch.where(mode < 0.16, torch.ones_like(occ), occ))

    a0 = U(b4, 0.2, 0.7)                                   # our raw photos: shadow/lit ~0.38
    tau = U(b4, -0.3, 1.0)                                 # > 0: warm shadow
    a = torch.cat([a0 * (1 + 0.15 * tau), a0, a0 * (1 - 0.25 * tau)], 1).clamp(0.05, 1.0)
    shade = 1 - (1 - a) * occ
    expo = U(b4, 0.6, 1.15)
    gxv, gyv = U(b4, -0.3, 0.3), U(b4, -0.3, 0.3)
    light = expo * (1 + gxv * (xx / W - 0.5) + gyv * (yy / H - 0.5))
    wb = U((B, 3, 1, 1), 0.92, 1.08)
    wb = wb / wb.mean(1, keepdim=True)
    tex = F.interpolate(torch.randn(B, 1, 17, 17, generator=g, device=dev), size=(H, W), mode="bicubic",
                        align_corners=False)
    tex = 1 + U(b4, 0.0, 0.02) * tex
    obs = clean * shade * light * wb * tex

    sig_b = U((B,), 0.0, 1.0)
    k = torch.arange(-2, 3, device=dev, dtype=torch.float32)
    ker = torch.exp(-(k[None] ** 2) / (2 * sig_b[:, None].clamp_min(1e-3) ** 2))
    ker = (ker / ker.sum(1, keepdim=True)).repeat_interleave(3, 0)
    x = obs.reshape(1, B * 3, H, W)
    x = F.conv2d(F.pad(x, (2, 2, 0, 0), mode="replicate"), ker[:, None, None, :], groups=B * 3)
    x = F.conv2d(F.pad(x, (0, 0, 2, 2), mode="replicate"), ker[:, None, :, None], groups=B * 3)
    obs = x.reshape(B, 3, H, W)
    read = U(b4, 0.5, 2.5) / 255.0
    shot = U(b4, 0.0, 2.5e-4)
    obs = obs + torch.randn(obs.shape, generator=g, device=dev) * torch.sqrt(read ** 2 + shot * obs.clamp_min(0))
    obs = torch.round(obs.clamp(0, 1) * 255) / 255
    return (obs, shade * light) if return_shade else obs


class JungPairs(torch.utils.data.Dataset):
    """Random resized crops (area 8-100 %, aspect 3/4-4/3, random h-flip) of the Jung pairs."""

    def __init__(self, split="train", size=256, seed=1, length=10 ** 9):
        root = FTDATA / "jung" / "dataset" / "Jung" / split
        names = sorted(p.name for p in (root / "img").glob("*.jpg"))
        if not names:
            raise SystemExit(f"no Jung pairs in {root} (run ft_get_data.sh)")
        self.img = [np.asarray(Image.open(root / "img" / n).convert("RGB")) for n in names]
        self.gt = [np.asarray(Image.open(root / "gt" / n).convert("RGB")) for n in names]
        self.bg = []
        for g in self.gt:                                  # paper colour of the shadow-free page
            y = g.mean(2)
            self.bg.append((np.median(g[y >= np.percentile(y, 40)], 0) / 255.0).astype(np.float32))
        self.size, self.seed, self.length = size, seed, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, int(i)])
        j = int(rng.integers(len(self.img)))
        H, W = self.img[j].shape[:2]
        for _ in range(10):
            area = rng.uniform(0.08, 1.0) * H * W
            ar = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
            w, h = int(round(math.sqrt(area * ar))), int(round(math.sqrt(area / ar)))
            if 0 < w <= W and 0 < h <= H:
                break
        else:
            w, h = min(W, H), min(W, H)
        x0, y0 = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
        flip = rng.random() < 0.5

        def crop(a):
            im = Image.fromarray(a[y0:y0 + h, x0:x0 + w]).resize((self.size, self.size), Image.BILINEAR)
            a = np.asarray(im, np.float32) / 255.0
            a = a[:, ::-1] if flip else a
            return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))

        return dict(obs=crop(self.img[j]), clean=crop(self.gt[j]), paper=torch.from_numpy(self.bg[j]))
