"""Training pairs for adapting DE-GAN to phone photos of pencil/pen notes with marker bleed.

No pixel of any bleed sheet (bleed/inputs, bleed/archive) is used. Stroke shapes
come from IAM training lines (many writers; prepare_iam.py) and the blur module's
clean photos (a different writer and different paper);
paper, grid, bleed texture and camera effects are procedural. The second stream is
DIBCO patches, optionally with mirrored-ink show-through from another DIBCO page.

    uv run bleed/learned/synth.py --preview out.png     # look at samples

Convention everywhere: float images in [0, 1], paper = 1; target is 1 on paper,
0 on front-side ink.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE / 'data'
RAW = DATA / 'raw'
P = 256
# Page scale at which a marker stroke is ~7 px wide and an x-height ~30 px, i.e.
# the size of reverse-side marker in our fronts resized to a 2000 px long side.
ASSET_LONG_SIDE = 1130

# (degraded, ground truth) globs per DIBCO year; H-DIBCO 2018 is held out for validation.
DIBCO = {
    '2009hw': ('x_d09_hw/*/H*.bmp', 'x_d09_hw_gt/*/H*.tiff'),
    '2009pr': ('x_d09_pr/*/P*.bmp', 'x_d09_pr_gt/*/P*.tiff'),
    '2010': ('x_d10/H*.*', 'x_d10_gt/H*_estGT.tiff'),
    '2016': ('x_d16/*/*.bmp', 'x_d16_gt/*/*_gt.bmp'),
    '2017': ('x_d17/*/*.bmp', 'x_d17_gt/*/*_gt.bmp'),
    '2018': ('x_d18/*/*.bmp', 'x_d18_gt/*/*_gt.bmp'),
    '2019A': ('x_d19a/*/*.bmp', 'x_d19a_gt/*/*.bmp'),
}
DIBCO_TRAIN = ['2009hw', '2009pr', '2010', '2016', '2017', '2019A']
DIBCO_VAL = ['2018']


def _key(path):
    digits = ''.join(c for c in path.stem.split('_')[0] if c.isdigit())
    return path.stem[0].isalpha() and path.stem[0], int(digits or 0)


def dibco_pairs(years):
    """[(gray float image, bool ink mask)] for the given DIBCO years."""
    from PIL import Image

    pairs = []
    for year in years:
        images, truths = (sorted(RAW.glob(g), key=_key) for g in DIBCO[year])
        if not images or len(images) != len(truths):
            raise FileNotFoundError(f'DIBCO {year}: {len(images)} images, {len(truths)} GT under {RAW}; run get_data.py')
        for image, truth in zip(images, truths):
            if _key(image) != _key(truth):
                raise ValueError(f'DIBCO {year}: {image.name} does not pair with {truth.name}')
            gray = np.asarray(Image.open(image).convert('L'), np.float32) / 255
            ink = np.asarray(Image.open(truth).convert('L')) < 128
            if gray.shape != ink.shape:
                raise ValueError(f'{image}: image {gray.shape} and GT {ink.shape} differ')
            pairs.append((gray, ink))
    return pairs


def thin(mask):
    """Zhang-Suen skeleton of a bool mask (vectorised)."""
    img = np.pad(mask.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            count = sum(ring[:8])
            turns = sum((ring[i] == 0) & (ring[i + 1] == 1) for i in range(8))
            a, b = (p2 * p4 * p6, p4 * p6 * p8) if step == 0 else (p2 * p4 * p8, p2 * p6 * p8)
            kill = (img[1:-1, 1:-1] == 1) & (count >= 2) & (count <= 6) & (turns == 1) & (a == 0) & (b == 0)
            if kill.any():
                img[1:-1, 1:-1][kill] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def page_strokes(path):
    """Bool ink mask of a clean note photographed on a dark desk, at ASSET_LONG_SIDE."""
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(Image.open(path)).convert('L')
    scale = ASSET_LONG_SIDE / max(image.size)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    gray = np.asarray(image, np.uint8)
    _, bright = cv2.threshold(cv2.GaussianBlur(gray, (0, 0), 5), 0, 255, cv2.THRESH_OTSU)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    page = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    hull = cv2.convexHull(cv2.findNonZero(page))
    page = cv2.erode(cv2.fillConvexPoly(np.zeros_like(page), hull, 1), np.ones((25, 25), np.uint8)) > 0
    paper = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)), (0, 0), 4)
    ratio = gray.astype(np.float32) / np.maximum(paper, 1)
    ink = (ratio < 0.62) & page
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    for i in range(1, count):  # drop specks, rules/page edges, punched holes (solid round blobs)
        x, y, w, h, area = stats[i]
        if area < 6 or w > 12 * h or h > 12 * w or (area > 60 and 0.75 < w / h < 1.33 and area > 0.68 * w * h):
            ink[labels == i] = False
    return ink


def build_assets(force=False):
    """Stroke masks and skeletons from the blur module's clean marker pages; cached."""
    cache = DATA / 'assets.npz'
    if cache.exists() and not force:
        loaded = np.load(cache)
        return [(loaded[f'mask{i}'], loaded[f'thin{i}']) for i in range(len(loaded.files) // 2)]
    pages = sorted(p for p in (ROOT / 'blur/inputs').iterdir()
                   if p.stem.endswith('_clean') and p.suffix.lower() in {'.jpg', '.jpeg'})
    assets = []
    for page in pages:
        mask = page_strokes(page)
        if mask.mean() < 0.02:  # faint pencil pages give unreliable masks; marker pages only
            print(f'skip {page.name}: ink fraction {mask.mean():.3f}')
            continue
        assets.append((mask, thin(mask)))
        print(f'{page.name}: ink {mask.mean():.3f}, skeleton {assets[-1][1].mean():.4f}')
    if not assets:
        raise FileNotFoundError('No clean marker pages found in blur/inputs')
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f'mask{i}': a for i, (a, _) in enumerate(assets)},
                        **{f'thin{i}': b for i, (_, b) in enumerate(assets)})
    return assets


def smooth_noise(rng, sigma, shape=(P, P)):
    noise = cv2.GaussianBlur(rng.standard_normal(shape).astype(np.float32), (0, 0), sigma)
    return noise / (noise.std() + 1e-6)


def blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma) if sigma > 0.05 else image


def warp_crop(rng, layer, scale, mirror=False, angle=4.0):
    """Random 256x256 view of a page layer, centred on a random inked point."""
    layer = layer.astype(np.float32)
    ys, xs = np.nonzero(layer)
    i = rng.integers(len(ys))
    cx, cy = xs[i] + rng.uniform(-60, 60), ys[i] + rng.uniform(-60, 60)
    m = cv2.getRotationMatrix2D((float(cx), float(cy)), rng.uniform(-angle, angle), scale)
    m[:, 2] += (P / 2 - cx, P / 2 - cy)
    out = cv2.warpAffine(layer, m, (P, P), flags=cv2.INTER_LINEAR)
    return out[:, ::-1].copy() if mirror else out


def stroke(mask, width):
    """Grow a (soft) mask so thin lines become about `width` px wide."""
    binary = (mask > 0.25).astype(np.uint8)
    extra = max(0, int(round(width)) - 1)
    if extra:
        binary = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (extra + 1, extra + 1)))
    return binary.astype(np.float32)


def scribble(rng):
    canvas = np.zeros((P, P), np.uint8)
    for _ in range(rng.integers(1, 4)):
        t = np.linspace(0, 1, 60)
        x = rng.uniform(-40, 296) + t * rng.uniform(-300, 300) + 25 * np.sin(t * rng.uniform(15, 50))
        y = rng.uniform(0, 256) + rng.uniform(15, 45) * np.sin(t * rng.uniform(15, 60) + rng.uniform(0, 6))
        cv2.polylines(canvas, [np.stack([x, y], 1).astype(np.int32)], False, 1, int(rng.integers(5, 12)))
    return canvas.astype(np.float32)


def paper(rng, zoom=1.0):
    yy, xx = np.mgrid[:P, :P].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi)
    sheet = rng.uniform(0.5, 0.95) + rng.uniform(0, 0.12) * ((xx - 128) * np.cos(angle) + (yy - 128) * np.sin(angle)) / 128
    sheet = sheet + 0.03 * smooth_noise(rng, 50) + rng.uniform(0.004, 0.015) * smooth_noise(rng, rng.uniform(0.8, 2))
    kind = rng.random()
    if kind < 0.85:  # squared (most of our sheets) or ruled; else blank
        theta = np.deg2rad(rng.uniform(-4, 4))
        period, width, dark = zoom * rng.uniform(34, 62), zoom * rng.uniform(0.6, 1.6), rng.uniform(0.05, 0.25)
        for k, direction in enumerate((theta, theta + np.pi / 2)):
            if k == 1 and kind > 0.75:
                break
            u = xx * np.sin(direction) + yy * np.cos(direction) + rng.uniform(0, period)
            distance = np.abs((u + period / 2) % period - period / 2)
            sheet = sheet * (1 - dark * np.exp(-(distance / width) ** 2))
    return sheet


def bleed_density(rng, shape_mask, zoom=1.0):
    """Density of marker seen through the sheet: wide, nearly solid, finely speckled.

    Ranges were set after pass 1 kept real bleed as ink: on the development sheets
    the bleed is as dark as, or darker than, the front pencil, with fairly crisp edges.
    Pooled near-black spots were added after pass 4 left them behind as specks."""
    z = zoom
    soft = blur(shape_mask, z * rng.uniform(0.8, 2.0))
    ragged = (soft + rng.uniform(0.04, 0.16) * smooth_noise(rng, z * rng.uniform(1.0, 2.5)) > 0.5).astype(np.float32)
    speckle = np.clip(rng.uniform(0.8, 0.95) + rng.uniform(0.06, 0.3) * smooth_noise(rng, z * rng.uniform(0.5, 1.6)), 0.2, 1.1)
    blotch = np.clip(1 + rng.uniform(0.05, 0.25) * smooth_noise(rng, z * rng.uniform(6, 14)), 0.5, 1.25)
    density = blur(ragged, z * rng.uniform(0.5, 1.8)) * speckle * blotch * rng.uniform(0.3, 0.92)
    if rng.random() < 0.6:
        pools = blur((smooth_noise(rng, z * rng.uniform(2, 5)) > rng.uniform(0.6, 1.6)).astype(np.float32) * ragged, z * rng.uniform(0.5, 1.2))
        density = np.maximum(density, pools * rng.uniform(0.75, 0.97))
    return np.clip(density, 0, 0.97)


def camera(rng, image, zoom=1.0):
    image = blur(image, zoom * rng.uniform(0, 0.9))
    image = image + rng.uniform(0.004, 0.02) * rng.standard_normal(image.shape).astype(np.float32)
    image = np.clip(image, 0, 1) ** rng.uniform(0.8, 1.25)
    if rng.random() < 0.7:
        ok, code = cv2.imencode('.jpg', (image * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))])
        image = cv2.imdecode(code, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    return np.clip(image, 0, 1).astype(np.float32)


_IAM = None


def iam_lines():
    """Bool stroke masks of IAM training lines (prepare_iam.py), or [] if not prepared."""
    global _IAM
    if _IAM is None:
        path = DATA / 'iam_lines.npz'
        _IAM = []
        if path.exists():
            saved = np.load(path)
            bits, offsets = saved['bits'], saved['offsets']
            _IAM = [np.unpackbits(bits[offsets[i]:offsets[i + 1]])[:h * w].reshape(h, w).astype(bool)
                    for i, (h, w) in enumerate(saved['shapes'])]
    return _IAM


def paste_line(rng, canvas, line, scale, x0, y_centre, mirror=False):
    start = rng.integers(0, max(1, line.shape[1] - 500))
    piece = cv2.resize(line[:, start:start + 500].astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if mirror:
        piece = piece[:, ::-1]
    h, w = piece.shape
    y0, x0 = int(y_centre - h / 2), int(x0)
    ys, xs = slice(max(0, y0), min(P, y0 + h)), slice(max(0, x0), min(P, x0 + w))
    if ys.start < ys.stop and xs.start < xs.stop:
        canvas[ys, xs] = np.maximum(canvas[ys, xs], piece[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0])


def line_layout(rng, lines):
    """Front lines with mirrored, larger reverse-side lines on the same rows, as on our sheets."""
    front, reverse = np.zeros((P, P), np.float32), np.zeros((P, P), np.float32)
    spacing, scale = rng.uniform(75, 115), rng.uniform(0.5, 0.95)
    y = rng.uniform(-20, spacing)
    while y < P + 40:
        if rng.random() < 0.85:
            paste_line(rng, front, lines[rng.integers(len(lines))], scale, rng.uniform(-150, 170), y)
        if rng.random() < 0.88:
            paste_line(rng, reverse, lines[rng.integers(len(lines))], scale * rng.uniform(1.0, 1.5),
                       rng.uniform(-300, 120), y + rng.uniform(-15, 15), mirror=True)
        y += spacing
    return front, reverse


def magnify(mask, zoom):
    """Centre crop of a geometry mask blown up by `zoom` (strokes get `zoom` times wider)."""
    if zoom <= 1.01:
        return mask
    n = int(round(P / zoom))
    o = (P - n) // 2
    return (cv2.resize(mask[o:o + n, o:o + n], (P, P), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.float32)


def photo_sample(rng, assets, lines=None, max_zoom=2.0):
    """(input, target, bleed density) for one synthetic phone-photo patch.

    With IAM `lines`, 60 % of patches use the line layout (many writers); the rest
    use views of the clean marker pages. Geometry is drawn for a 2000 px page and
    magnified by a random zoom up to `max_zoom`, so the network also sees strokes
    at native camera resolution (4000 px), where faint pencil stays visible in bleed."""
    style = rng.random()
    zoom = rng.uniform(1.0, max_zoom)
    reverse = None
    if lines and rng.random() < 0.6:
        front, reverse = line_layout(rng, lines)
        if style < 0.15:  # bold front writing (sheet05-like)
            front, darkness, sharp = stroke(front, rng.uniform(5, 9)), rng.uniform(0.75, 0.95), rng.uniform(0.5, 1.0)
        else:
            front = stroke(front, rng.uniform(1, 3.5))
        reverse = stroke(reverse, rng.uniform(6, 12))
    else:
        mask, skeleton = assets[rng.integers(len(assets))]
        scale = rng.uniform(0.75, 1.35)
        thin_page = cv2.dilate(skeleton.astype(np.uint8), np.ones((2, 2), np.uint8))
        if style < 0.15:
            front = stroke(warp_crop(rng, mask, scale), 1) if rng.random() < 0.5 else stroke(warp_crop(rng, thin_page, scale), rng.uniform(5, 9))
            darkness, sharp = rng.uniform(0.75, 0.95), rng.uniform(0.5, 1.0)
        else:
            front = stroke(warp_crop(rng, thin_page, scale), rng.uniform(2, 5.5))
    if style >= 0.15:  # thin pencil (faint) or pen (dark)
        darkness, sharp = (rng.uniform(0.18, 0.6), rng.uniform(0.6, 1.1)) if style < 0.5 else (rng.uniform(0.55, 0.92), rng.uniform(0.4, 0.9))
    front, sharp = magnify(front, zoom), sharp * zoom
    if rng.random() < 0.12:
        front[:] = 0  # bleed-only patch
    front_density = blur(front, sharp) * darkness
    if style < 0.5:  # graphite / ballpoint grain
        front_density = front_density * np.clip(0.85 + 0.2 * smooth_noise(rng, 0.7 * zoom), 0.4, 1.2)

    density = np.zeros((P, P), np.float32)
    if rng.random() < 0.9:
        if rng.random() < 0.12:
            shape = scribble(rng)
        elif reverse is not None:
            shape = reverse
        else:
            other, _ = assets[rng.integers(len(assets))]
            shape = stroke(warp_crop(rng, other, rng.uniform(0.8, 1.5), mirror=True), rng.uniform(1, 9))
        density = bleed_density(rng, magnify(shape, zoom), zoom)
    # Graphite and pen sit on the front surface, so at native resolution a stroke stays
    # a visibly darker line inside bleed (seen on sheet08); boost it there by a random amount.
    front_density = front_density * (1 + rng.uniform(0, 1.5) * density)
    image = paper(rng, zoom) * (1 - density) * (1 - np.clip(front_density, 0, 0.97))
    target = 1 - (blur(front, sharp) > 0.5).astype(np.float32)
    return camera(rng, image, zoom), target, density


def dibco_sample(rng, pairs):
    """A DIBCO patch; half the time with show-through from another page's mirrored ink."""
    gray, ink = pairs[rng.integers(len(pairs))]
    h, w = ink.shape
    y, x = rng.integers(0, max(1, h - P + 1)), rng.integers(0, max(1, w - P + 1))
    image = np.ones((P, P), np.float32)
    target = np.ones((P, P), np.float32)
    patch = gray[y:y + P, x:x + P]
    image[:patch.shape[0], :patch.shape[1]] = patch
    target[:patch.shape[0], :patch.shape[1]] = 1 - ink[y:y + P, x:x + P]
    if rng.random() < 0.5:
        _, other = pairs[rng.integers(len(pairs))]
        oy, ox = rng.integers(0, max(1, other.shape[0] - P + 1)), rng.integers(0, max(1, other.shape[1] - P + 1))
        ghost = np.zeros((P, P), np.float32)
        piece = other[oy:oy + P, ox:ox + P][:, ::-1]
        ghost[:piece.shape[0], :piece.shape[1]] = piece
        image = image * (1 - blur(ghost, rng.uniform(0.6, 2.0)) * rng.uniform(0.1, 0.5))
    if rng.random() < 0.5:
        image, target = image[:, ::-1].copy(), target[:, ::-1].copy()
    return image, target


def loss_weight(target, density, ink_in_bleed=4.0, paper_in_bleed=2.0):
    """Per-pixel BCE weight: more for front ink under bleed (lost strokes) and for
    paper inside bleed (leftover blobs), the two errors seen on the development sheets."""
    inside = density > 0.15
    return (1 + ink_in_bleed * (inside & (target < 0.5)) + paper_in_bleed * (inside & (target > 0.5))).astype(np.float32)


def batches(seed, batch, photo_fraction=0.7, years=DIBCO_TRAIN):
    """Endless generator of (input, target, weight) float32 arrays shaped (batch, 1, 256, 256)."""
    rng = np.random.default_rng(seed)
    assets, pairs, lines = build_assets(), dibco_pairs(years), iam_lines()
    while True:
        items = []
        for _ in range(batch):
            if rng.random() < photo_fraction:
                image, target, density = photo_sample(rng, assets, lines)
                items.append((image, target, loss_weight(target, density)))
            else:
                image, target = dibco_sample(rng, pairs)
                items.append((image, target, np.ones_like(target)))
        yield tuple(np.stack(part)[:, None] for part in zip(*items))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--preview', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rebuild', action='store_true')
    args = parser.parse_args()
    assets = build_assets(force=args.rebuild)
    rng = np.random.default_rng(args.seed)
    rows = []
    for _ in range(4):
        cells = [photo_sample(rng, assets, iam_lines())[:2] for _ in range(6)]
        rows += [np.hstack([c[0] for c in cells]), np.hstack([c[1] for c in cells])]
    cv2.imwrite(str(args.preview), (np.vstack(rows) * 255).astype(np.uint8))
    print(f'Wrote {args.preview}')


if __name__ == '__main__':
    sys.exit(main())
