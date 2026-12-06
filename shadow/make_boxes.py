"""Line boxes for the shadow scans, and each photo aligned to its scan.

Writes sheetNN/perfect.boxes.json, metadata.json (only if missing, or with --metadata) and
perfect.overlay.png. Next to each photo sheetNN/distorted-0K/sheetNN_distortedK.png:
    .txt          copy of perfect.txt
    .boxes.json   the scan's line boxes mapped into the photo
    .align.json   homography scan pixel -> photo pixel, page corners, fit stats
    .overlay.png  photo with the boxes and the scan's ink drawn on (check these before OCR)

Alignment: rectify the photo from its page corners, turn it into a shadow-free ink map, place the scan
on it by FFT cross-correlation over a scale search, then fit a homography to patch matches.

    uv run shadow/make_boxes.py [sheet dirs]
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "blur"))
import make_boxes as mb  # noqa: E402  (shared line finder)


def trim_dots(gray, layout, pad):
    """Shrink each box past dot-sized blobs at either end: a list number's stray period, scanner specks,
    descenders of the line above. A blob goes if it is narrow and much shorter than the line (a tall "I"
    stays) or if its ink only touches the band's top or bottom."""
    ink = gray < 128  # the scans are 1-bit, so a fixed threshold is exact
    m = pad * mb.PAGE_H
    out = []
    for x0, y0, x1, y1 in layout:
        a, b = int(round(y0 + m)), int(round(y1 - m))
        l, r = int(round(x0 + m)), int(round(x1 - m))
        band = ink[a:b, l:r]
        cols = band.any(axis=0)
        blobs = [(c0, c1) for c0, c1 in mb.runs(cols) if c1 - c0 >= 1]

        def is_dot(c0, c1):
            rows = np.flatnonzero(band[:, c0:c1].any(axis=1))
            h = b - a
            small = c1 - c0 < 0.02 * mb.PAGE_W and rows[-1] - rows[0] < 0.3 * h
            intruder = rows[-1] < 0.3 * h or rows[0] > 0.7 * h
            return small or intruder

        while len(blobs) > 1 and is_dot(*blobs[0]):
            blobs.pop(0)
        while len(blobs) > 1 and is_dot(*blobs[-1]):
            blobs.pop()
        out.append([l + blobs[0][0] - m, y0, l + blobs[-1][1] + m, y1])
    return out


def scan_boxes(path, n_lines, keep_numbers, pad):
    img = Image.open(path)
    W, H = img.size
    gray = np.asarray(img.convert("L").resize((mb.PAGE_W, mb.PAGE_H), Image.BILINEAR), dtype=np.float32)
    layout = mb.line_layout(gray, n_lines, keep_numbers, pad)
    if not keep_numbers:
        layout = trim_dots(gray, layout, pad)
    boxes = [[round(max(x0, 0) / mb.PAGE_W, 4), round(max(y0, 0) / mb.PAGE_H, 4),
              round(min(x1, mb.PAGE_W) / mb.PAGE_W, 4), round(min(y1, mb.PAGE_H) / mb.PAGE_H, 4)]
             for x0, y0, x1, y1 in layout]
    return boxes, (W, H)


def metadata(sheet_dir, idx, size, n_lines):
    img = sheet_dir / "perfect.png"
    sid = f"shadow-{idx:03d}"
    return {
        "sheet_id": sid,
        "pairing_key": sid,
        "artifact": "shadow",
        "reference_image": "perfect.png",
        "reference_transcription": "perfect.txt",
        "line_boxes": "perfect.boxes.json",
        "condition": "clean_reference",
        "user_condition_label": "perfect",
        "capture_type": "scan",
        "source_filename": f"scans.pdf (page {idx})",
        "sha256": hashlib.sha256(img.read_bytes()).hexdigest(),
        "width": size[0],
        "height": size[1],
        "line_count": n_lines,
        "paper": "blank paper",
        "transcription_source": "manually transcribed from supplied image",
        "transcription_notes": "List numbers excluded. Original spelling and punctuation transcribed.",
        "image_processing": "1-bit scan extracted losslessly from the PDF (pdfimages) and saved as PNG at 200 dpi.",
        "split": None,
        "distorted_slots": [
            {"directory": f"distorted-0{k}", "status": "pending",
             "reference_image": "../perfect.png", "severity": None}
            for k in (1, 2, 3)
        ],
        "notes": "User-designated clean reference (flatbed scan). Keep all variants of this "
                 "physical sheet in one dataset split.",
    }


ALIGN_DPI = 100                                  # working resolution of the rectified page
PAGE = (round(8.27 * ALIGN_DPI), round(11.69 * ALIGN_DPI))  # A4, only a working frame
SCAN_DPI = 200


def dlt(src, dst):
    """Least-squares homography dst ~ H @ src."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def robust_fit(t, v):
    a, b = np.polyfit(t, v, 1)
    for _ in range(3):
        r = v - (a * t + b)
        mad = np.median(np.abs(r - np.median(r))) + 1e-6
        keep = np.abs(r - np.median(r)) < 3 * 1.4826 * mad
        if keep.sum() < 10:
            break
        a, b = np.polyfit(t[keep], v[keep], 1)
    return a, b


def photo_corners(small, frac=0.12):
    """Page corners (TL, TR, BR, BL) on a dark desk. Unlike blur's page_corners (65 % cut), anything clearly
    brighter than the desk counts, so shadowed paper stays in."""
    lo, hi = np.percentile(small, 2), np.percentile(small, 98)
    m = Image.fromarray(((small > lo + frac * (hi - lo)) * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))   # open
    m = m.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.MinFilter(9))   # close
    mask = np.asarray(m) > 0
    step = 4
    coarse = mb.largest_component(mask[::step, ::step])
    comp = np.kron(coarse, np.ones((step, step), dtype=bool))[: mask.shape[0], : mask.shape[1]] & mask
    if comp.sum() < 0.15 * mask.size:
        raise ValueError("page not found")
    ys, xs = np.nonzero(comp)
    rows = np.arange(int(np.percentile(ys, 10)), int(np.percentile(ys, 90)))
    cols = np.arange(int(np.percentile(xs, 10)), int(np.percentile(xs, 90)))
    aL, bL = robust_fit(rows, np.array([np.argmax(comp[y]) for y in rows], float))
    aR, bR = robust_fit(rows, np.array([comp.shape[1] - 1 - np.argmax(comp[y, ::-1]) for y in rows], float))
    aT, bT = robust_fit(cols, np.array([np.argmax(comp[:, x]) for x in cols], float))
    aB, bB = robust_fit(cols, np.array([comp.shape[0] - 1 - np.argmax(comp[::-1, x]) for x in cols], float))

    def meet(ax, bx, ay, by):
        x = (ax * by + bx) / (1 - ax * ay)
        return [x, ay * x + by]

    return np.array([meet(aL, bL, aT, bT), meet(aR, bR, aT, bT),
                     meet(aR, bR, aB, bB), meet(aL, bL, aB, bB)])


def warp(gray, H_out_to_src, size):
    w, h = size
    ys, xs = np.mgrid[0:h, 0:w]
    src = mb.apply_h(H_out_to_src, np.c_[xs.ravel(), ys.ravel()])
    sx = np.clip(np.rint(src[:, 0]).astype(int), 0, gray.shape[1] - 1)
    sy = np.clip(np.rint(src[:, 1]).astype(int), 0, gray.shape[0] - 1)
    return gray[sy, sx].reshape(h, w)


def ink_map(gray):
    """1 - pixel / local paper level: ink strength that ignores shadows."""
    im = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    bg = im.filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.GaussianBlur(8))
    return np.clip(1 - gray / np.maximum(np.asarray(bg, np.float32), 1), 0, 1)


def xcorr(a, b):
    """Offset (dy, dx) of b inside a with the highest correlation."""
    H, W = a.shape[0] + b.shape[0], a.shape[1] + b.shape[1]
    c = np.fft.irfft2(np.fft.rfft2(a - a.mean(), (H, W)) * np.conj(np.fft.rfft2(b - b.mean(), (H, W))), (H, W))
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    return (dy - H if dy > H // 2 else dy), (dx - W if dx > W // 2 else dx), c.max()


def resize_f(a, size):
    return np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize(size, Image.BILINEAR), np.float32) / 255


def align_photo(photo_path, scan_path):
    """Homography scan pixel -> photo pixel, plus fit statistics."""
    photo = Image.open(photo_path).convert("L")
    W, H = photo.size
    s = 1600 / max(W, H)
    small = np.asarray(photo.resize((round(W * s), round(H * s)), Image.BILINEAR), np.float32)
    corners = photo_corners(small) / s
    rect = np.array([[0, 0], [PAGE[0], 0], [PAGE[0], PAGE[1]], [0, PAGE[1]]], float)
    H_page2photo = mb.homography(rect, corners)
    pink = ink_map(warp(np.asarray(photo, np.float32), H_page2photo, PAGE))

    scan = Image.open(scan_path).convert("L")
    k = ALIGN_DPI / SCAN_DPI
    sink = 1 - np.asarray(scan.resize((round(scan.width * k), round(scan.height * k)), Image.BILINEAR),
                          np.float32) / 255

    best = None                                  # translation over a scale search
    for sc in np.linspace(0.90, 1.20, 31):
        si = resize_f(sink, (round(sink.shape[1] * sc), round(sink.shape[0] * sc)))
        dy, dx, v = xcorr(pink, si)
        if best is None or v > best[3]:
            best = (sc, dy, dx, v)
    sc, dy, dx, _ = best

    P, R = 80, 14                                # then scan patches matched in small windows
    q = int(P * sc)
    src, dst = [], []
    for y in range(P, sink.shape[0] - P, P // 2):
        for x in range(P, sink.shape[1] - P, P // 2):
            patch = sink[y - P // 2: y + P // 2, x - P // 2: x + P // 2]
            if patch.mean() < 0.02:
                continue
            y0, x0 = int(sc * y + dy - q / 2 - R), int(sc * x + dx - q / 2 - R)
            if y0 < 0 or x0 < 0 or y0 + q + 2 * R > PAGE[1] or x0 + q + 2 * R > PAGE[0]:
                continue
            ddy, ddx, _ = xcorr(pink[y0: y0 + q + 2 * R, x0: x0 + q + 2 * R], resize_f(patch, (q, q)))
            if 0 <= ddy <= 2 * R and 0 <= ddx <= 2 * R:
                src.append([x, y])
                dst.append([x0 + ddx + q / 2, y0 + ddy + q / 2])
    if len(src) < 8:
        raise ValueError(f"only {len(src)} patch matches")
    src, dst = np.array(src, float), np.array(dst, float)
    keep = np.ones(len(src), bool)
    for _ in range(5):
        Hs = dlt(src[keep], dst[keep])
        r = np.linalg.norm(mb.apply_h(Hs, src) - dst, axis=1)
        med = np.median(r[keep])
        keep = r < max(1.5, med + 3 * 1.4826 * np.median(np.abs(r[keep] - med)))
    H = H_page2photo @ Hs @ np.diag([k, k, 1.0])
    stats = {
        "patches": int(len(src)),
        "inliers": int(keep.sum()),
        "median_residual_px_at_100dpi": round(float(np.median(r[keep])), 3),
        "scan_scale_on_page": round(float(sc), 3),
        "page_corners_photo_px": np.round(corners, 1).tolist(),
    }
    return H / H[2, 2], stats


def photo_boxes(scan_boxes_frac, scan_size, H, photo_size):
    sw, sh = scan_size
    W, Hh = photo_size
    out = []
    for l, t, r, b in scan_boxes_frac:
        quad = mb.apply_h(H, [[l * sw, t * sh], [r * sw, t * sh], [r * sw, b * sh], [l * sw, b * sh]])
        (x0, y0), (x1, y1) = quad.min(axis=0), quad.max(axis=0)
        out.append([round(max(x0, 0) / W, 4), round(max(y0, 0) / Hh, 4),
                    round(min(x1, W) / W, 4), round(min(y1, Hh) / Hh, 4)])
    return out


def process_photos(sheet, scan_boxes_frac, scan_size):
    scan_path = sheet / "perfect.png"
    scan_ink = np.asarray(Image.open(scan_path).convert("L"))[::2, ::2] < 128
    sy, sx = np.nonzero(scan_ink)
    for photo in sorted(sheet.glob("distorted-*/*.png")):
        if photo.stem.endswith(".overlay"):
            continue
        try:
            H, stats = align_photo(photo, scan_path)
        except ValueError as e:
            print(f"  {photo.name}: SKIPPED ({e})")
            continue
        img = Image.open(photo).convert("RGB")
        W, Hh = img.size
        boxes = photo_boxes(scan_boxes_frac, scan_size, H, (W, Hh))
        photo.with_suffix(".boxes.json").write_text(json.dumps(boxes, indent=2) + "\n", encoding="utf-8")
        shutil.copyfile(sheet / "perfect.txt", photo.with_suffix(".txt"))
        photo.with_suffix(".align.json").write_text(json.dumps(
            {"scan": "../perfect.png", "H_scan_px_to_photo_px": np.round(H, 8).tolist(), **stats},
            indent=2) + "\n", encoding="utf-8")

        a = np.asarray(img).copy()
        pts = np.rint(mb.apply_h(H, np.c_[sx * 2, sy * 2])).astype(int)
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < Hh)
        a[pts[ok, 1], pts[ok, 0]] = (255, 0, 0)
        ov = Image.fromarray(a)
        d = ImageDraw.Draw(ov)
        lw = max(3, W // 600)
        for i, (l, t, r, b) in enumerate(boxes, 1):
            d.rectangle([l * W, t * Hh, r * W, b * Hh], outline=(255, 0, 0), width=lw)
            d.text((l * W + 4, t * Hh + 2), str(i), fill=(255, 0, 0))
        ov.save(photo.with_name(photo.stem + ".overlay.png"), optimize=True)
        print(f"  {photo.name}: {stats['inliers']}/{stats['patches']} patches, "
              f"median residual {stats['median_residual_px_at_100dpi']} px @100dpi")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheets", nargs="*", type=Path, help="sheet directories (default: shadow/inputs/sheet*)")
    ap.add_argument("--lines", type=int, default=10)
    ap.add_argument("--keep-numbers", action="store_true")
    ap.add_argument("--pad", type=float, default=0.008, help="margin around each line, fraction of page height")
    ap.add_argument("--metadata", action="store_true", help="overwrite existing metadata.json")
    ap.add_argument("--scans-only", action="store_true", help="skip aligning the distorted photos")
    args = ap.parse_args()

    sheets = args.sheets or sorted((ROOT / "inputs").glob("sheet*"))

    for sheet in sheets:
        img_path = sheet / "perfect.png"
        try:
            boxes, size = scan_boxes(img_path, args.lines, args.keep_numbers, args.pad)
        except ValueError as e:
            print(f"{sheet.name}: SKIPPED ({e})")
            continue
        (sheet / "perfect.boxes.json").write_text(json.dumps(boxes, indent=2) + "\n", encoding="utf-8")

        meta_path = sheet / "metadata.json"
        if args.metadata or not meta_path.exists():
            idx = int(sheet.name.removeprefix("sheet"))
            meta_path.write_text(json.dumps(metadata(sheet, idx, size, len(boxes)), indent=2) + "\n",
                                 encoding="utf-8")

        W, H = size
        img = Image.open(img_path).convert("RGB")
        d = ImageDraw.Draw(img)
        for i, (l, t, r, b) in enumerate(boxes, 1):
            d.rectangle([l * W, t * H, r * W, b * H], outline=(255, 0, 0), width=3)
            d.text((l * W + 4, t * H + 2), str(i), fill=(255, 0, 0))
        overlay = sheet / "perfect.overlay.png"  # main.py skips *.overlay.* images
        img.save(overlay, optimize=True)
        print(f"{sheet.name}: {len(boxes)} boxes, overlay {overlay}")
        if not args.scans_only:
            process_photos(sheet, boxes, size)


if __name__ == "__main__":
    main()
