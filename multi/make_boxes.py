"""Line boxes, reference text and back photo for multi-artifact photos of the bleed sheets.

    uv run multi/make_boxes.py multi/inputs/bleed-shadow

The photos show the same ten sheets as bleed/inputs/sheet01..10. Each photo is matched
to a sheet by aligning it (SIFT + RANSAC) with that sheet's existing front photos, whose
line boxes are then mapped across. A photo taken sideways is turned upright first.
Writes <photo>.boxes.json, <photo>.txt, <photo>-back.jpg and a preview in
multi/outputs/boxes/. Photos that cannot be aligned are listed and left without boxes.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SHEETS = sorted((ROOT / 'bleed/inputs').glob('sheet*'))
SIDE = 1600        # long side used for matching
MIN_INLIERS = 60
MAX_TILT = 30     # degrees; a larger angle means a wrong match or a turned photo


def features(image: np.ndarray):
    """SIFT features of a contrast-equalised grey copy, and the scale back to full size."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    scale = SIDE / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(3.0, (8, 8)).apply(gray)
    points, descriptors = cv2.SIFT_create(6000).detectAndCompute(gray, None)
    return np.float32([p.pt for p in points]) / scale, descriptors


def align(reference, photo):
    """Homography from a reference photo to the new photo, and its inlier count."""
    (p_ref, d_ref), (p_new, d_new) = reference, photo
    pairs = cv2.BFMatcher().knnMatch(d_ref, d_new, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len(good) < MIN_INLIERS:
        return None, 0
    H, mask = cv2.findHomography(p_ref[[m.queryIdx for m in good]], p_new[[m.trainIdx for m in good]], cv2.RANSAC, 8.0)
    if H is None or abs(np.degrees(np.arctan2(H[1, 0], H[0, 0]))) > MAX_TILT:
        return None, 0  # no match, or the photo is not upright in this orientation
    return H, int(mask.sum())


def load(path: Path) -> np.ndarray:
    return np.array(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))


def main() -> None:
    folder = Path(sys.argv[1])
    preview = ROOT / 'multi/outputs/boxes' / folder.name
    preview.mkdir(parents=True, exist_ok=True)
    references = {}  # (sheet, capture) -> features, computed when first needed
    photos = [p for p in sorted(folder.glob('*.jpg')) if not p.stem.endswith('-back')]
    for index, path in enumerate(photos):
        image = load(path)
        # Try the photo as it is and upside down; a landscape photo is turned both ways.
        turns = [0, 2] if image.shape[0] > image.shape[1] else [1, 3]
        best = (0, None)
        expected = SHEETS[index % len(SHEETS)]
        for sheet in [expected] + [s for s in SHEETS if s != expected]:
            for turn in turns:
                candidate = features(np.rot90(image, turn))
                for capture in sorted(sheet.glob('front-*.jpg')):
                    key = (sheet.name, capture.stem)
                    if key not in references:
                        references[key] = features(load(capture))
                    H, inliers = align(references[key], candidate)
                    if inliers > best[0]:
                        best = (inliers, (sheet, capture, turn, H))
            if best[0] >= MIN_INLIERS:
                break  # the expected sheet matched; no need to try the others
        if best[0] < MIN_INLIERS:
            print(f'{path.stem}: NOT ALIGNED (best {best[0]} matches); assumed {expected.name}, not scored')
            path.with_suffix('.boxes.json').unlink(missing_ok=True)
            path.with_suffix('.txt').unlink(missing_ok=True)
            shutil.copy(expected / 'back.jpg', path.with_name(path.stem + '-back.jpg'))
            continue
        sheet, capture, turn, H = best[1]
        if turn:
            image = np.ascontiguousarray(np.rot90(image, turn))
            Image.fromarray(image).save(path, quality=95)  # store it upright
        angle = np.degrees(np.arctan2(H[1, 0], H[0, 0]))
        h, w = image.shape[:2]
        ref_w, ref_h = ImageOps.exif_transpose(Image.open(capture)).size
        boxes = []
        for l, t, r, b in json.loads(capture.with_suffix('.boxes.json').read_text()):
            corners = np.float32([[[l * ref_w, t * ref_h], [r * ref_w, t * ref_h], [r * ref_w, b * ref_h], [l * ref_w, b * ref_h]]])
            q = cv2.perspectiveTransform(corners, H)[0]
            boxes.append([round(float(np.clip(q[:, 0].min() / w, 0, 1)), 4), round(float(np.clip(q[:, 1].min() / h, 0, 1)), 4),
                          round(float(np.clip(q[:, 0].max() / w, 0, 1)), 4), round(float(np.clip(q[:, 1].max() / h, 0, 1)), 4)])
        path.with_suffix('.boxes.json').write_text(json.dumps(boxes, indent=2) + '\n')
        shutil.copy(sheet / 'truth.txt', path.with_suffix('.txt'))
        shutil.copy(sheet / 'back.jpg', path.with_name(path.stem + '-back.jpg'))
        picture = Image.fromarray(image)
        draw = ImageDraw.Draw(picture)
        for l, t, r, b in boxes:
            draw.rectangle([l * w, t * h, r * w, b * h], outline=(255, 0, 0), width=6)
        picture.resize((600, 800)).save(preview / f'{path.stem}.jpg', quality=80)
        note = '' if sheet == expected else '  (NOT the expected sheet)'
        print(f'{path.stem}: {sheet.name} via {capture.stem}, {best[0]} matches, turned {90 * turn} deg, tilt {angle:+.1f} deg{note}')


if __name__ == '__main__':
    main()
