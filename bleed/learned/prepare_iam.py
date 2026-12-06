"""Turn IAM training lines into stroke masks for synth.py (one-off; needs pyarrow).

    uv run --with pyarrow bleed/learned/prepare_iam.py

Reads data/raw/iam/train.parquet (Teklia/IAM-line on Hugging Face, the official IAM
training split; get_data.py downloads it) and writes data/iam_lines.npz: Otsu ink
masks of a fixed random subset of lines, bit-packed, 128 px high.
"""
import argparse
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parent / 'data'


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--lines', type=int, default=2500)
    args = parser.parse_args()
    rows = pq.read_table(DATA / 'raw/iam/train.parquet', columns=['image']).column('image').to_pylist()
    order = np.random.default_rng(0).permutation(len(rows))
    packed, shapes = [], []
    for index in order:
        gray = np.asarray(Image.open(io.BytesIO(rows[index]['bytes'])).convert('L'))
        if gray.shape[0] != 128 or gray.shape[1] < 400:
            continue
        ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1] > 0
        if not 0.02 < ink.mean() < 0.25:
            continue
        packed.append(np.packbits(ink))
        shapes.append(ink.shape)
        if len(packed) == args.lines:
            break
    offsets = np.cumsum([0] + [len(p) for p in packed])
    np.savez_compressed(DATA / 'iam_lines.npz', bits=np.concatenate(packed), offsets=offsets, shapes=np.array(shapes))
    print(f'Wrote {len(packed)} line masks to {DATA / "iam_lines.npz"}')


if __name__ == '__main__':
    main()
