# Bleed-through removal

**Problem:** Sharpie written on the back of a page shows through on the front and wrecks handwriting recognition of the front-side pencil/pen notes.

Two removers, both behind the shared [`ArtifactRemover`](../artifact_remover.py) interface in [`removers.py`](removers.py):

| Remover | Needs | Method | Details |
| --- | --- | --- | --- |
| `ClassicBleedRemover` | front + back photo | Rowley-Brooke et al. (CVPR 2013) + our foreground protection | [classic/](classic/README.md) |
| `LearnedBleedRemover` | front photo only | DE-GAN (TPAMI 2022) fine-tuned on synthetic bleed | [learned/](learned/README.md) |

```python
from bleed.removers import ClassicBleedRemover, LearnedBleedRemover

clean = ClassicBleedRemover().filter(front, back)   # uint8 RGB arrays, shape (4000, 3000, 3)
clean = LearnedBleedRemover().filter(front)
```

Results are in [results/](results/README.md).

## Layout

| Path | What it is |
| --- | --- |
| `removers.py` | The two removers; start here |
| `classic/` | Classical method: code, tests, notes |
| `learned/` | DE-GAN: model, training data generator, training, evaluation |
| `inputs/` | The dataset (below) |
| `results/` | Saved scores and example images |
| `outputs/` | Generated files (gitignored) |

## Data

`inputs/sheet01/` to `sheet10/`, one folder per physical sheet:

- `front-01.jpg`, `front-02.jpg`, ...: the front with bleed, photographed several times (31 fronts in total).
- `back.jpg`: the Sharpie side. It is noise, not ground truth.
- `truth.txt`: the ten front-side sentences, shared by all captures of the sheet.
- `front-NN.boxes.json`: ten line boxes per capture, as fractions of the EXIF-oriented image.
- `metadata.json`: original filenames and hashes.

There is no clean front-only photo or pixel mask, so scoring is by OCR: the fixed TrOCR model in the root `main.py` reads each line box and we report character error rate (CER). Labels are provisional where bleed hides letters; captures of one sheet are not independent samples.

## Run

From the repo root:

```sh
uv run main.py bleed                          # OCR on the raw fronts
uv run bleed/classic/run_dataset.py --ocr     # classical method on every front/back pair
uv run bleed/learned/run_learned.py --ocr     # DE-GAN and threshold controls on every front
uv run pipeline.py                            # both removers chained through the shared interface
```

The learned remover needs trained weights in `bleed/learned/weights/` (gitignored); see [learned/README.md](learned/README.md).
