# Bleed: classical branch (front + back photos)

Rowley-Brooke et al., CVPR 2013 ([paper](https://www.cv-foundation.org/openaccess/content_cvpr_2013/papers/Rowley-Brooke_A_Non-parametric_Framework_2013_CVPR_paper.pdf), proposal ref. [13]) plus one added step: **foreground protection**.

![Pipeline: paper vs ours](../results/classic/pipeline.png)

## How it works

1. **Align** the back photo to the front (mirror, SIFT + RANSAC homography, then a dense local refinement).
2. **Find the bleed.** Label each pixel as paper, front ink, bleed, or both, from the joint front/back intensities, as in the paper.
3. **Protect front strokes** (our addition). The paper erases front ink that is fainter than the bleed, so pencil under Sharpie disappears. We detect those strokes and keep them, removing only the bleed's darkening.
4. **Fill in** the remaining bleed with paper texture.

Pixels with no bleed are left exactly as photographed.

## Files

| File | Role |
| --- | --- |
| `remove_bleed.py` | The paper's stages: registration, labelling, component refinement, background fill |
| `recover_overlap.py` | Our method: dense registration, bleed/pencil decomposition, foreground protection |
| `run_dataset.py` | Run every front/back pair and score with the shared TrOCR |
| `test_*.py` | Unit tests |

## Run

From the repo root:

```sh
uv run bleed/classic/recover_overlap.py bleed/inputs/sheet08/front-01.jpg bleed/inputs/sheet08/back.jpg
uv run bleed/classic/run_dataset.py --ocr --workers 3      # all 31 fronts
uv run python -m unittest discover -s bleed/classic -p 'test_*.py'
```

`recover_overlap.py` writes `minimal.png` (our result), `rowley_brooke.png` (the paper's restoration on the same alignment and labels) and `minimal_protection_off.png` (ours without protection). `run_dataset.py` writes to `bleed/outputs/improved/` and lists registration failures instead of forcing them through.

## Differences from the paper

This is a modified implementation, not an exact reproduction.

- Registration is added; the paper assumes registered inputs.
- Graph-cut alpha-expansion replaces QPBO for the labelling.
- Criminisi exemplar inpainting fills the background; grid lines are continued under the bleed.
- Seed selection and covariance regularisation fill in details the paper leaves open.
- Settings were tuned on sheet08, so results that include sheet08 are development results.

## Limits

- Needs a back photo that registers to the front. Sheet05 (scribbled reverse) fails registration.
- Bleed texture inside solid Sharpie cannot be predicted from the back photo; this causes most remaining errors.
- Restoration never uses the transcription or line boxes.
