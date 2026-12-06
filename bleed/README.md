# Bleed-through removal

## The problem

Sharpie written on the back of a page shows through on the front. The mirrored marker sits right on top of the pencil and pen notes, so a handwriting recognizer reads almost nothing correctly.

We built two ways to remove it and compared them.

## The two methods

### Classical: uses a photo of both sides

Based on Rowley-Brooke et al. (CVPR 2013), with one step added by us.

1. Flip the back photo and line it up with the front.
2. Use the two photos together to mark every pixel as paper, front writing, bleed, or both.
3. **Our addition: protect the front writing.** The original method erases any front stroke that is fainter than the bleed, so pencil under Sharpie disappears. We find those strokes and keep them.
4. Fill the erased bleed with paper texture.

The result still looks like a photo. More in [classic/](classic/README.md).

### Learned: uses the front photo only

A DE-GAN network (Souibgui & Kessentini, 2022) that turns the photo into clean black-on-white text.

1. Start from the authors' network, trained on old scanned manuscripts. On our photos it fails: it keeps the bleed.
2. **Our addition: retrain it on fake bleed.** We have no clean versions of our pages, so we generate training pictures: thin handwriting, a mirrored thick marker layer on top, grid paper, camera blur and noise. The network learns to keep the thin writing and drop the rest.
3. Run it on the photo at high resolution, where faint pencil is still visible inside the bleed.

It never sees the back of the page or any of our test sheets during training. More in [learned/](learned/README.md).

## Before and after

"Error" is the character error rate of the handwriting recognizer on that photo. Lower is better; it can pass 100 % when the recognizer invents extra text.

**Sheet 4: pen under bleed (an easy case)**

![Sheet 4 before and after](results/example-sheet04.jpg)

**Sheet 8: faint pencil under bleed (a hard case)**

![Sheet 8 before and after](results/example-sheet08.jpg)

## Results

Character error rate over the 28 photos (280 lines of text) that both methods can process.

| Method | Photos it needs | Error |
| --- | --- | ---: |
| Nothing (raw photo) | front | 98.7 % |
| DE-GAN as published (authors' weights) | front | 91.9 % |
| Rowley-Brooke as published (our implementation) | front + back | 53.6 % |
| **Learned: our retrained DE-GAN** | front | **28.3 %** |
| **Classical: Rowley-Brooke + our protection** | front + back | **26.8 %** |

- **Both of our methods cut the error by about 70 %.**
- **Our additions are what make them work.** The published versions of both methods do far worse on these photos.
- **The two end up nearly tied**, even though the learned one never sees the back of the page.
- **They fail on different sheets.** The learned method is best on dark pen (sheet 4: 6 %) and worst on faint pencil (sheet 2: 75 %, sheet 8: 47 %). The classical method is steadier across sheets.
- **Sheet 5 is the exception for both.** Its front is written in bold marker and is already readable (7.7 % raw). The classical method cannot line up its scribbled back, and the learned method erases parts of the bold writing (45.7 %). For this sheet, leave the photo alone.

Full tables and details: [results/](results/README.md).

## Using the removers

Both follow the shared [`ArtifactRemover`](../artifact_remover.py) interface.

```python
from bleed.removers import ClassicBleedRemover, LearnedBleedRemover

clean = ClassicBleedRemover().filter(front, back)   # uint8 RGB arrays, shape (4000, 3000, 3)
clean = LearnedBleedRemover().filter(front)
```

From the repo root:

```sh
uv run main.py bleed             # score the raw photos
uv run main.py bleed --classic   # remove bleed with the classical method, then score
uv run main.py bleed --learned   # remove bleed with the learned method, then score
```

`main.py` scores all 31 photos, sheet 5 included, so its totals differ a little from the 28-photo table above (the learned method prints 28.9 %).

The learned remover needs trained weights in `bleed/learned/weights/`, which are too large for git; see [learned/README.md](learned/README.md).

## What is in this folder

| Path | What it is |
| --- | --- |
| `removers.py` | The two removers. Start here. |
| `classic/` | Classical method: code, tests, notes |
| `learned/` | Learned method: network, training-picture generator, training, evaluation |
| `inputs/` | The photos: `sheet01` to `sheet10`, each with several `front-NN.jpg`, one `back.jpg`, the true text in `truth.txt`, and line boxes |
| `results/` | Saved scores and example pictures |
| `outputs/` | Generated files (not in git) |

## Caveats

- There are no clean versions of these pages, so everything is scored through the recognizer, not pixel by pixel.
- The true text is our best reading where bleed hides letters.
- Each sheet was photographed three or four times; those photos are not independent samples.
- Settings for the classical method were tuned on sheet 8, and the learned model was chosen using sheets 4 and 8. Without those two sheets the learned method scores 28.8 % and the classical method 27.1 %.
