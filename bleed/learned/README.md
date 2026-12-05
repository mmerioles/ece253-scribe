# Bleed: learned branch (DE-GAN, front image only)

The proposal's learned comparison for bleed-through: DE-GAN binarization
(Souibgui & Kessentini, TPAMI 2022, proposal ref. [14]) turns the **front photo
alone** into a black-on-white text image. It never reads `back.jpg`. The paired
classical method is in `../recover_overlap.py`.

Results: [../results/2026-12-04-learned/](../results/2026-12-04-learned/README.md).

## Run

From the repo root (Apple-silicon GPU, CUDA or CPU):

```sh
uv run bleed/learned/get_data.py                 # DIBCO + Rowley-Brooke database, ~330 MB
# download the authors' weights (link in github.com/dali92002/DE-GAN), unzip, then:
uv run --with h5py bleed/learned/convert_weights.py weights/binarization_generator_weights.h5
uv run bleed/learned/train.py --name degan_bleed_pass2                      # 3000 steps, ~20-40 min on an M-series GPU
uv run bleed/learned/train.py --seed 1 --init bleed/learned/weights/degan_bleed_pass2.pt   # 3000 more -> degan_bleed.pt
uv run bleed/learned/run_learned.py --ocr        # all 31 fronts, 5 variants, CER/WER
uv run bleed/learned/eval_rowley_brooke.py       # foreground F-measure, 50 manuscript images
uv run python -m unittest discover -s bleed -p 'test_degan.py'
```

`data/` and `weights/` are gitignored. Outputs go to `bleed/outputs/learned/`.

| File | Role |
| --- | --- |
| `degan.py` | Generator, discriminator, Keras-weight loader, tiled inference |
| `convert_weights.py` | Authors' `.h5` to PyTorch |
| `synth.py` | Training pairs: synthetic bleed photos + DIBCO patches |
| `train.py` | Conditional-GAN fine-tune |
| `run_learned.py` | Apply every variant to our fronts and score with `main.py`'s TrOCR |
| `eval_rowley_brooke.py` | F-measure on the Rowley-Brooke database |

## Model

`degan.py` is a layer-for-layer PyTorch port of the authors' Keras code: a U-Net
generator (31.0 M parameters, 256x256 grayscale patches) and a patch
discriminator on (image, input) pairs. Loaded with the authors' binarization
weights and their tiling, it matches their published sample output
(`images/2cleaned.bmp`) on 99.94 % of pixels at a 0.5 threshold.

Two variants are scored:

- **`degan_official`**: the authors' weights and their 0.95 threshold, unchanged.
- **`degan_bleed`**: the same generator fine-tuned with the authors' objective
  (MSE adversarial + 100 x BCE, Adam 1e-4) on the data below.

## Data

| Dataset | Use |
| --- | --- |
| DIBCO 2009, H-DIBCO 2010, 2016, DIBCO 2017, 2019-A (60 images) | Fine-tuning, 30 % of each batch; half of those patches get mirrored ink from another page as show-through |
| H-DIBCO 2018 (10 images) | Validation only |
| Rowley-Brooke bleed-through database (50 images, proposal ref. [17]) | Evaluation only: foreground F-measure |
| Synthetic bleed photos (`synth.py`) | Fine-tuning, 70 % of each batch |
| Our 31 bleed fronts | Evaluation only |

Our bleed sheets have no clean foreground image or mask (the archived
`perfect.jpg` files show the marker side), so the adaptation data is synthetic:

- **Strokes** come from the blur module's five clean marker pages (another
  writer, other paper). Skeletonised and re-thickened to 2-5.5 px they are the
  front writing; mirrored at full width they are the bleed.
- **Paper, grid, bleed texture, blur, noise and JPEG** are procedural.
- The image is `paper x (1 - bleed) x (1 - front ink)`; the target is the front ink only.

**No pixel of any bleed sheet is used for training**, so one model is evaluated on
all ten sheets without folds.

## Deviations from the paper and the authors' code

- PyTorch instead of TensorFlow 1.13. Training uses float16 autocast on GPU.
- The authors publish no discriminator weights; ours starts from scratch.
- Within about 400 steps the discriminator loss is ~0.000 and the generator's
  adversarial loss sits at ~0.98, so **the adversarial term is effectively
  inactive and the fine-tune is driven by the BCE term**.
- Batch 8 random patches (authors: batch 1, patches cut on a 192 px stride).
- DIBCO 2011-2014 were not found at the organisers' URLs we tried and are not used.
- Inference blends 256 px tiles with a 32 px overlap (authors: disjoint tiles).
- Photos are resized to a 2000 px long side before binarization.
- `degan_bleed` uses the threshold with the best F-measure on held-out
  synthetic patches (0.6), not 0.95.

## How the final model was chosen

Sheets 04 and 08 were the development sheets: their outputs were inspected and
their CER used to pick between passes. Raw photos of sheets 05 and 09 were also
looked at while designing the generator (hence its bold-writing and scribble
modes); no output or score of theirs was used. All other sheets were only scored.

| Pass | Change | CER on sheets 04 + 08 |
| --- | --- | ---: |
| 1 | First synthetic generator, 3000 steps | 79.6 % |
| 2 | Bleed made as dark as, or darker than, the pencil, with crisper edges; 3000 steps | 57.7 % |
| 3 | 3000 more steps from the pass-2 generator, new discriminator and optimizer (**selected**) | 54.8 % |

## Limits

- Front-only: faint pencil under dark bleed is erased with the bleed (sheet08).
- Bold front writing crossed by scribbled bleed loses strokes (sheet05); pass 3 is
  worse there than pass 2 (29.3 % vs 9.6 % CER) although better on the development sheets.
- The adapted model deletes thick strokes, so it is poor on manuscripts.
- The stroke source pages carry the same ten sentences as bleed sheet01 (different
  writer, pen and photos). Sheet01 scores (34 %) are in line with sheets 03 (35 %) and 04 (31 %).
- Labels are still the provisional `truth.txt`; captures of a sheet are correlated.
- Training batches come from background threads on a GPU, so a rerun gives close
  but not identical weights and scores.
- `get_data.py` was written after the data had been fetched by hand; its download
  and unpack path was checked on one archive per host, not as a full fresh run.
