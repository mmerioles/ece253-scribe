# Bleed: learned branch (DE-GAN, front photo only)

DE-GAN (Souibgui & Kessentini, TPAMI 2022, proposal ref. [14]) turns the **front photo alone** into a black-on-white text image. It never reads `back.jpg`.

Results: [../results/README.md](../results/README.md) and [../results/learned/](../results/learned/README.md).

## How it works

1. **Network.** `degan.py` is a layer-for-layer PyTorch port of the authors' Keras U-Net generator (31 M parameters) and patch discriminator. With the authors' weights it reproduces their published sample output on 99.94 % of pixels.
2. **Training pictures.** Our bleed sheets have no clean version, so `synth.py` makes pairs: thin handwriting (kept) under a mirrored, blotchy marker layer (removed) on grid paper, with camera blur, noise and JPEG.
3. **Fine-tune.** `train.py` continues from the authors' weights with their loss.
4. **Apply.** The photo is resized to a 3000 px long side, cut into overlapping 256 px tiles, and thresholded.

## Files

| File | Role |
| --- | --- |
| `degan.py` | Networks, weight loading, tiled inference |
| `synth.py` | Training-pair generator |
| `train.py` | Fine-tuning |
| `run_learned.py` | Run every variant on our fronts and score with TrOCR |
| `eval_rowley_brooke.py` | F-measure on the Rowley-Brooke database |
| `get_data.py`, `prepare_iam.py`, `convert_weights.py` | One-off data and weight preparation |
| `test_degan.py` | Unit tests |

## Run

From the repo root (Apple-silicon GPU, CUDA or CPU):

```sh
uv run bleed/learned/get_data.py                                  # public datasets, about 500 MB
uv run --with pyarrow bleed/learned/prepare_iam.py                # IAM lines -> stroke masks
# download the authors' weights (link in github.com/dali92002/DE-GAN), unzip, then:
uv run --with h5py bleed/learned/convert_weights.py weights/binarization_generator_weights.h5
uv run bleed/learned/train.py --steps 9000 --name degan_bleed     # retrain (see "Retraining"); overwrites weights/degan_bleed.pt
uv run bleed/learned/run_learned.py --ocr                         # all 31 fronts, CER
uv run bleed/learned/eval_rowley_brooke.py                        # 50 manuscript images, F-measure
uv run python -m unittest discover -s bleed/learned -p 'test_*.py'
```

`data/` and `weights/` are gitignored. The trained weights (`weights/degan_bleed.pt`, 124 MB) are not in git: get the file from a teammate or retrain.

## Data

| Dataset | Use |
| --- | --- |
| Synthetic bleed photos (`synth.py`) | Fine-tuning, 70 % of each batch |
| IAM training lines (Teklia/IAM-line), 2500 lines | Handwriting shapes for the synthetic photos |
| Clean marker pages from the blur module (5 pages) | More handwriting shapes, other writer and paper |
| DIBCO 2009, 2010, 2016, 2017, 2019-A (60 images) | Fine-tuning, 30 % of each batch, half with mirrored show-through added |
| H-DIBCO 2018 (10 images) | Validation only |
| Rowley-Brooke bleed-through database (50 images, proposal ref. [17]) | Evaluation only |
| Our 31 bleed fronts | Evaluation only |

**No pixel of any bleed sheet is used for training.** One model is scored on all ten sheets.

Note that the fixed TrOCR recognizer was itself fine-tuned on IAM, so handwriting shaped like IAM is easy for it to read; we use IAM only for stroke shapes.

## Training history

Sheets 4 and 8 were the development sheets: their outputs were inspected and their CER decided each step. Raw photos of sheets 5 and 9 were also looked at while designing the generator. All other sheets were only scored.

| Pass | Change | CER on sheets 4 + 8 |
| --- | --- | ---: |
| 1 | First generator, 3000 steps from the authors' weights | 79.6 % |
| 2 | Bleed made as dark as the pencil, crisper edges; 3000 steps | 57.7 % |
| 3 | 3000 more steps | 54.8 % |
| 4 | IAM handwriting and page-like line layout; 4000 steps | 49.8 % |
| 5 | Pooled dark ink spots in the bleed; 3000 steps | 51.1 % (not kept) |
| 6 | Strokes at 1-2x size, extra loss weight inside bleed, averaged weights, learning-rate decay; 5000 steps from pass 4; **run at 3000 px** | **26.6 %** |
| 7 | 5000 more steps | 28.6 % (not kept) |
| 8 | Strokes kept visible inside bleed; 5000 steps from pass 6 | 28.3 % (27.3 % at threshold 0.5; not kept) |

The biggest single gain was resolution: at a 2000 px long side faint pencil vanishes into the bleed; at 3000 px it stays visible. The same pass-6 model scores 54 % at 2000 px.

## Retraining

The shipped `weights/degan_bleed.pt` is pass 6. It was reached through passes 1-4 while the generator was still changing, so it cannot be reproduced step for step. The closest single run with the final generator is the command above (about an hour on an Apple M6 GPU); **we have not run that single run ourselves**, so expect a similar but not identical score.

`train.py` stores the threshold (0.35) and inference long side (3000 px) inside the weights file, and both `LearnedBleedRemover` and `run_learned.py` read them from there. A weights file without a long side is run at 2000 px, which is much worse.

## Differences from the paper and the authors' code

- PyTorch instead of TensorFlow 1.13; float16 autocast on GPU.
- The authors publish no discriminator weights; ours starts from scratch each pass.
- The discriminator wins within a few hundred steps (its loss is about 0.000 and the generator's adversarial loss about 0.98), so **the adversarial term is effectively inactive and training is driven by the BCE term**.
- BCE is weighted more inside synthetic bleed (x5 on front ink, x3 on paper).
- The saved generator is an exponential moving average; the learning rate decays by cosine.
- Batch 8 random patches (authors: batch 1 on a fixed stride).
- DIBCO 2011-2014 were not found at the organisers' URLs we tried and are not used.
- Inference blends tiles with a 32 px overlap (authors: disjoint tiles).
- Threshold 0.35 and the 3000 px long side were chosen on the development sheets (authors: 0.95).
- The threshold controls and the authors' weights were run at 2000 px only.

## Limits

- Faint pencil under dark bleed is still partly lost (sheets 2 and 8).
- Bold front writing is partly erased (sheet 5): raw photos read better there.
- The fine-tuned model is worse than the authors' weights on manuscripts.
- The blur-module stroke pages carry the same ten sentences as bleed sheet 1 (different writer, pen and photos).
- Training batches come from background threads on a GPU, so a rerun gives close but not identical weights.
