# Blur module — learned branch (NAFNet fine-tuned on synthetic handwriting blur)

The classical branch (`blur/restore_blur_photos.py`, L0 blind deblurring, `__l0` / `__l0v2`)
is the primary method. This folder makes the **learning-based comparison** from the
proposal runnable: NAFNet (Chen et al., ECCV 2022) initialised from the official GoPro
weights and fine-tuned on synthetically blurred handwriting lines, then applied to our
20 real blurred photos and scored with the same fixed TrOCR + `main.py blur` pipeline.

## What is here

| file | role | tested? |
|---|---|---|
| `colab_nafnet.ipynb` | one-click end-to-end run on a free Colab T4 (clone → weights → data → fine-tune → restore → zip) | **run Dec 3–6 on a T4** (see below) |
| `build_synthetic_blur_dataset.py` | sharp lines → (blur, sharp) pairs: random linear motion kernels (length 4–30 px, any angle), defocus discs (r 1–5 px), Gaussian noise, JPEG; writes `manifest.csv` with a train/val split | yes (`--selftest`, CPU) |
| `export_lines_from_photos.py` | cuts 96-px-high line crops out of **our clean photos** (contrast-normalised like the restoration input) so the training set contains our paper/pen/pencil statistics; `--holdout` keeps evaluation pages out | yes (CPU, 40 lines from p06–p10) |
| `finetune_nafnet.py` | NAFNet-width32/64 fine-tune: paired random crops, flips/rot90, NAFNet's PSNR loss, AdamW(0.9, 0.9), cosine LR, `best.pth` on val PSNR; `--dry_run` builds the model and runs one step | yes (T4, 12 epochs); use fp32, not `--amp` |
| `restore_with_nafnet.py` | tiled inference (1400-px working size, per-page contrast normalisation, 512-px tiles / 64-px blend, padded to ×32), writes `<stem>__nafnet.jpg` + copies of `.txt` / `.boxes.json`; `restore_gray()` is the in-memory entry used by `blur/removers.py` | yes (T4, 20 photos, 1.5 s each) |

## Run of Dec 3–6 (Colab T4)

* Data: 4 000 IAM lines (HF `Teklia/IAM-line`, resized to 96 px) → 8 000 synthetic pairs
  (`--kernel mixed --per_image 2 --motion_min 4 --motion_max 30 --defocus_min 1 --defocus_max 5
  --noise_min 0 --noise_max 0.03 --jpeg_prob 0.7`, 10 % validation). **No line from our own photos**
  (all evaluation pages held out).
* Training: NAFNet-width32 from the GoPro checkpoint, 12 epochs, AdamW lr 1e-4 cosine, patch 96,
  batch 16, **fp32** (`--amp` fp16 overflows in NAFNet → `loss nan`, steps skipped). ~165 s/epoch on a
  T4; val PSNR 31.5 → **32.39 dB** (`train_log.csv`).
* Inference: `restore_with_nafnet.py`, 1400-px working size, 512-px tiles, ~1.5 s/photo. Outputs
  `__nafnet` (fine-tuned) and `__nafnet0` (GoPro zero-shot) for the 20 blurred photos.
* OCR result (see `blur/README.md` for the full table): heavy pen 61.2 → **28.8 %** CER
  (classical v2: 47.1), moderate pen 23.3 → 13.0, light pen 8.9 → 5.7; light pencil 19.2 → 16.5 where
  the zero-shot weights give 105 %. Pencil heavy/double-image: not better than the classical fallback.
* Weights: `nafnet_hw_best.pth` (206 MB, sha256 `7e65caca…7ad0a4`) is **not in git**; it is published as the
  GitHub release asset `nafnet-weights-v1`. `LearnedBlurRemover()` / `BlurRemover()` download it into
  `blur/learned/weights/` and clone NAFNet into `blur/learned/NAFNet/` automatically on first use (both
  git-ignored); offline, put the file there by hand. The shipped weights are from the second Colab run of
  the same recipe (Dec 6); the OCR numbers in `blur/README.md` were measured with the first run's weights,
  which were lost when that runtime expired — same data, epochs and seed-free recipe, so expect ±1–2 pt.
* Caveat: the NAFNet input normalisation uses whole-frame percentiles (`normalise()` in
  `restore_with_nafnet.py`), without the page mask the classical v2 uses, so dark desk pixels make
  the stretch slightly weaker on some pen photos (logged `contrast` up to 0.85 vs 0.58). The OCR crops
  only the line boxes, so this does not affect the comparison much, but the two branches are not
  byte-identical in pre-processing.

## Design choices (why it is set up this way)

* **Lines, not pages.** Our OCR is per line and TrOCR sees one line box at a time; a
  line-level dataset of ~4 000 IAM lines + our own crops gives ~8 000 pairs in minutes.
* **Scale matching.** Everything is resized so a text line is ~96 px high, the height of our
  line boxes at the 1400-px working resolution (55–110 px). Kernel lengths 4–30 px then cover
  the measured kernel radii of our captures (2–15 px RMS in the 850-px page frame ≈ 3–25 px here).
* **Same pre-processing as the classical branch.** Both branches see the contrast-normalised
  grayscale page (paper → 1, ink → 0), so the OCR comparison isolates the deblurring step.
* **Zero-shot control.** The notebook also writes `__nafnet0` (GoPro weights, no fine-tune)
  so the table can show what the handwriting fine-tune contributes.
* **No leakage.** `export_lines_from_photos.py --holdout` must list every page that
  `main.py blur` reports on. Currently every page with blurred captures is an evaluation
  page, so only pages without blur captures (if any) contribute lines; the IAM lines carry
  the training.
* **IAM licence.** IAM is free for non-commercial research but requires registration at
  FKI; `Teklia/IAM-line` on Hugging Face mirrors the line images (may be gated). The
  notebook falls back to a user-supplied zip of sharp handwriting lines.

## Running it

1. Open `colab_nafnet.ipynb` in Colab, Runtime → T4 GPU, run top to bottom. Cell 3 is a
   `--dry_run`; if it reports missing/unexpected keys when loading the GoPro checkpoint,
   compare `ARCH_CONFIGS` in `finetune_nafnet.py` with `options/test/GoPro/NAFNet-width32.yml`
   in the NAFNet clone before training.
2. Download `nafnet_outputs.zip`, unzip into `blur/inputs/`, then on the Mac:
   `bash blur/run_blur_eval.command` and
   `uv run blur/summarize_by_condition.py --severity blur/severity.csv --split-instrument`.
3. Record the run (dataset size, epochs, val PSNR, time) in `blur/README.md` next to the
   CER table so the number is reproducible.

## Known limitations

* Synthetic blur is spatially uniform; real shake in our photos is close to uniform over the
  page but the double-image case (p10 severe) is a two-impulse kernel the generator does not
  produce — add `--kernel motion` runs with two offset lines if that case matters.
* GoPro weights expect RGB natural images; we feed replicated grayscale. The fine-tune is what
  adapts them, so the zero-shot `__nafnet0` baseline is expected to be weak.
* No hyper-parameter search was done; the defaults are NAFNet's GoPro recipe scaled down.
