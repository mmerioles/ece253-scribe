# Blur module — learned branch (NAFNet fine-tuned on synthetic handwriting blur)

The classical branch (`blur/restore_blur_photos.py`, L0 blind deblurring, `__l0` / `__l0v2`)
is the primary method. This folder makes the **learning-based comparison** from the
proposal runnable: NAFNet (Chen et al., ECCV 2022) initialised from the official GoPro
weights and fine-tuned on synthetically blurred handwriting lines, then applied to our
20 real blurred photos and scored with the same fixed TrOCR + `main.py blur` pipeline.

## What is here

| file | role | tested? |
|---|---|---|
| `colab_nafnet.ipynb` | one-click end-to-end run on a free Colab T4 (clone → weights → data → fine-tune → restore → zip) | cells written, **not executed** (no GPU/network in the authoring environment) |
| `build_synthetic_blur_dataset.py` | sharp lines → (blur, sharp) pairs: random linear motion kernels (length 4–30 px, any angle), defocus discs (r 1–5 px), Gaussian noise, JPEG; writes `manifest.csv` with a train/val split | yes (`--selftest`, CPU) |
| `export_lines_from_photos.py` | cuts 96-px-high line crops out of **our clean photos** (contrast-normalised like the restoration input) so the training set contains our paper/pen/pencil statistics; `--holdout` keeps evaluation pages out | yes (CPU, 40 lines from p06–p10) |
| `finetune_nafnet.py` | NAFNet-width32/64 fine-tune: paired random crops, flips/rot90, NAFNet's PSNR loss, AdamW(0.9, 0.9), cosine LR, AMP, `best.pth` on val PSNR; `--dry_run` builds the model and runs one step | `--help` only; **torch path untested** |
| `restore_with_nafnet.py` | tiled inference on the 20 photos (1400-px working size, per-page contrast normalisation identical to v2, 512-px tiles / 64-px blend, padded to ×32), writes `<stem>__nafnet.jpg` + copies of `.txt` / `.boxes.json` | tiling/padding/normalisation `--selftest` (CPU, identity model); **network path untested** |

Nothing in `blur/inputs/` or `blur/outputs/` is produced by this folder yet. Any
`__nafnet` number that appears in a table must come from an actual Colab run followed by
`bash blur/run_blur_eval.command` on the Mac.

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
