# Blur (Justin)

Each handwritten page is photographed in four conditions and scored with the
shared `main.py` TrOCR baseline. Restored versions are added later as extra
inputs (same `.txt`/`.boxes.json`), so "with vs. without restoration" is just
two rows of `blur/outputs/summary.json`.

## Inputs (`blur/inputs/`)

| file | how it was shot |
|---|---|
| `justin_pNN_clean.jpg` | same spot, steady, no artifact |
| `justin_pNN_blur_motion_mild.jpg` | shutter 1/30 s, slight hand movement during exposure |
| `justin_pNN_blur_motion_severe.jpg` | shutter 1/8 s, same movement |
| `justin_pNN_blur_defocus_moderate.jpg` | same distance, focus locked on an object at a different depth |
| `justin_pNN_<condition>__l0.jpg` | restored by the classical module (L0 blind kernel on a high-ink patch + hyper-Laplacian deconvolution), 2800 px long side |
| `justin_pNN_<condition>__ctrl.jpg` | the same photo only resized to 2800 px — resolution-matched "no restoration" control |
| `justin_pNN_<condition>__cn.jpg` | contrast-stretch only (v2 pre-processing, no deconvolution) — isolates how much of v2's gain is just normalisation; also what v2 falls back to when its guard rejects a photo |
| `justin_pNN_<condition>__l0v2.jpg` | classical module **v2** (pencil fix, see below); supersedes `__l0` |
| `justin_pNN_<condition>__cnf.jpg`, `__l0v2f.jpg` | same two, but the paper brightness is flattened first (`--flatten`: divide by a background estimate = grey closing over 12 % of the long side + Gaussian, on the page-masked image; smaller windows bite into defocus-widened strokes and lower the measured ink contrast) so shadows / vignetting do not survive the contrast stretch — visibly fixes the dark band on p10 defocus; A/B against `__cn` / `__l0v2` in the same OCR run |
| `justin_pNN_<condition>__nafnet.jpg` | learned method (NAFNet fine-tuned on synthetic handwriting blur); produced by `blur/learned/colab_nafnet.ipynb` — not yet run |

Pages: p01–p04 pen/squared, p05–p07 pen/blank, p08 pencil/squared, p09–p10
pencil/blank. All pages carry the same 10 sentences; the `.txt` is
`bleed/inputs/baseline.txt` (no list numbers — the boxes exclude them) **split
the way it was physically written**: on p01 sentence 5 wraps onto a second
line ("The shadow passed every" / "test") so its `.txt` has 11 lines, p02 has
12. Boxes are per physical line, and `main.py` needs box count == txt lines.

## Boxes: generate, don't draw

```
uv run blur/make_boxes.py blur/inputs/justin_p06_clean.jpg blur/inputs/justin_p06_blur_*.jpg --lines 10
```

`--lines` is the number of *physical* lines on that page (11 for p01, 12 for p02).

The first file is the sharp reference for that page. The script finds the
page's four corners in each photo (white page on the dark desk), takes the
line layout once from the reference, and projects it into every photo — so it
also works on photos far too blurred for feature matching. Needs numpy +
Pillow only. Check `blur/outputs/boxes_preview/*.jpg` (red = line boxes,
green = detected page) before running OCR; fix a bad one by hand if needed.

Then:

```
uv run main.py blur --prepare-only          # look at the crops
uv run main.py blur                         # OCR + CER/WER -> blur/outputs/
uv run blur/summarize_by_condition.py       # CER/WER per condition x method (Markdown table)
```

## Results (Dec 3 run: 147 inputs, TrOCR-base-handwritten, normalized corpus CER)

Grouped by **measured** severity and instrument (`blur/outputs/by_severity_instrument.csv`,
figure `blur/outputs/fig_cer_by_severity.png`). Numbers in %, lower is better.

| severity / instrument | lines | photo | contrast only | flat+contrast | L0 v1 | **L0 v2** | L0 v2 flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| light / pen | 41 | 8.9 | 12.3 | 13.0 | 10.5 | 8.6 | **7.6** |
| moderate / pen | 64 | 23.3 | 22.8 | 21.8 | 18.7 | 19.1 | **17.6** |
| heavy / pen | 54 | 61.2 | 55.1 | 54.0 | 51.0 | **47.1** | **47.1** |
| light / pencil | 30 | 19.2 | 16.2 | 15.7 | **12.4** | 14.6 | 13.5 |
| moderate / pencil (p10 severe, double image) | 10 | 49.4 | 56.9 | **48.2** | 76.1 | 56.9 (guard → cn) | 67.1 |
| heavy / pencil (p10 defocus) | 10 | 52.9 | **38.8** | 40.0 | 110.2 | **38.8** (guard → cn) | 40.0 (guard → cnf) |

By shutter-setting condition (`by_condition.csv`): motion mild 17.1 → v1 13.0 / v2 13.9 / v2-flat 13.5;
motion severe 60.2 → v1 56.8 / **v2 49.2** / v2-flat 50.3; defocus 23.0 → v1 28.6 / **v2 18.8** / v2-flat 17.5.
Pooled by measured severity: light 13.3 → 11.2 (v2) / 10.1 (v2-flat); moderate 27.0 → 24.5 / 24.6;
heavy 59.8 → **45.7** / 45.9 (v1: 60.9).

Reading: v2 removes the v1 pencil failures (76 → 57, 110 → 39: the guards fall back to the
contrast-stretched image, which by itself is the best pencil treatment on heavy blur) and improves
every pen group over v1 except moderate (18.7 vs 19.1, within noise). Illumination flattening helps
pen (light 8.6 → 7.6, moderate 19.1 → 17.6) but let a wrong kernel through on the double-image
pencil photo (57 → 67); the double-image case (two-impulse kernel) is the open problem. Pencil groups
are 1 page / 10 lines each — treat them as anecdotes until p08 and p09-severe are shot.
Resized control stays within ±1 pt of the photo throughout.

## Classical restoration (`blur/restore_blur_photos.py`)

```
uv run blur/restore_blur_photos.py blur/inputs/justin_p*_blur_*.jpg --write_cn --csv blur/restore_log_v2.csv
uv run blur/restore_blur_photos.py blur/inputs/justin_p*_blur_*.jpg --flatten --tag l0v2f --write_cn --cn_tag cnf --csv blur/restore_log_v2f.csv
```

Runs inside the team environment: the restoration code is vendored in
`blur/scribe_blur/` (numpy / scipy / OpenCV / Pillow; scikit-image's Otsu is
replaced by an OpenCV helper). ~40 s per photo on a laptop CPU. Outputs
`__l0v2` (+ `__cn` with `--write_cn`, `__ctrl` with `--write_ctrl`); kernels are
written to `blur/outputs/kernels_v2/`. Use `--variant v1 --tag l0` to reproduce
the original `__l0` files (`blur/restore_log.csv`).

Per photo: downscale to 1400 px, mask everything outside the page polygon
(page corners as in `make_boxes.py`), pick the highest-ink 256-px text patch,
estimate the blur kernel there with the L0 intensity+gradient prior
(Pan et al., CVPR 2014; `scribe_blur/l0_deblur.py`), upsample the kernel and
deconvolve the whole page at 2800 px with a hyper-Laplacian prior
(`scribe_blur/nonblind.py`).

**v1 → v2 (pencil fix).** v1 failed on faint pencil (p08–p10): the kernel
patch landed on the desk edge or a blank area, the two-tone L0 prior found no
dark strokes, the kernel degenerated and the fixed regularisation weight
amplified noise (p09/p10 defocus CER went up, not down). v2 changes:

* ink contrast `C` = paper − ink (80th − 2nd percentile of the pixels **inside
  the photo's line boxes**; pen ≈ 0.5–0.65, pencil ≈ 0.11–0.25); the page is
  contrast-normalised (paper → 1, ink → 0) before kernel estimation and
  deconvolution, and the output stays normalised;
* regularisation weight `λ = clip(0.004 · 0.65 / C, 0.004, 0.03)` — lower SNR,
  stronger prior (chosen by a visual λ sweep on p09/p10, 0.01–0.02 best);
* kernel estimation runs on a local two-tone stretch of the chosen patch (the
  L0 intensity prior wants near-binary text); the output normalisation uses `C`;
* three guards, any of which makes the photo fall back to the contrast-stretched
  image (`__l0v2 == __cn`, noted in the `guard` column of `restore_log_v2.csv`):
  the estimated kernel fills the whole 25-px search window (no kernel found —
  faint-pencil defocus); the kernels estimated on two independent text patches
  disagree (normalised cross-correlation < 0.75 — double-image shake, p10 severe;
  heavy shake on p01); or, in the output, blank paper is more than half as rough
  (Laplacian variance) as the text, or the text did not get at least 1.2× sharper
  (noise amplification / over-smoothing).

## Blur severity: measured, not nominal (`blur/relabel_severity.py`)

The shutter-speed labels (mild 1/30 s, severe 1/8 s) overlap badly because
hand movement varies shot to shot. `relabel_severity.py` rectifies each blurred
photo and its clean photo into the page frame and estimates the clean→blur
kernel by Wiener deconvolution; its RMS radius in page-frame pixels
(`radius_px`, 1 px ≈ 0.25 mm, strokes 2–3 px) is the measured severity:
light < 4, moderate 4–8, heavy ≥ 8 px → `blur/severity.csv`. On the Nov-22 set
this gives 7 / 7 / 6 photos and correlates with un-restored CER (Spearman 0.59;
the variance-of-Laplacian ratio does not, −0.18, because noise dominates it on
pencil and a double image keeps its high frequencies).

```
uv run blur/relabel_severity.py                                            # -> blur/severity.csv
uv run blur/summarize_by_condition.py --severity blur/severity.csv --split-instrument
```

The second command prints the CER/WER table grouped by measured severity and
pen vs pencil instead of by shutter setting.

## Learned branch (`blur/learned/`)

NAFNet (GoPro init) fine-tuned on synthetic blurred/sharp handwriting lines, run
on Colab; see `blur/learned/README.md`. Scripts are in place and CPU-tested; the
GPU run has not been done yet, so there are no `__nafnet` inputs or numbers.
