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
| `justin_pNN_<condition>__nafnet.jpg` | learned method: NAFNet-width32 fine-tuned on synthetic handwriting blur (`blur/learned/colab_nafnet.ipynb`, Dec 3–6 run) |
| `justin_pNN_<condition>__nafnet0.jpg` | the same network with the official GoPro weights, no fine-tune (zero-shot control) |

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

## Results (Dec 6 run: 187 inputs, TrOCR-base-handwritten, normalized corpus CER %)

Grouped by **measured** severity and instrument (`blur/outputs/by_severity_instrument.csv`,
figure `blur/outputs/fig_cer_by_severity.png`). Lower is better; best per row in bold.

| severity / instrument | lines | photo | contrast only | L0 v1 | L0 v2 | L0 v2 flat | NAFNet 0-shot | NAFNet fine-tuned | **BlurRemover** (routed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| light / pen | 41 | 8.9 | 12.3 | 10.5 | 8.6 | 7.6 | **5.2** | 5.7 | 5.7 |
| moderate / pen | 64 | 23.3 | 22.8 | 18.7 | 19.1 | 17.6 | 16.1 | **13.0** | 13.0 |
| heavy / pen | 54 | 61.2 | 55.1 | 51.0 | 47.1 | 47.1 | 36.7 | **28.8** | 28.8 |
| light / pencil | 30 | 19.2 | 16.2 | **12.4** | 14.6 | 13.5 | 105.5 | 16.5 | 14.6 |
| moderate / pencil (p10 severe, double image) | 10 | **49.4** | 56.9 | 76.1 | 56.9 (guard → cn) | 67.1 | 86.3 | 61.6 | 56.9 |
| heavy / pencil (p10 defocus) | 10 | 52.9 | **38.8** | 110.2 | **38.8** (guard → cn) | 40.0 | 66.3 | 42.7 | 38.8 |
| **all 20 blurred photos** | 209 | 32.1 | — | 31.6 | 26.2 | — | — | 19.9 | **19.2** |

`BlurRemover` (blur/removers.py) routes each photo by its measured ink contrast: pen (≥ 0.25) → NAFNet, faint pencil → classical v2. The routing is 20/20 on our photos (pen 0.32–0.63, pencil 0.03–0.15), so its row is NAFNet on pen pages and L0 v2 on pencil pages; reproduce with `summarize_by_condition.py --severity blur/severity.csv --split-instrument --routed`.

By shutter condition (`by_condition.csv`): motion mild 17.1 → v1 13.0 / v2 13.9 / **NAFNet 11.7**;
motion severe 60.2 → v1 56.8 / v2 49.2 / **NAFNet 32.2**; defocus 23.0 → v1 28.6 / v2 18.8 / v2-flat 17.5 / NAFNet 17.7.
Pooled by measured severity: light 13.3 → v2 11.2 / NAFNet 10.3; moderate 27.0 → 24.5 / **20.0**;
heavy 59.8 → 45.7 / **31.1** (v1: 60.9). Clean pages: 3.8. Resized control stays within ±1 pt of the photo.

Reading:
* **Classical v2** fixes the v1 pencil failures (76 → 57, 110 → 39: its guards fall back to the
  contrast-stretched page, which by itself is the best pencil treatment on heavy blur) and beats v1 on
  every pen group but one (moderate 19.1 vs 18.7, noise). Illumination flattening adds 1–1.5 pt on pen
  but let a wrong kernel through on the double-image pencil photo (57 → 67).
* **NAFNet fine-tuned on synthetic handwriting blur** (blur/learned/, 12 epochs, IAM lines only, val
  PSNR 32.4 dB) is the best method on every pen group — heavy pen 61 → 29, less than half the error —
  and it is 20× faster (1.5 s/page on a T4 vs 30–40 s CPU for v2). The GoPro zero-shot weights already
  help pen (heavy 36.7) but **destroy faint pencil (light 19 → 105 %)**; the handwriting fine-tune
  brings that back to 16.5, which is what the fine-tune buys.
* **Pencil stays classical territory**: light pencil v1 12.4, heavy pencil contrast-only 38.8. The
  double-image photo (two-impulse kernel) is worse than the original under every method — open problem.
  Pencil moderate/heavy are one page / 10 lines each; read them as anecdotes.
* Practical rule the data supports, now implemented as `BlurRemover`: route by ink — NAFNet for pen,
  classical v2 (with its guards) for faint pencil. Overall blurred-photo CER 32.1 → 19.2 %. NAFNet inputs were normalised with whole-frame percentiles (no page mask), slightly
  weaker than v2's box-based stretch; see `blur/learned/README.md`.

## Pipeline interface (`blur/removers.py`)

Three removers implement the shared `ArtifactRemover` base class (`artifact_remover.py`):

```python
from blur.removers import BlurRemover, ClassicBlurRemover, LearnedBlurRemover
clean = BlurRemover().filter(photo)          # DEFAULT: route by ink -> NAFNet for pen, classical v2 for pencil
clean = ClassicBlurRemover().filter(photo)   # photo: uint8 RGB (4000, 3000, 3); back is ignored
clean = LearnedBlurRemover().filter(photo)   # needs blur/learned/NAFNet + blur/learned/weights/nafnet_hw_best.pth
```

On first use the learned branch clones NAFNet and downloads the fine-tuned weights (206 MB release asset
`nafnet-weights-v1`) into git-ignored folders; needs `torch`. Without torch or network, `BlurRemover`
falls back to the classical branch for every page and says so once.

Output is the contrast-normalised grayscale page replicated to RGB (paper white, ink black) at the
input size — the image the OCR numbers above were measured on. `remover.last_info` holds the
per-photo log (ink contrast, λ, which guard fired). `python blur/removers.py photo.jpg [--learned]`
is a one-file smoke test.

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

NAFNet (GoPro init) fine-tuned on synthetic blurred/sharp handwriting lines on Colab;
see `blur/learned/README.md` for the run (12 epochs, val PSNR 32.4 dB) and how to get the
weights for `LearnedBlurRemover`.
