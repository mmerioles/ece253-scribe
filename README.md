# SCRIBE: Shadow, Camera-blur, and Reverse-Ink Bleed Elimination for Handwritten Note Recognition

Team ScanMyNotes: Josh Park, Justin Seo, Matthew Merioles. ECE 253, Fall 2026.

![De-shadow, de-blur and de-bleed, before and after](assets/demo.gif)

## Objective

Improve the machine-readability of handwritten notes by removing three common capture artifacts: shadows, blur, and bleed-through.

- Handwritten notes are mostly captured as phone photos.
- Three artifacts degrade recognition: shadow, blur, and bleed-through.
- SCRIBE is a preprocessing pipeline placed in front of a fixed recognizer (TrOCR).
- Each artifact has one module, with one classical and one learned method adapted for handwriting.
- Each artifact is studied independently, and the modules are then chained on multi-artifact photos.

Performance is measured as the character error rate (CER) of TrOCR on the same text lines before and after processing. Lower is better.

## Data Set

All photos were written and captured by the team. Every sheet has ten numbered lines of handwriting, and each line is scored separately.

| Set | Lines of text | Photos |
| --- | ---: | ---: |
| Shadow | 300 | 30 |
| Blur | 209 | 20 |
| Bleed-through | 310 | 31 |
| Shadow + blur | 100 | 10 |
| Bleed-through + blur | 100 | 10 |
| Bleed-through + shadow | 100 | 10 |
| Shadow + blur + bleed-through | 100 | 10 |
| **Total** | **1,219** | **121** |

Each sheet also has a clean scan or photo as a reference, and the bleed-through sheets have a photo of the reverse side. The learned methods were fine-tuned on public and synthetic data; the photos above were used for evaluation.

## Methods

| Artifact | Classical method | Learned method |
| --- | --- | --- |
| Shadow | Bako et al. (2016), with a block size set from the stroke width and separate paper estimates on each side of a shadow edge | BEDSR-Net (Lin et al., 2020), fine-tuned on synthetic shadows |
| Blur | Pan et al. (2014) blind deblurring with an L0 text prior, with a weaker prior for pencil and a sharpness gate | NAFNet (Chen et al., 2022), fine-tuned on synthetic blurred handwriting |
| Bleed-through | Rowley-Brooke et al. (2013), which uses a photo of the reverse side, modified to preserve faint foreground writing | DE-GAN (Souibgui and Kessentini, 2022), fine-tuned on synthetic bleed-through; uses the front photo only |

### Hyperparameter Tuning: Bleed-through

- **Classical:** the settings were tuned by hand on one development sheet (sheet 8).
- **Learned:** eight fine-tuning passes varied the synthetic data, step count and loss weighting, and were compared by CER on two development sheets (79.6 % down to 26.6 %). The output threshold (0.35) and input size (3,000 px long side) were chosen on the same sheets.

Module details: [shadow/](shadow/), [blur/](blur/), [bleed/](bleed/).

## Results: Single Artifact

| Module | Lines | CER before | CER after |
| --- | ---: | ---: | ---: |
| De-shadow, classical | 300 | 1.6 % | 0.6 % |
| De-blur, classical and learned (pen to NAFNet, pencil to classical) | 209 | 32.1 % | 19.2 % |
| De-bleed, classical (with the reverse-side photo) | 280 | 98.7 % | 26.8 % |
| De-bleed, learned (front photo only) | 280 | 98.7 % | 28.3 % |

## Results: Multi-Artifact Pipeline

The modules share one interface (`artifact_remover.py`) and are chained in `pipeline.py`. Each row of a figure is one ordering of the modules. The label above each image gives the module, whether its classical or learned method was used, and the CER after that step.

In the tables, "Lines" is the number of lines an ordering processed. An ordering processes fewer lines when one of its modules cannot run on a photo, for example when the reverse-side photo cannot be aligned.

### Shadow + Blur

![Pipeline steps on a shadow and blur photo](multi/results/steps-shadow-blur-IMG_5486.jpg)

| Pipeline order | Lines | CER |
| --- | ---: | ---: |
| No processing | 100 | 20.7 % |
| De-shadow, de-blur | 100 | **9.6 %** |
| De-blur, de-shadow | 90 | 25.2 % |
| De-shadow, de-blur, de-bleed (learned) | 100 | 78.7 % |

Removing the shadow first gave the lowest error. Applying de-bleed to a page without bleed-through increased the error.

### Bleed-through + Blur

![Pipeline steps on a bleed-through and blur photo](multi/results/steps-bleed-blur-20261205_195925.jpg)

| Pipeline order | Lines | CER |
| --- | ---: | ---: |
| No processing | 70 | 116.0 % |
| De-bleed (classical), de-blur | 40 | 69.3 % |
| De-bleed (learned), de-blur | 70 | **72.1 %** |
| De-blur, de-bleed (learned) | 70 | 104.1 % |

Removing the bleed-through first gave the lowest error. On the 40 lines that every ordering processed, the learned and classical de-bleed were close (66.9 % and 69.3 %). Thirty lines were too blurred to locate and were not scored.

### Bleed-through + Shadow

![Pipeline steps on a bleed-through and shadow photo](multi/results/steps-bleed-shadow-20261206_172305.jpg)

| Pipeline order | Lines | CER |
| --- | ---: | ---: |
| No processing | 100 | 87.6 % |
| De-bleed (classical), de-shadow | 90 | 55.5 % |
| De-bleed (learned), de-shadow | 100 | **32.0 %** |
| De-shadow, de-bleed (learned) | 100 | 32.1 % |

The learned de-bleed gave the lowest error in either position. The classical de-bleed was less effective under a shadow.

### Shadow + Blur + Bleed-through

![Pipeline steps on a photo with all three artifacts](multi/results/steps-bleed-shadow-blur-20261206_173121.jpg)

The figure shows five example orderings on one photo. It is not the ranking; the ranking over all ten photos is in the table below.

#### Best Combination of Methods

Every order of the three modules was run with the classical and the learned method of each, 48 combinations in total. The table ranks the 17 combinations that processed all 100 lines. The other 31 failed on at least one photo, always in a classical module: the classical de-bleed could not align the reverse-side photo, the classical de-blur could not find a text patch to estimate the blur from, or the classical de-shadow could not find the page.

| Pipeline (first to last) | Lines | CER | WER |
| --- | ---: | ---: | ---: |
| No processing | 100 | 97.1 % | 111.6 % |
| De-bleed (learned), de-blur (learned), de-shadow (learned) | 100 | **66.6 %** | 97.6 % |
| De-bleed (learned), de-blur (learned), de-shadow (classical) | 100 | **66.6 %** | 95.9 % |
| De-shadow (learned), de-blur (learned), de-bleed (learned) | 100 | **66.8 %** | 97.0 % |
| De-bleed (learned), de-shadow (learned), de-blur (classical) | 100 | 68.9 % | 102.4 % |
| De-bleed (learned), de-blur (classical), de-shadow (classical) | 100 | 71.1 % | 109.2 % |
| Worst: De-blur (learned), de-bleed (learned), de-shadow (learned) | 100 | 90.2 % | 104.9 % |

- The best result is a three-way tie within 0.2 points: about 66.6 %, down from 97.1 %. All three use the learned de-bleed (DE-GAN) and the learned de-blur (NAFNet).
- The position of de-shadow mattered. With learned methods throughout, de-shadow last gave 66.6 %, de-shadow between de-bleed and de-blur gave 74.9 %, and the classical de-shadow as the first step gave 82 % to 89 %. In the last position, the classical and learned de-shadow scored the same.
- The learned de-bleed is in every combination that processed all lines. The classical de-bleed needs the reverse-side photo aligned, which often failed under blur and shadow.
- One combination that is not ranked scored lower on the photos it processed: de-bleed (learned), de-shadow (classical), de-blur (learned) reached 60.9 % on 60 lines, and the classical de-shadow could not find the page on the other 40. On the same 60 lines the third tied combination scored 60.1 % and the other two 66.5 % and 67.9 %.
- Most characters are still wrong after the best combination, and the word error rate stays near 100 %.

#### All 48 Combinations

Every combination of order and method on the ten photos with all three artifacts, from `multi/results/all-three-methods-ocr.json`.

- **CER raw** is the error of the unprocessed photos on the same lines the combination processed, and **CER after** is the error after the pipeline.
- **Change** is CER after minus CER raw in percentage points, and **Relative** is that change as a share of CER raw. Negative is an improvement.
- **WER after** is the word error rate after the pipeline (raw: 111.6 % on all 100 lines).

Combinations that processed all 100 lines (17), lowest CER first:

| Rank | Pipeline (first to last) | Lines | CER raw | CER after | Change (points) | Relative | WER after |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | De-bleed (learned), de-blur (learned), de-shadow (learned) | 100 | 97.1 % | 66.6 % | -30.5 | -31 % | 97.6 % |
| 2 | De-bleed (learned), de-blur (learned), de-shadow (classical) | 100 | 97.1 % | 66.6 % | -30.5 | -31 % | 95.9 % |
| 3 | De-shadow (learned), de-blur (learned), de-bleed (learned) | 100 | 97.1 % | 66.8 % | -30.3 | -31 % | 97.0 % |
| 4 | De-bleed (learned), de-shadow (learned), de-blur (classical) | 100 | 97.1 % | 68.9 % | -28.2 | -29 % | 102.4 % |
| 5 | De-bleed (learned), de-blur (classical), de-shadow (classical) | 100 | 97.1 % | 71.1 % | -26.0 | -27 % | 109.2 % |
| 6 | De-bleed (learned), de-blur (classical), de-shadow (learned) | 100 | 97.1 % | 72.3 % | -24.8 | -26 % | 111.6 % |
| 7 | De-bleed (learned), de-shadow (learned), de-blur (learned) | 100 | 97.1 % | 74.9 % | -22.2 | -23 % | 104.1 % |
| 8 | De-shadow (learned), de-bleed (learned), de-blur (learned) | 100 | 97.1 % | 75.7 % | -21.4 | -22 % | 94.6 % |
| 9 | De-blur (learned), de-shadow (classical), de-bleed (learned) | 100 | 97.1 % | 75.9 % | -21.2 | -22 % | 106.9 % |
| 10 | De-blur (learned), de-bleed (learned), de-shadow (classical) | 100 | 97.1 % | 78.5 % | -18.6 | -19 % | 109.2 % |
| 11 | De-blur (learned), de-shadow (learned), de-bleed (learned) | 100 | 97.1 % | 79.5 % | -17.6 | -18 % | 102.8 % |
| 12 | De-shadow (classical), de-bleed (learned), de-blur (classical) | 100 | 97.1 % | 81.7 % | -15.4 | -16 % | 116.7 % |
| 13 | De-shadow (classical), de-bleed (learned), de-blur (learned) | 100 | 97.1 % | 82.4 % | -14.7 | -15 % | 100.6 % |
| 14 | De-shadow (classical), de-blur (learned), de-bleed (learned) | 100 | 97.1 % | 82.9 % | -14.2 | -15 % | 114.1 % |
| 15 | De-shadow (learned), de-bleed (learned), de-blur (classical) | 100 | 97.1 % | 84.6 % | -12.5 | -13 % | 105.4 % |
| 16 | De-shadow (classical), de-blur (classical), de-bleed (learned) | 100 | 97.1 % | 88.9 % | -8.3 | -8 % | 111.1 % |
| 17 | De-blur (learned), de-bleed (learned), de-shadow (learned) | 100 | 97.1 % | 90.2 % | -6.9 | -7 % | 104.9 % |

Combinations that failed on at least one photo (31), largest relative improvement first. Each is compared with the raw photos it processed, so CER raw differs from row to row:

| Pipeline (first to last) | Lines | CER raw | CER after | Change (points) | Relative | WER after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| De-shadow (classical), de-blur (learned), de-bleed (classical) | 10 | 94.9 % | 45.5 % | -49.4 | -52 % | 67.3 % |
| De-bleed (learned), de-shadow (classical), de-blur (learned) | 60 | 95.7 % | 60.9 % | -34.8 | -36 % | 91.0 % |
| De-bleed (learned), de-shadow (classical), de-blur (classical) | 60 | 95.7 % | 67.8 % | -27.9 | -29 % | 99.3 % |
| De-blur (classical), de-shadow (classical), de-bleed (classical) | 10 | 106.6 % | 76.6 % | -30.1 | -28 % | 97.9 % |
| De-blur (learned), de-shadow (classical), de-bleed (classical) | 70 | 103.0 % | 76.0 % | -27.0 | -26 % | 99.7 % |
| De-shadow (learned), de-blur (learned), de-bleed (classical) | 70 | 103.0 % | 76.6 % | -26.4 | -26 % | 102.5 % |
| De-blur (learned), de-bleed (classical), de-shadow (classical) | 80 | 101.1 % | 75.6 % | -25.4 | -25 % | 100.8 % |
| De-bleed (classical), de-shadow (classical), de-blur (classical) | 90 | 100.8 % | 76.6 % | -24.3 | -24 % | 104.5 % |
| De-bleed (classical), de-shadow (learned), de-blur (learned) | 90 | 100.8 % | 78.0 % | -22.9 | -23 % | 100.7 % |
| De-bleed (classical), de-shadow (learned), de-blur (classical) | 50 | 96.7 % | 74.9 % | -21.8 | -23 % | 105.2 % |
| De-shadow (classical), de-blur (classical), de-bleed (classical) | 70 | 100.8 % | 78.8 % | -22.0 | -22 % | 104.0 % |
| De-blur (learned), de-shadow (learned), de-bleed (classical) | 90 | 100.8 % | 79.1 % | -21.7 | -22 % | 100.0 % |
| De-shadow (learned), de-blur (classical), de-bleed (classical) | 40 | 96.9 % | 76.7 % | -20.2 | -21 % | 98.4 % |
| De-bleed (classical), de-blur (learned), de-shadow (classical) | 90 | 100.8 % | 79.9 % | -20.9 | -21 % | 108.1 % |
| De-blur (learned), de-bleed (classical), de-shadow (learned) | 80 | 101.1 % | 80.8 % | -20.2 | -20 % | 103.5 % |
| De-bleed (classical), de-blur (learned), de-shadow (learned) | 90 | 100.8 % | 82.4 % | -18.4 | -18 % | 108.1 % |
| De-bleed (classical), de-blur (classical), de-shadow (learned) | 40 | 103.2 % | 86.3 % | -16.9 | -16 % | 112.7 % |
| De-bleed (classical), de-blur (classical), de-shadow (classical) | 40 | 103.2 % | 88.1 % | -15.1 | -15 % | 105.8 % |
| De-shadow (classical), de-bleed (classical), de-blur (classical) | 90 | 100.8 % | 86.9 % | -13.9 | -14 % | 117.8 % |
| De-shadow (learned), de-bleed (classical), de-blur (learned) | 90 | 100.8 % | 87.2 % | -13.6 | -14 % | 109.0 % |
| De-blur (classical), de-bleed (classical), de-shadow (learned) | 20 | 105.2 % | 91.3 % | -14.0 | -13 % | 123.4 % |
| De-blur (classical), de-shadow (learned), de-bleed (classical) | 40 | 103.2 % | 91.9 % | -11.3 | -11 % | 114.3 % |
| De-shadow (learned), de-bleed (classical), de-blur (classical) | 50 | 96.7 % | 87.4 % | -9.3 | -10 % | 115.5 % |
| De-bleed (classical), de-shadow (classical), de-blur (learned) | 90 | 100.8 % | 91.4 % | -9.5 | -9 % | 127.1 % |
| De-shadow (classical), de-bleed (classical), de-blur (learned) | 90 | 100.8 % | 99.1 % | -1.7 | -2 % | 147.3 % |
| De-blur (classical), de-bleed (classical), de-shadow (classical) | 20 | 105.2 % | 103.5 % | -1.7 | -2 % | 139.4 % |
| De-blur (classical), de-shadow (learned), de-bleed (learned) | 50 | 95.3 % | 100.5 % | +5.2 | +5 % | 126.4 % |
| De-shadow (learned), de-blur (classical), de-bleed (learned) | 60 | 91.5 % | 100.2 % | +8.7 | +10 % | 115.8 % |
| De-blur (classical), de-bleed (learned), de-shadow (learned) | 50 | 95.3 % | 106.9 % | +11.6 | +12 % | 132.3 % |
| De-blur (classical), de-bleed (learned), de-shadow (classical) | 50 | 95.3 % | 116.2 % | +20.8 | +22 % | 118.3 % |
| De-blur (classical), de-shadow (classical), de-bleed (learned) | 50 | 95.3 % | 123.9 % | +28.6 | +30 % | 120.9 % |

"De-shadow (learned)" in these tables is BEDSR-Net with the authors' published weights, not the fine-tuned weights.

An example where every step lowers the error, on one photo with all three artifacts. All three steps are the classical methods, in the order de-shadow, de-blur, de-bleed. The CER falls from 107 % to 103 %, 93 % and 61 %.

![Each step lowers the error on a photo with all three artifacts](multi/results/steps-bleed-shadow-blur-improving-20261206_173121.jpg)

## Final Results

### Summary by Artifact Combination

Average CER of each multi-artifact set before and after its best pipeline. The best pipeline is chosen among the orderings that processed every scored line. Averages are pooled over characters. The two-artifact rows compare three orderings each, with one default method per module; the three-artifact row is the best of the 48 combinations of order and method.

| Artifacts present | Lines | Average CER, no processing | Best pipeline order | Average CER, best pipeline |
| --- | ---: | ---: | --- | ---: |
| Shadow + blur | 100 | 20.7 % | De-shadow, de-blur | 9.6 % |
| Bleed-through + blur | 70 | 116.0 % | De-bleed (learned), de-blur | 72.1 % |
| Bleed-through + shadow | 100 | 87.6 % | De-bleed (learned), de-shadow | 32.0 % |
| Shadow + blur + bleed-through | 100 | 97.1 % | De-bleed (learned), de-blur (learned), de-shadow | 66.6 % |
| **All four sets** | **370** | **80.7 %** | | **44.7 %** |

Across the whole data set, pooled over characters:

| | Lines scored | CER before | CER after |
| --- | ---: | ---: | ---: |
| Single artifact (classical de-shadow, routed de-blur, classical de-bleed) | 789 | 47.9 % | 16.0 % |
| Two or three artifacts (best ordering per set) | 370 | 80.7 % | 44.7 % |

- 1,219 lines of handwriting were captured and 1,159 were scored.
- The order of the modules matters. In both two-artifact sets with blur, de-blur worked best as the last step.
- A module should only be applied when its artifact is present.
- With all three artifacts, the best combination was the learned de-bleed, the learned de-blur, then de-shadow (97.1 % to 66.6 %).
- Blur combined with bleed-through remains the hardest case.

## Usage

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root:

```sh
uv run main.py bleed             # CER of the raw photos for one artifact (bleed, blur or shadow)
uv run main.py bleed --classic   # apply one method first, then score (--classic or --learned)
uv run multi/make_boxes.py multi/inputs/bleed-shadow   # line boxes for new photos of the bleed sheets
uv run pipeline.py               # multi-artifact pipelines on multi/inputs/
uv run multi/report.py           # CER of each pipeline and the step figures
```

Input format:

- Blur and shadow: `photo.jpg`, `photo.txt` (one line of text per row, without list numbers) and `photo.boxes.json` (`[left, top, right, bottom]` as fractions from 0 to 1).
- Bleed-through: `inputs/sheetNN/front-NN.jpg` with matching boxes, a shared `truth.txt`, and `back.jpg`.

Results are written to `<artifact>/outputs/`.
