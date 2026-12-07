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

| Pipeline order | Lines | CER |
| --- | ---: | ---: |
| No processing | 100 | 97.1 % |
| De-bleed (classical), de-shadow, de-blur | 90 | 86.2 % |
| De-bleed (learned), de-shadow, de-blur | 60 | 60.9 % |
| De-shadow, de-bleed (learned), de-blur | 100 | **82.4 %** |
| De-shadow, de-blur, de-bleed (learned) | 100 | 82.9 % |
| De-blur, de-shadow, de-bleed (learned) | 60 | 78.9 % |

With all three artifacts, every ordering reduced the error, but most characters were still wrong. Starting with the learned de-bleed gave the lowest error on the lines it processed, but the de-shadow module could not find the page on 40 lines after that step. Only 20 lines were processed by every ordering, so the orderings are not ranked against each other here.

An example where every step lowers the error, on one photo with all three artifacts. All three steps are the classical methods, in the order de-shadow, de-blur, de-bleed. The CER falls from 107 % to 103 %, 93 % and 61 %.

![Each step lowers the error on a photo with all three artifacts](multi/results/steps-bleed-shadow-blur-improving-20261206_173121.jpg)

## Final Results

### Summary by Artifact Combination

Average CER of each multi-artifact set before and after its best pipeline. The best pipeline is chosen among the orderings that processed every scored line. Averages are pooled over characters.

| Artifacts present | Lines | Average CER, no processing | Best pipeline order | Average CER, best pipeline |
| --- | ---: | ---: | --- | ---: |
| Shadow + blur | 100 | 20.7 % | De-shadow, de-blur | 9.6 % |
| Bleed-through + blur | 70 | 116.0 % | De-bleed (learned), de-blur | 72.1 % |
| Bleed-through + shadow | 100 | 87.6 % | De-bleed (learned), de-shadow | 32.0 % |
| Shadow + blur + bleed-through | 100 | 97.1 % | De-shadow, de-bleed (learned), de-blur | 82.4 % |
| **All four sets** | **370** | **80.7 %** | | **49.2 %** |

Across the whole data set, pooled over characters:

| | Lines scored | CER before | CER after |
| --- | ---: | ---: | ---: |
| Single artifact (classical de-shadow, routed de-blur, classical de-bleed) | 789 | 47.9 % | 16.0 % |
| Two or three artifacts (best ordering per set) | 370 | 80.7 % | 49.2 % |

- 1,219 lines of handwriting were captured and 1,159 were scored.
- The order of the modules matters. In both two-artifact sets with blur, de-blur worked best as the last step.
- A module should only be applied when its artifact is present.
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
