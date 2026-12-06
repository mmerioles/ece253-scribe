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

All photos were written and captured by the team.

| Set | Contents |
| --- | --- |
| Shadow | 10 sheets, each with a clean scan and 3 photos with a cast shadow |
| Blur | 10 sheets, each with a clean photo and photos with motion blur and defocus |
| Bleed-through | 10 sheets with marker on the reverse side, 31 front photos and 10 back photos |
| Multi-artifact | 10 photos with shadow and blur, 10 photos with bleed-through and blur |

The learned methods were fine-tuned on public and synthetic data. The photos above were used for evaluation.

## Methods

| Artifact | Classical method | Learned method |
| --- | --- | --- |
| Shadow | Bako et al. (2016), with a block size set from the stroke width and separate paper estimates on each side of a shadow edge | BEDSR-Net (Lin et al., 2020), fine-tuned on synthetic shadows |
| Blur | Pan et al. (2014) blind deblurring with an L0 text prior, with a weaker prior for pencil and a sharpness gate | NAFNet (Chen et al., 2022), fine-tuned on synthetic blurred handwriting |
| Bleed-through | Rowley-Brooke et al. (2013), which uses a photo of the reverse side, modified to preserve faint foreground writing | DE-GAN (Souibgui and Kessentini, 2022), fine-tuned on synthetic bleed-through; uses the front photo only |

Module details: [shadow/](shadow/), [blur/](blur/), [bleed/](bleed/).

## Results: Single Artifact

| Module | CER before | CER after | Evaluation set |
| --- | ---: | ---: | --- |
| De-shadow, classical | 2.6 % | 1.2 % | Lines crossing a hard shadow edge |
| De-blur, classical and learned | 32.1 % | 19.2 % | Blurred photos; pen is routed to NAFNet and pencil to the classical method |
| De-bleed, classical | 98.7 % | 26.8 % | 28 front photos, with the reverse-side photo |
| De-bleed, learned | 98.7 % | 28.3 % | The same 28 front photos, front only |

## Results: Multi-Artifact Pipeline

The modules share one interface (`artifact_remover.py`) and are chained in `pipeline.py`. Each row of a figure is one ordering of the modules. The label above each image gives the module, whether its classical or learned method was used, and the CER after that step.

### Shadow and Blur

![Pipeline steps on IMG_5486](multi/results/steps-shadow-blur-IMG_5486.jpg)

| Pipeline order | CER (10 photos) |
| --- | ---: |
| No processing | 20.7 % |
| De-shadow, then de-blur | **9.6 %** |
| De-blur, then de-shadow | 25.2 % |
| De-shadow, de-blur, then de-bleed (learned) | 78.7 % |

- The order of the modules matters. Removing the shadow first gave the lowest error.
- Applying de-bleed to a page without bleed-through increased the error.
- A second example with double-image blur is shown in [steps-shadow-blur-IMG_5514.jpg](multi/results/steps-shadow-blur-IMG_5514.jpg).

### Bleed-through and Blur

![Pipeline steps on a bleed-through and blur photo](multi/results/steps-bleed-blur-20261205_195925.jpg)

| Pipeline order | Photos scored | CER |
| --- | ---: | ---: |
| No processing | 6 | 106.5 % |
| De-bleed (classical), then de-blur | 4 | **67.1 %** |
| De-bleed (learned), then de-blur | 6 | 72.8 % |
| De-blur, then de-bleed (learned) | 6 | 123.9 % |

- Removing the bleed-through first gave the lowest error. De-blurring first sharpens the bleed-through together with the writing.
- This combination is harder than shadow and blur: the best ordering still leaves most characters wrong.
- Six of the ten photos could be scored. The classical de-bleed needs to align the reverse-side photo and succeeded on four of the ten.

## Usage

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root:

```sh
uv run main.py bleed             # CER of the raw photos for one artifact (bleed, blur or shadow)
uv run main.py bleed --classic   # apply one method first, then score (--classic or --learned)
uv run pipeline.py               # multi-artifact pipelines on multi/inputs/
uv run multi/report.py           # CER of each pipeline and the step figures
```

Input format:

- Blur and shadow: `photo.jpg`, `photo.txt` (one line of text per row, without list numbers) and `photo.boxes.json` (`[left, top, right, bottom]` as fractions from 0 to 1).
- Bleed-through: `inputs/sheetNN/front-NN.jpg` with matching boxes, a shared `truth.txt`, and `back.jpg`.

Results are written to `<artifact>/outputs/`.
