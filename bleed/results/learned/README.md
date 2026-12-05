# Learned branch: DE-GAN on the front photo alone

**Fine-tuned DE-GAN roughly halves OCR error without the back photo. It matches the Rowley-Brooke baseline but stays well behind our paired method with foreground protection.**

28 photos (280 lines) that the paired method could register. Lower CER is better.

| Method | Images used | OCR error (CER) |
| --- | --- | ---: |
| Raw photo | front | 98.7 % |
| Otsu threshold | front | 88.0 % |
| Sauvola threshold | front | 84.6 % |
| DE-GAN, authors' weights | front | 91.9 % |
| **DE-GAN, fine-tuned on synthetic bleed** | front | **50.6 %** |
| Rowley-Brooke baseline | front + back | 53.6 % |
| + Foreground protection (ours, classical) | front + back | 26.8 % |

The two paired rows are the saved [November 20 run](../2026-11-20-improved/README.md); the raw row reproduces that run's 98.71 % exactly.

- **Off-the-shelf DE-GAN does not help.** Trained on scanned manuscripts, it keeps the marker bleed and the grid as ink.
- **Thresholding alone does not help either**, so the gain is from the fine-tune, not from binarizing.
- Without the two development sheets (04, 08): fine-tuned DE-GAN 49.5 %, Rowley-Brooke 53.4 %, protected 27.1 % (22 photos). Also dropping sheet09, whose raw photo was viewed during design: DE-GAN 49.4 % (19 photos).

![Sheet01: photo, official weights, fine-tuned](sheet01.jpg)

## Sheet05 (registration fails for the paired method)

3 photos, 30 lines. Bold front writing, scribbled reverse.

| Method | CER |
| --- | ---: |
| Raw photo | **7.7 %** |
| DE-GAN, authors' weights | 44.8 % |
| DE-GAN, fine-tuned (selected pass 3) | 29.3 % |
| DE-GAN, fine-tuned (earlier pass 2) | 9.6 % |
| Protected classical, manually assisted | 19.3 % |

DE-GAN runs here without any alignment, but still hurts: raw remains best. The checkpoint was chosen on sheets 04 and 08, and the extra training that helped there erased more of this sheet's bold writing.

![Sheet05](sheet05-bold-foreground.jpg)

## Rowley-Brooke database (foreground F-measure)

50 manuscript images, each binarized from one side at native resolution.

| Method | F-measure | Precision | Recall |
| --- | ---: | ---: | ---: |
| Otsu | 83.2 % | 82.2 % | 85.0 % |
| Sauvola | 81.0 % | 87.4 % | 76.2 % |
| **DE-GAN, authors' weights** | **85.5 %** | 85.1 % | 87.4 % |
| DE-GAN, fine-tuned for our photos | 62.4 % | 92.4 % | 50.3 % |

The fine-tune trades manuscripts for phone photos: it learned to delete wide strokes, which is what manuscript foreground looks like at this scale. The paired classical method was not run on this database, so it has no row.

[Example](rowley-brooke-example.jpg): rows are input, ground truth, Otsu, Sauvola, authors' weights, fine-tuned.

## Failures

- **Faint pencil under dark bleed is erased**, and fragments of bleed survive (sheet08, 78.5 % CER; sheets 02 and 06, about 62-63 %, show the same on inspection).

![Sheet08](sheet08-lost-pencil.jpg)

- Per sheet CER: 01 34 %, 02 62 %, 03 35 %, 04 31 %, 05 29 %, 06 63 %, 07 45 %, 08 79 %, 09 50 %, 10 51 %.

## Scope

- Development results with provisional labels; repeated captures are correlated.
- No pixel of a bleed sheet was used in training. The final checkpoint was picked on sheets 04 and 08.
- Binarizing one 1500x2000 photo takes 1.4 s on an Apple M6 GPU. Fine-tuning took about 20 min per 3000 steps (40 min when sharing the machine with OCR).

[Method, data and deviations](../../learned/README.md) | [All numbers](summary.json)
