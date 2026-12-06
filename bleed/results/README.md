# Bleed removal results

Character error rate (CER) of the fixed TrOCR recognizer on the same line crops for every method. Lower is better.

## Main set: 28 photos, 280 lines

Sheets 1-4 and 6-10, the photos both methods can process.

| Method | Photos it needs | CER |
| --- | --- | ---: |
| Raw photo | front | 98.7 % |
| Otsu threshold | front | 88.0 % |
| Sauvola threshold | front | 84.6 % |
| DE-GAN, authors' weights | front | 91.9 % |
| **Learned: DE-GAN fine-tuned on synthetic bleed** | front | **28.3 %** |
| Rowley-Brooke restoration | front + back | 53.6 % |
| **Classical: Rowley-Brooke + foreground protection** | front + back | **26.8 %** |

## By sheet

| Sheet | Raw | Classical | Learned |
| --- | ---: | ---: | ---: |
| 01 | 76 % | 26 % | 40 % |
| 02 | 100 % | 55 % | 75 % |
| 03 | 82 % | 17 % | 13 % |
| 04 | 103 % | 18 % | 6 % |
| 06 | 102 % | 14 % | 26 % |
| 07 | 117 % | 23 % | 15 % |
| 08 | 98 % | 34 % | 47 % |
| 09 | 102 % | 34 % | 17 % |
| 10 | 106 % | 25 % | 16 % |
| 05 (separate, 3 photos) | 8 % | registration fails | 46 % |

The learned method wins on five sheets and the classical method on four. Sheet 5 has bold front writing over scribbled bleed and reads best untouched.

## Foreground F-measure on the Rowley-Brooke database

50 scanned manuscript images with hand-made text masks, each binarized from one side. The classical method was not run on this database.

| Method | F-measure | Precision | Recall |
| --- | ---: | ---: | ---: |
| Otsu | 83.2 % | 82.2 % | 85.0 % |
| Sauvola | 81.0 % | 87.4 % | 76.2 % |
| **DE-GAN, authors' weights** | **85.5 %** | 85.1 % | 87.4 % |
| DE-GAN fine-tuned for our photos | 72.0 % | 95.1 % | 58.9 % |

Fine-tuning for phone photos costs accuracy on manuscripts: the network learned to drop wide strokes, which is what manuscript text looks like.

## Files

- [classic/](classic/): saved scores of the classical run (`summary.json`), its pipeline diagram and two example pictures.
- [learned/](learned/README.md): scores, examples and failure cases of the learned run.
- `example-sheet04.jpg`, `example-sheet08.jpg`: the before/after pictures used in the main README.

## Notes

- Development results: labels are provisional, photos of one sheet are correlated, the classical settings were tuned on sheet 8 and the learned model was picked on sheets 4 and 8.
- The Rowley-Brooke row is our implementation on the same alignment as the protected method, not the authors' software.
- `uv run main.py bleed --classic` reproduces the classical total at 26.6 % on the same 28 photos (December 5), and skips sheet 5.
- The classical scores are from the November 20 run; the raw-photo scores were reproduced exactly in the December run of the learned method.
