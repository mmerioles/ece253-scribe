# Learned branch results

Summary tables are in [../README.md](../README.md). This folder holds the numbers behind them (`summary.json`) and example pictures.

## What works

Sheet 1: the authors' weights keep the bleed and the grid; the fine-tuned model keeps only the front writing.

![Sheet 1](sheet01.jpg)

## What fails

**Faint pencil under dark bleed** (sheet 2, 75 % CER; sheet 8, 47 %). Bleed is removed, but the pencil it covered comes out broken.

![Sheet 2](sheet02-faint-pencil.jpg)

**Bold front writing** (sheet 5, 46 % CER against 8 % for the raw photo). The network learned that wide strokes are bleed, so it erases parts of bold letters.

![Sheet 5](sheet05-bold-writing.jpg)

## Numbers

| Group | Photos | Raw | Authors' weights | Fine-tuned |
| --- | ---: | ---: | ---: | ---: |
| Main set (sheets 1-4, 6-10) | 28 | 98.7 % | 91.9 % | **28.3 %** |
| Main set without development sheets 4 and 8 | 22 | 98.2 % | 91.8 % | **28.8 %** |
| Sheet 5 | 3 | **7.7 %** | 44.8 % | 45.7 % |
| All | 31 | 89.9 % | 87.3 % | **30.0 %** |

Binarizing one photo at 3000 px takes about 4 to 10 seconds on an Apple M6 GPU.

How the model was built and chosen: [../../learned/README.md](../../learned/README.md).
