# Shadow removal (SCRIBE, artifact 2)

Two shadow removers in front of a fixed TrOCR reader: **classical**, Bako et al. (ACCV 2016) with our Mod 1 (block
size = 1.5 × measured stroke width) and Mod 2 (paper colour re-estimated on each side of the shadow edge), and
**learned**, BEDSR-Net (CVPR 2020) fine-tuned on synthetic shadows over handwriting fonts, applied as a lighting gain
to the full-resolution photo ("ratio mode").

| TrOCR CER (%) | clean scan | photo | classical | learned |
|---|---:|---:|---:|---:|
| our 30 photos, oracle line boxes | 0.44 | 1.55 | 0.59 | 0.49 |
| our 30 photos, end to end | 0.28 | 1.24 | 0.72 | 0.61 |
| Kligler et al. test split (28 photos) | 12.3 | 19.6 | 13.3 | 13.5 |

## Reproduce

```bash
uv run --group shadow --with jupyter jupyter lab shadow/reproduce.ipynb
```

[`reproduce.ipynb`](reproduce.ipynb) rebuilds Tables 4 and 5, the synthetic-page PSNR, the paired tests, k = 1.5 and
Figs. 1–3 from the saved results in about a minute (CPU, no downloads), and checks every number against the report.
The saved results (per photo and per line) are all in [`results.json`](results.json); the notebook unpacks them into
`results/` and `learned/results/` (`python shadow/pack_results.py unpack|pack`).
Flags in its first cell re-run the classical pipeline (~1.5 h, laptop), BEDSR-Net inference and fine-tuning (GPU)
and the Kligler run. Without uv: `pip install -r shadow/environment.txt` (GPU notes inside).

## Downloads (not in git, SHA-256 pinned)

```bash
bash shadow/download.sh bedsr kligler ftdata
```

`bedsr`: BEDSR-Net code (IsHYuhi's unofficial port) + published weights. `kligler`: Kligler test split.
`ftdata`: 27 OFL handwriting fonts + Jung shadow pairs, for fine-tuning. Our fine-tuned weights (117 MB) are not
hosted, since the published weights they start from carry no licence: ask the team or retrain
(`learned/ft_run_all.sh`), then put them in `learned/weights/`. Our own data is in git.

## Use

```python
from shadow.removers import ClassicShadowRemover, LearnedShadowRemover
clean = ClassicShadowRemover().filter(photo)   # uint8 RGB (H, W, 3) -> same shape, ~4 s on a laptop
```

## Folder

```
removers.py        the two removers (the team's ArtifactRemover interface)
reproduce.ipynb    rebuilds and checks every shadow number in the report
download.sh        downloads; environment.txt: pip requirements
inputs/sheetNN/    10 scans + transcriptions + line boxes, 3 shadow photos each (aligned); make_boxes.py made them
classic/           Bako + Mod 1 + Mod 2 (deshadow.py), metrics (eval_shadow.py), all stages (experiments.py)
learned/           BEDSR-Net inference, fine-tuning, scoring, Kligler (see learned/README.md)
results.json       every saved result (28 CSV/JSON tables); pack_results.py unpacks it into results/, learned/results/
report/            make_figures.py -> figures/fig1-4 of the report
```
