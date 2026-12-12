# Learned branch: BEDSR-Net, fine-tuned

**Model.** BEDSR-Net (Lin, Chen, Chuang, CVPR 2020). No official code exists; we use IsHYuhi's unofficial PyTorch
port at commit `e9a90a8` and its published weights (trained on 57 Jung et al. pairs of printed documents).
`../download.sh bedsr` fetches the 4 model files and `pretrained.zip`, each SHA-256 checked, into
`../third_party/bedsr/`. The port has no licence file, so neither its code nor weights (nor our fine-tuned weights,
which start from them) are redistributed here. Only the model-definition files are imported, by path; weights load
with `weights_only=True`.

**Fine-tuning** (`ft_run_all.sh ft1`, ~1 h on one A40): text in 27 OFL handwriting fonts (3 held out) under shadows
synthesised on the GPU for every batch, plus 6 real Jung pairs per 32-crop batch, at the stroke width our photos have
at 2048×1536. BE-Net first (L1 on the paper colour, 3,000 iterations), then SR-Net with BE-Net frozen (L1,
20,000 iterations); the checkpoint is chosen by PSNR on synthetic validation pages (iteration 5,000). Weights go to
`../outputs/bedsr_ft/ft1/weights/`; `LearnedShadowRemover` reads them from `weights/` here and checks their hashes
against `manifest.json`.

| file | what |
|---|---|
| `run_bedsr.py` | inference on photos at 2048×1536 (or `full`, `long2048`), direct or ratio mode; used by `LearnedShadowRemover` |
| `ft_data.py`, `ft_train.py` | training data synthesis and fine-tuning (resumable; `--selftest` runs on a CPU) |
| `ft_run_all.sh` | GPU one-shot: downloads, fine-tuning, the 30 photos in 3 conditions |
| `score_bedsr.py` | scores outputs on our photos with the classical metrics (H, ρ, TrOCR oracle and end to end) |
| `synth_bedsr.py` | the classical branch's synthetic pages through the network (PSNR, SSIM) |
| `kligler_run_all.sh`, `kligler_score.py` | Kligler test split: network (GPU), classical outputs and PSNR/SSIM (`--classic`) |
| `kligler_cer/` | our typed text and line boxes for the 3 Kligler pages (`make_refs.py`), TrOCR CER (`kligler_cer.py`) |
| `setup_bedsr.sh`, `ft_get_data.sh`, `kligler_get_data.sh` | the downloads behind `../download.sh` |
| `results/ft1/`, `results/v1/` | our 30 photos: fine-tuned and published @2048 (ft1), published at full resolution (v1, Fig. 4 only) |
| `results/kligler/`, `results/kligler_cer/` | Kligler per-photo PSNR/SSIM and per-line TrOCR results |

The `results/` folders are not in git: they are unpacked from `../results.json` (`python shadow/pack_results.py unpack`).

Commands for each step are in `../reproduce.ipynb` (sections 11–13).
