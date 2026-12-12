#!/usr/bin/env bash
# One shot on the GPU machine (run inside tmux, ~10 min): Kligler test split (28 handwritten pages with a hand
# shadow) -> BEDSR-Net pretrained, fine-tuned ft1, and ft1 ratio, long side 2048 -> PSNR/SSIM against the
# shadow-free targets -> one results tarball.
#   bash kligler_run_all.sh          # writes outputs/bedsr_kligler_results.tar.gz (to copy the results off a GPU machine)
# FT_WEIGHTS=DIR   ft1 weights folder (default: outputs/bedsr_ft/ft1/weights, then weights/ next to this script)
# KEEP_ALL=1       put all 84 restored images in the tarball (~430 MB) instead of one example per document
# DEVICE=cpu LIMIT=2   dry run on the first 2 images without a GPU
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
NAME=kligler
DEVICE="${DEVICE:-cuda}"
LIMIT="${LIMIT:-}"
START=$(date +%s)

if [[ "$(basename "$HERE")" == learned && -d "$HERE/../inputs" ]]; then BASE="$(cd "$HERE/.." && pwd)"; else BASE="$HERE"; fi
OUT="$BASE/outputs"
RUN="$OUT/bedsr/$NAME"
LOG="$OUT/bedsr/${NAME}_run_all.log"
TARBALL="$OUT/bedsr_${NAME}_results.tar.gz"   # outputs/ is git-ignored
mkdir -p "$RUN"
exec > >(tee -a "$LOG") 2>&1
die() { echo "ERROR: $*"; exit 1; }

echo "== start $(date '+%F %T')  base=$BASE  device=$DEVICE${LIMIT:+  limit=$LIMIT}"
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  for v in "${VENV:-}" "$BASE/.venv" "$BASE/../.venv"; do
    if [[ -n "$v" && -f "$v/bin/activate" ]]; then source "$v/bin/activate"; break; fi
  done
fi
python -c "import sys, torch, numpy, scipy, PIL; print('python', sys.executable); print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
  || die "no Python env with torch/numpy/scipy/Pillow found (activate one, or set VENV=/path/to/.venv)"
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv || echo "(nvidia-smi not available)"

echo "== $(date '+%T') model + data"
bash "$HERE/setup_bedsr.sh"
bash "$HERE/kligler_get_data.sh"
W="${FT_WEIGHTS:-}"
if [[ -z "$W" ]]; then
  for c in "$OUT/bedsr_ft/ft1/weights" "$HERE/weights"; do
    if [[ -f "$c/manifest.json" ]]; then W="$c"; break; fi
  done
fi
[[ -n "$W" && -f "$W/manifest.json" ]] || die "ft1 weights not found: set FT_WEIGHTS to the folder with benet.pt, g_srnet.pt, manifest.json"
echo "ft1 weights: $W"

echo "== $(date '+%T') BEDSR-Net on the 28 test images"
args=( --name "$NAME" --inputs "$BASE/third_party/kligler/test/input" --pattern '[A-Za-z0-9_]+\.jpg'
       --size long2048 --device "$DEVICE" )
if [[ -n "$LIMIT" ]]; then args+=( --limit "$LIMIT" ); fi
python -I "$HERE/run_bedsr.py" "${args[@]}" --tag pre
python -I "$HERE/run_bedsr.py" "${args[@]}" --tag ft1 --weights "$W"
python -I "$HERE/run_bedsr.py" "${args[@]}" --tag ft1 --weights "$W" --mode ratio

echo "== $(date '+%T') scoring against the targets"
python -I "$HERE/kligler_score.py" --run "$NAME" ${LIMIT:+--limit "$LIMIT"}

echo "== $(date '+%T') packing $TARBALL"
cd "$OUT"
items=( "bedsr/${NAME}_run_all.log" )
for f in "bedsr/$NAME"/*.csv "bedsr/$NAME"/*.json; do if [[ -e "$f" ]]; then items+=( "$f" ); fi; done
if [[ -n "${KEEP_ALL:-}" ]]; then
  items+=( "bedsr/$NAME/restored" )
else
  for f in "bedsr/$NAME"/{restored,attention}/*/natiCHW0[123]_01.png; do if [[ -e "$f" ]]; then items+=( "$f" ); fi; done
fi
tar -czf "$TARBALL" "${items[@]}"
cd "$HERE"
echo "== done $(date '+%F %T') ($(( $(date +%s) - START )) s): $TARBALL ($(du -h "$TARBALL" | cut -f1)) <- send this file"
