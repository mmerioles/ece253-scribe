#!/usr/bin/env bash
# One shot for the fine-tuning run on the GPU machine (run inside tmux): model + data check, example
# training pairs, GPU self-test, fine-tune (resumable), 30 photos x 3 conditions, one results tarball.
#   bash ft_run_all.sh [name]                      # default: ft1
#   TRAIN_ARGS="--gan 0.01" bash ft_run_all.sh     # extra ft_train.py options
# Conditions in outputs/bedsr/<name>/restored/: bedsr_pre_2048x1536 (pretrained, control),
# bedsr_<name>_2048x1536 (fine-tuned), bedsr_<name>_2048x1536_ratio (gain applied to the full-res photo).
# Writes outputs/bedsr_<name>_results.tar.gz (to copy the results off a GPU machine).
# TOTAL_HOURS (default 5.5) is the whole budget; training gets what is left after ~35 min for inference
# and packing. Re-running resumes training and skips finished photos.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
NAME="${1:-ft1}"
TOTAL_HOURS="${TOTAL_HOURS:-5.5}"
DEVICE="${DEVICE:-cuda}"           # DEVICE=cpu only for a dry run of this script
# shellcheck disable=SC2206
TARGS=( ${TRAIN_ARGS:-} )
START=$(date +%s)

if [[ "$(basename "$HERE")" == learned && -d "$HERE/../inputs" ]]; then BASE="$(cd "$HERE/.." && pwd)"; else BASE="$HERE"; fi
OUT="$BASE/outputs"
LOG="$OUT/bedsr/${NAME}_run_all.log"
TARBALL="$OUT/bedsr_${NAME}_results.tar.gz"   # outputs/ is git-ignored
FT="$OUT/bedsr_ft/$NAME"
mkdir -p "$OUT/bedsr" "$FT"
exec > >(tee -a "$LOG") 2>&1

echo "== start $(date '+%F %T')  name=$NAME  budget=${TOTAL_HOURS} h  base=$BASE"
if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  for v in "${VENV:-}" "$BASE/.venv" "$BASE/../.venv"; do
    if [[ -n "$v" && -f "$v/bin/activate" ]]; then source "$v/bin/activate"; break; fi
  done
fi
python -c "import sys, torch, numpy, PIL; print('python', sys.executable); print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_arch_list())" \
  || { echo "ERROR: no Python env with torch/numpy/Pillow found (activate one, or set VENV=/path/to/.venv)"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv || echo "(nvidia-smi not available)"
df -h "$BASE" | tail -1 | awk '{print "free disk here: " $4 " (need ~5 GB: checkpoints ~0.6 GB, results ~1.5 GB, tarball ~1.6 GB)"}'

echo "== $(date '+%T') model + data"
bash "$HERE/setup_bedsr.sh"
bash "$HERE/ft_get_data.sh"

echo "== $(date '+%T') example training pairs + GPU self-test"
python -I "$HERE/ft_train.py" --name "$NAME" --preview 24 --device "$DEVICE"
python -I "$HERE/ft_train.py" --name "${NAME}_selftest" --selftest --device "$DEVICE" ${TARGS[@]+"${TARGS[@]}"}

ELAPSED_H=$(awk -v s="$START" -v n="$(date +%s)" 'BEGIN{printf "%.3f", (n - s) / 3600}')
TRAIN_H=$(awk -v t="$TOTAL_HOURS" -v e="$ELAPSED_H" 'BEGIN{h = t - e - 0.6; if (h < 0.25) h = 0.25; printf "%.2f", h}')
echo "== $(date '+%T') fine-tuning (up to ${TRAIN_H} h)"
python -I "$HERE/ft_train.py" --name "$NAME" --max-hours "$TRAIN_H" --device "$DEVICE" ${TARGS[@]+"${TARGS[@]}"}

echo "== $(date '+%T') photos"
W="$FT/weights"
python -I "$HERE/run_bedsr.py" --name "$NAME" --size 2048x1536 --tag pre --device "$DEVICE"
python -I "$HERE/run_bedsr.py" --name "$NAME" --size 2048x1536 --tag "$NAME" --weights "$W" --device "$DEVICE"
python -I "$HERE/run_bedsr.py" --name "$NAME" --size 2048x1536 --tag "$NAME" --weights "$W" --mode ratio --device "$DEVICE"

echo "== $(date '+%T') packing $TARBALL"
cd "$OUT"
items=( "bedsr/$NAME" "bedsr/${NAME}_run_all.log" "bedsr_ft/$NAME/weights" )
for f in args.json log_a.csv log_b.csv val_b.csv preview_pairs.png preview_page.png; do
  if [[ -e "bedsr_ft/$NAME/$f" ]]; then items+=( "bedsr_ft/$NAME/$f" ); fi
done
for f in bedsr_ft/"$NAME"/val_it*.png; do if [[ -e "$f" ]]; then items+=( "$f" ); fi; done
tar -czf "$TARBALL" "${items[@]}"
cd "$HERE"
echo "== done $(date '+%F %T') ($(awk -v s="$START" -v n="$(date +%s)" 'BEGIN{printf "%.2f", (n - s) / 3600}') h): $TARBALL ($(du -h "$TARBALL" | cut -f1)) <- send this file"
