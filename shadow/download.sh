#!/usr/bin/env bash
# Everything the shadow branch uses that is not in git, each file checked against a pinned SHA-256.
# Downloads land in shadow/third_party/ (git-ignored); files already there with the right hash are kept.
#   bash shadow/download.sh                 # bedsr + kligler
#   bash shadow/download.sh bedsr           # BEDSR-Net code (IsHYuhi's port, commit e9a90a8) + published weights, 120 MB
#   bash shadow/download.sh kligler         # Kligler et al. test split (Kaggle mirror, 255 MB zip)
#   bash shadow/download.sh ftdata          # fine-tuning data: 27 OFL handwriting fonts + Jung shadow pairs
#   bash shadow/download.sh --verify ...    # check what is there, no network
# Our fine-tuned weights (learned/weights/: benet.pt, g_srnet.pt, manifest.json; 117 MB) are not hosted:
# they start from the published BEDSR-Net weights, which have no licence. Get them from the team or retrain
# (learned/ft_run_all.sh). Our own data (10 scans, their text, 30 photos) is in git under inputs/.
set -euo pipefail
L="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/learned"
VERIFY=()
if [[ "${1:-}" == "--verify" ]]; then VERIFY=(--verify); shift; fi
[[ $# -gt 0 ]] || set -- bedsr kligler
for what in "$@"; do
  case "$what" in
    bedsr)   bash "$L/setup_bedsr.sh" ${VERIFY[@]+"${VERIFY[@]}"} ;;
    kligler) bash "$L/kligler_get_data.sh" ${VERIFY[@]+"${VERIFY[@]}"} ;;
    ftdata)  bash "$L/ft_get_data.sh" ${VERIFY[@]+"${VERIFY[@]}"} ;;
    *) echo "unknown: $what (use bedsr, kligler, ftdata)" >&2; exit 1 ;;
  esac
done
if [[ ! -f "$L/weights/manifest.json" ]]; then
  echo "note: fine-tuned weights missing in $L/weights/ (needed by LearnedShadowRemover; not hosted, see README.md)"
fi
