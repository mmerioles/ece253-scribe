#!/usr/bin/env bash
# Kligler et al. (CVPR 2018) shadow dataset, test split only: 28 handwritten-page photos with a hand shadow,
# each with its shadow-free target and shadow mask. Kaggle mirror xuhangc/kliglers-dataset, version 3 (MIT),
# downloaded without a Kaggle account and SHA-256 checked. None of our models trained on it.
# Into third_party/kligler/ next to this script, or shadow/third_party/kligler/ in the repo. --verify: no downloads.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "$HERE")" == learned && -d "$HERE/../inputs" ]]; then BASE="$(cd "$HERE/.." && pwd)"; else BASE="$HERE"; fi
DEST="$BASE/third_party/kligler"
VERIFY_ONLY=0; [[ "${1:-}" == "--verify" ]] && VERIFY_ONLY=1
URL="https://www.kaggle.com/api/v1/datasets/download/xuhangc/kliglers-dataset?datasetVersionNumber=3"
ZIP="$DEST/download/kliglers-dataset-v3.zip"
ZIP_SHA=3c24264225b43bb3cd7d089ff6fbd9d90a6fa932e4418aac1e7f9c4ebc2cbbec

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
ok() { [[ -f "$1" && "$(sha256 "$1")" == "$2" ]]; }
die() { echo "ERROR: $*" >&2; exit 1; }
count() { find "$DEST/test/$1" -name '*.jpg' 2>/dev/null | wc -l | tr -d ' '; }
mkdir -p "$DEST/download"

if [[ "$(count input)" == 28 && "$(count target)" == 28 && "$(count mask)" == 28 ]]; then
  echo "have  Kligler test split (28 pairs) in $DEST/test"
  exit 0
fi
(( VERIFY_ONLY )) && die "Kligler test split missing in $DEST/test"
if ! ok "$ZIP" "$ZIP_SHA"; then
  echo "downloading Kligler dataset (255 MB) from Kaggle ..."
  curl -fSL --retry 3 -o "$ZIP.part" "$URL" || { rm -f "$ZIP.part"; die "Kaggle refused the download from this machine.
  Download it on another machine and copy $DEST/test/{input,target,mask}/ here, then re-run."; }
  ok "$ZIP.part" "$ZIP_SHA" || { rm -f "$ZIP.part"; die "Kligler zip hash mismatch (the Kaggle dataset may have changed)"; }
  mv "$ZIP.part" "$ZIP"
fi
PY=python3
for c in "${PYTHON:-}" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "$BASE/.venv/bin/python" "$BASE/../.venv/bin/python"; do
  if [[ -n "$c" && -x "$c" ]]; then PY="$c"; break; fi
done
# only test-split jpgs with plain names, so nothing can land outside $DEST
"$PY" -I - "$ZIP" "$DEST" <<'PYEOF'
import re, sys, zipfile, pathlib
zp, out = sys.argv[1], pathlib.Path(sys.argv[2])
pat = re.compile(r"Kligler/(test)/(input|target|mask)/([A-Za-z0-9_]+\.jpg)")
with zipfile.ZipFile(zp) as z:
    for n in z.namelist():
        m = pat.fullmatch(n)
        if m:
            p = out / m[1] / m[2] / m[3]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(n))
PYEOF
[[ "$(count input)" == 28 && "$(count target)" == 28 && "$(count mask)" == 28 ]] || die "Kligler extraction incomplete"
echo "got   Kligler test split (28 pairs) in $DEST/test"
