#!/usr/bin/env bash
# Download BEDSR-Net's model code (4 files of IsHYuhi's port, commit e9a90a8) and pretrained weights
# (pretrained.zip from the repo's Google Drive link), each checked against a pinned SHA-256.
# Nothing downloaded is executed. Files already present with the right hash are kept.
#   bash setup_bedsr.sh            # download + verify
#   bash setup_bedsr.sh --verify   # verify only, no network
# Target: third_party/bedsr next to this script (flat folder) or shadow/third_party/bedsr (repo); BEDSR_DIR overrides.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "$HERE")" == learned && -d "$HERE/../inputs" ]]; then BASE="$(cd "$HERE/.." && pwd)"; else BASE="$HERE"; fi
DEST="${BEDSR_DIR:-$BASE/third_party/bedsr}"
VERIFY_ONLY=0
[[ "${1:-}" == "--verify" ]] && VERIFY_ONLY=1

COMMIT=e9a90a87f84beae271809aa4557a3331f6a227ac
RAW="https://raw.githubusercontent.com/IsHYuhi/BEDSR-Net_A_Deep_Shadow_Removal_Network_from_a_Single_Document_Image/$COMMIT/libs/models"
GDRIVE="https://drive.usercontent.google.com/download?id=1h56mAFboYwsUsSFCSM34HNekJFMtU1dg&export=download&confirm=t"

ZIP_SHA=3f1803bd07ec017b816158057af76ca77e81531ac6882cb6bbaf78d3a1999b68
CODE_FILES=(__init__.py models.py cam.py fix_weight_dict.py)
CODE_SHAS=(
  ee0d79689faea547f0b5af5c5f00533cf79595905d06ec305c11a9bc3d9cb725
  cadfac56e3e7aba230a4e3980ecbd0da626599cbe61e7316ba3b40cca9fb5441
  3ff9c2c9c468ecdd61453c1227b6a9cead21d536773010b681f0274b322f830f
  3702bd4dcb1702c06bd23064721ef0c9434b4b026cc765021322cb8a641f9043
)
WEIGHT_FILES=(pretrained_benet.prm pretrained_g_srnet.prm pretrained_d_srnet.prm)
WEIGHT_SHAS=(
  d6376410bec3e622cd252e57193cf91b6e0b6afac6691acdc04066b059f8a273
  371cb61800f89e29f65749da12189fc7502558543efc1020caccc4a6c58a39ed
  716a0a4c170ac32bcd9b3b9e7db358e5c186176e98507b05742a1e4dbf40cb00
)

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
ok() { [[ -f "$1" && "$(sha256 "$1")" == "$2" ]]; }
die() { echo "ERROR: $*" >&2; exit 1; }

CODE_DIR="$DEST/repo/libs/models"
mkdir -p "$CODE_DIR" "$DEST/download" "$DEST/weights"

for i in "${!CODE_FILES[@]}"; do
  f="${CODE_FILES[$i]}"; want="${CODE_SHAS[$i]}"; path="$CODE_DIR/$f"
  if ok "$path" "$want"; then echo "ok    code    $f"; continue; fi
  (( VERIFY_ONLY )) && die "$path missing or hash mismatch"
  curl -fsSL -o "$path.part" "$RAW/$f" || die "download failed: $RAW/$f"
  ok "$path.part" "$want" || { rm -f "$path.part"; die "hash mismatch for $f (upstream changed?)"; }
  mv "$path.part" "$path"; echo "got   code    $f"
done

need_zip=0
for i in "${!WEIGHT_FILES[@]}"; do
  ok "$DEST/weights/${WEIGHT_FILES[$i]}" "${WEIGHT_SHAS[$i]}" || need_zip=1
done
if (( need_zip )); then
  (( VERIFY_ONLY )) && die "weights missing or hash mismatch in $DEST/weights"
  ZIP="$DEST/download/pretrained.zip"
  if ! ok "$ZIP" "$ZIP_SHA"; then
    echo "downloading pretrained.zip (~120 MB) from Google Drive ..."
    curl -fSL --retry 3 -o "$ZIP.part" "$GDRIVE" || die "Google Drive download failed"
    if ! ok "$ZIP.part" "$ZIP_SHA"; then
      head -c 300 "$ZIP.part" | tr -d '\0' >&2; echo >&2
      rm -f "$ZIP.part"
      die "pretrained.zip hash mismatch (Drive may have returned an HTML page; see above). \
Copy shadow/third_party/bedsr/weights/*.prm over from your laptop instead, then run with --verify."
    fi
    mv "$ZIP.part" "$ZIP"
  fi
  # unzip the 3 .prm files with Python (no `unzip` needed): $PYTHON, the active venv, a .venv here or above
  PY=python3
  for c in "${PYTHON:-}" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "$BASE/.venv/bin/python" "$BASE/../.venv/bin/python"; do
    if [[ -n "$c" && -x "$c" ]]; then PY="$c"; break; fi
  done
  "$PY" -I - "$ZIP" "$DEST/weights" <<'EOF'
import sys, zipfile, pathlib
zp, out = sys.argv[1], pathlib.Path(sys.argv[2])
with zipfile.ZipFile(zp) as z:
    for n in z.namelist():
        if n.startswith("pretrained/") and n.endswith(".prm") and "/" not in n[len("pretrained/"):]:
            (out / pathlib.Path(n).name).write_bytes(z.read(n))
EOF
fi
for i in "${!WEIGHT_FILES[@]}"; do
  f="${WEIGHT_FILES[$i]}"
  ok "$DEST/weights/$f" "${WEIGHT_SHAS[$i]}" || die "hash mismatch for weights/$f"
  echo "ok    weights $f"
done
(( need_zip )) && rm -f "$DEST/download/pretrained.zip"
echo "BEDSR-Net code + weights verified in $DEST"
