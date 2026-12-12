#!/usr/bin/env bash
# Fine-tuning data, pinned and SHA-256 checked:
#   27 OFL handwriting fonts from github.com/google/fonts at commit 29b4ec6
#   the Jung shadow / shadow-free pairs (57 train + 10 val) from the Google Drive link in IsHYuhi's README
# Into third_party/ftdata/ next to this script, or shadow/third_party/ftdata/ in the repo. --verify: no downloads.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "$HERE")" == learned && -d "$HERE/../inputs" ]]; then BASE="$(cd "$HERE/.." && pwd)"; else BASE="$HERE"; fi
DEST="$BASE/third_party/ftdata"
VERIFY_ONLY=0; [[ "${1:-}" == "--verify" ]] && VERIFY_ONLY=1
FONTS_COMMIT=29b4ec6df2522a8aee279414b78a07910b065874
JUNG_URL="https://drive.usercontent.google.com/download?id=192dqE4K6zuxD0tNre9UHDwu4YB4uxSnG&export=download&confirm=t"
JUNG_SHA=f184d649c595978a2fdd1a76a2b6cb791cf0e467ef80c3d7210fea93a7034950

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}
ok() { [[ -f "$1" && "$(sha256 "$1")" == "$2" ]]; }
die() { echo "ERROR: $*" >&2; exit 1; }
mkdir -p "$DEST/fonts" "$DEST/download" "$DEST/jung"

# fonts: <google/fonts ofl dir> <file> <sha256>
n=0
while read -r dir file want; do
  [[ -z "$dir" ]] && continue
  path="$DEST/fonts/$file"
  if ok "$path" "$want"; then n=$((n + 1)); continue; fi
  (( VERIFY_ONLY )) && die "$path missing or hash mismatch"
  url="https://raw.githubusercontent.com/google/fonts/$FONTS_COMMIT/ofl/$dir/${file//[/%5B}"
  url="${url//]/%5D}"
  curl -fsSL --retry 3 -o "$path.part" "$url" || die "download failed: $url"
  ok "$path.part" "$want" || { rm -f "$path.part"; die "hash mismatch for $file"; }
  mv "$path.part" "$path"; n=$((n + 1))
done <<'EOF'
annieuseyourtelescope AnnieUseYourTelescope-Regular.ttf 221b54062adb0df36d4b8f0d2f98aef4f827fc34b974cae2ce232a5e233149b9
architectsdaughter ArchitectsDaughter-Regular.ttf 6159718a08898e34bc1cb7354086141a5f9a70b73e54dbec27ead0d59a697359
caveat Caveat[wght].ttf 0bdb6b660482d31531b3945849fba5916b3ef8695da7024a9e6b9ee3c4157988
coveredbyyourgrace CoveredByYourGrace.ttf 8a7e5687a4f9aad95243eb28cdc624009a335e0de5175113bc5f1348a4d67fd7
delius Delius-Regular.ttf c0fd66626926b637d64eb13de013b3318dbd72cdf92c33e41a29a03828bab6f6
gloriahallelujah GloriaHallelujah.ttf eb59f2762ce8785a292bebb2af3b3e6aa21454913d791f5f25441d1d57ead9fc
gochihand GochiHand-Regular.ttf c46b029ab4846b2935e301af0b2cf85a1d74d2858e6a33636a3e64cf3cc4696b
handlee Handlee-Regular.ttf 7b99c0f291b5d52e06c66498a1d0dd6dff45a32e32d13be089c60d2d8dc00445
indieflower IndieFlower-Regular.ttf ccc94b22b156e9c5dfe50fd051f01b097600b252c24473e624bb43a143140a94
itim Itim-Regular.ttf 9164d7eb92ca717b53b07193e3445c96782222d24215151b8d2851b576b17645
kalam Kalam-Light.ttf 2b8f2c0208d397a1823688783da3317d6af18ea007a9a1b56ddb17e27820507e
kalam Kalam-Regular.ttf 57cecb63d4608019371954274ae1d8c397764debd5b19d4a33c1efa4dc923c0b
kristi Kristi-Regular.ttf 6725b7a28d9bd8761e2834a6ab380babe073678c6f42017fe576116b9d6fd2a0
lovedbytheking LovedbytheKing.ttf 1d2fce705c902a0c47264992e698ce76336013458f0612cc68917025ca6fcfb3
mali Mali-Regular.ttf e3212f0f9be130743d32a4f174b7d79628daa5db0d72ca4c63c799ae465597bb
nanumpenscript NanumPenScript-Regular.ttf 6f0d1ab29c7894010dc88831fb7a0a51edb79136e450344183de5b1a8b52bd43
neucha Neucha.ttf 7927bd6ce090fa032857dcbc3ad0e8b765c462d0a72a8779068132496b4e087d
nothingyoucoulddo NothingYouCouldDo.ttf 1daf8cf79076bf59c5a9117b5efd6ecea35e57a05ef127fe4f95b072b8a5245d
overtherainbow OvertheRainbow.ttf 62a232ccaa3f1a0b575947a88d1355c5e4c55f5e0ce65307ab91ea958915c3d3
patrickhand PatrickHand-Regular.ttf 0f173b3e6cb6d1af25babf7f0057c5ac4ee11f9992b0469bb817e967ef4ad0fc
reeniebeanie ReenieBeanie.ttf 0ea608aa325bf9e11c9590cc0b63dcf7cd215e270784f1ebbe6fad4927b31ff8
shadowsintolight ShadowsIntoLight.ttf 1347863151acdc00fa281daaba1a3543dbce5870b55f9cf7479a15bb84007681
shortstack ShortStack-Regular.ttf 9f0e16e8683b2dce66edd7c3340362b554326739fbac594cabc1e9442cf5e8cc
sueellenfrancisco SueEllenFrancisco-Regular.ttf d6d72e046e8e92f659eacfb7457cf7e1f2142c112c3d8c43c0b5a3904a5c8621
thegirlnextdoor TheGirlNextDoor.ttf 35329e71258e48398643f1f94175aa0c9a8d18bd179918d9ac4f3d497b6557a1
waitingforthesunrise WaitingfortheSunrise.ttf ac74e70390f5b1be6927c1e079bd6143821a362550b264c5eb7edde34f0899f4
zeyada Zeyada.ttf 09f23d0d78b6e166ddb8480793bb550ab4c2aaf6602eda47a394fee93d2a9667
EOF
[[ $n -eq 27 ]] || die "expected 27 fonts, verified $n"
echo "ok    fonts ($n, OFL, google/fonts@${FONTS_COMMIT:0:7})"

JDIR="$DEST/jung/dataset/Jung"
count() { find "$JDIR/$1" -name '*.jpg' 2>/dev/null | wc -l | tr -d ' '; }
if [[ "$(count train/img)" == 57 && "$(count train/gt)" == 57 && "$(count val/img)" == 10 && "$(count val/gt)" == 10 ]]; then
  echo "ok    Jung pairs (57 train + 10 val)"
else
  (( VERIFY_ONLY )) && die "Jung pairs missing under $JDIR"
  ZIP="$DEST/download/jung_dataset.zip"
  if ! ok "$ZIP" "$JUNG_SHA"; then
    echo "downloading Jung dataset (~38 MB) from Google Drive ..."
    curl -fSL --retry 3 -o "$ZIP.part" "$JUNG_URL" || die "Google Drive download failed"
    ok "$ZIP.part" "$JUNG_SHA" || { rm -f "$ZIP.part"; die "Jung zip hash mismatch (Drive may have sent an HTML page)"; }
    mv "$ZIP.part" "$ZIP"
  fi
  PY=python3
  for c in "${PYTHON:-}" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "$BASE/.venv/bin/python" "$BASE/../.venv/bin/python"; do
    if [[ -n "$c" && -x "$c" ]]; then PY="$c"; break; fi
  done
  # extract only train/val img and gt jpgs (strict name pattern, so no '..' paths)
  "$PY" -I - "$ZIP" "$DEST/jung" <<'PYEOF'
import re, sys, zipfile, pathlib
zp, out = sys.argv[1], pathlib.Path(sys.argv[2])
pat = re.compile(r"dataset/Jung/(train|val)/(img|gt)/[A-Za-z0-9_]+\.jpg")
with zipfile.ZipFile(zp) as z:
    for n in z.namelist():
        if pat.fullmatch(n):
            p = out / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(n))
PYEOF
  [[ "$(count train/img)" == 57 && "$(count val/gt)" == 10 ]] || die "Jung extraction incomplete"
  echo "got   Jung pairs (57 train + 10 val)"
fi
echo "fine-tuning data ready in $DEST"
