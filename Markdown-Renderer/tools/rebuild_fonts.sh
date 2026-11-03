#!/usr/bin/env bash
# Rebuild the 7 baked font assets from pinned, license-audited sources.
# Host tooling only: curl, tar, make, g++, pkg-config and FreeType.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d /tmp/t64-md-fonts.XXXXXXXX)"
trap 'rm -rf "$TMP"' EXIT
MCUFONT_REV=24de5e56389e38eb60a0e6cd31d639d4028129bf
DOMPDF_REV=c41f2f4871f130386118575564f95cd12a7c6aae
GOOGLE_FONTS_REV=2fe1e8c6b137fb13041a7cfca6fdcd8a910ea4dc
mkdir -p "$TMP/encoder"
curl -fsSL "https://codeload.github.com/mcufont/mcufont/tar.gz/$MCUFONT_REV" -o "$TMP/mcufont.tar.gz"
tar -xzf "$TMP/mcufont.tar.gz" --strip-components=1 -C "$TMP/encoder"
make -C "$TMP/encoder/encoder" mcufont -j2
ENCODER="$TMP/encoder/encoder/mcufont"
cp "$TMP/encoder/fonts/DejaVuSans.ttf" "$TMP/t64_body25.ttf"
cp "$TMP/encoder/fonts/DejaVuSans.ttf" "$TMP/t64_ui19.ttf"
cp "$TMP/encoder/fonts/DejaVuSerif.ttf" "$TMP/t64_title48.ttf"
cp "$TMP/encoder/fonts/DejaVuSerif.ttf" "$TMP/t64_heading34.ttf"
curl -fsSL "https://raw.githubusercontent.com/google/fonts/$GOOGLE_FONTS_REV/ofl/ibmplexmono/IBMPlexMono-Regular.ttf" -o "$TMP/t64_mono23.ttf"
curl -fsSL "https://raw.githubusercontent.com/dompdf/dompdf/$DOMPDF_REV/lib/fonts/DejaVuSans-Bold.ttf" -o "$TMP/t64_bold25.ttf"
curl -fsSL "https://raw.githubusercontent.com/dompdf/dompdf/$DOMPDF_REV/lib/fonts/DejaVuSans-Oblique.ttf" -o "$TMP/t64_italic25.ttf"
verify() {
  local actual
  actual="$(shasum -a 256 "$1" | cut -d' ' -f1)"
  if [[ "$actual" != "$2" ]]; then echo "SHA mismatch: $1" >&2; exit 1; fi
}
verify "$TMP/t64_body25.ttf"     4a2438171a9144a2c698a36a64b10116c4c9db9112cd12361296f9eb0bd8cbed
verify "$TMP/t64_ui19.ttf"       4a2438171a9144a2c698a36a64b10116c4c9db9112cd12361296f9eb0bd8cbed
verify "$TMP/t64_title48.ttf"    28eba95d150f40d19276a88c1214c77034eac10365bf38e71d90a60d70905cec
verify "$TMP/t64_heading34.ttf"  28eba95d150f40d19276a88c1214c77034eac10365bf38e71d90a60d70905cec
verify "$TMP/t64_mono23.ttf"     6a3412f058c7d8dfd9170c41e85ade48e5156ecb89356110ca57a0a27734af46
verify "$TMP/t64_bold25.ttf"     e6476c1b80502924294eed40894c5b18e06c181444ca953e5334262df9c27724
verify "$TMP/t64_italic25.ttf"   4af75fa16ee6d3ad43e1ecec41862c24954af26a55c6bb1ebb27bd486a50f5f4
cd "$TMP"
for spec in body25:25 ui19:19 title48:48 heading34:34 mono23:23 bold25:25 italic25:25; do
  name="t64_$(printf '%s' "$spec" | cut -d: -f1)"
  size="$(printf '%s' "$spec" | cut -d: -f2)"
  "$ENCODER" import_ttf "$TMP/$name.ttf" "$size"
  dat="$TMP/$name$size.dat"
  "$ENCODER" filter "$dat" 32-126 0x00A0-0x00BF 0x2010-0x2015 0x2018-0x201D 0x2022 0x2026 0x2190-0x2192 0x20AC 0x2713
  "$ENCODER" rlefont_optimize "$dat" 12
  "$ENCODER" rlefont_export "$dat" "$ROOT/fonts/$name.c"
  # MCUFont writes several trailing blank lines. Keep committed C deterministic.
  python3 -c 'from pathlib import Path; import sys; p=Path(sys.argv[1]); p.write_bytes(p.read_bytes().rstrip(b"\n")+b"\n")' "$ROOT/fonts/$name.c"
  echo "Generated $ROOT/fonts/$name.c"
done
echo "Done. Review generated diffs before committing."
