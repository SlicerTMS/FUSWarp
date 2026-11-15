#!/bin/bash
# Fetch the mSOUND toolbox (Gu and Jing; GPL-3, https://github.com/m-SOUND/mSOUND) into ext/mSOUND.
# The toolbox is distributed in the repository as download/mSOUND v01.zip; it is used unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=ext/mSOUND
[ -f "$DEST/Forward3D_fund.m" ] && { echo "$DEST already present"; exit 0; }
TMP=$(mktemp -d ext.tmp.XXXXXX)
trap 'rm -rf "$TMP"' EXIT
curl -fL -o "$TMP/repo.zip" https://github.com/m-SOUND/mSOUND/archive/refs/heads/master.zip
unzip -q "$TMP/repo.zip" -d "$TMP"
unzip -q "$TMP/mSOUND-master/download/mSOUND v01.zip" -d "$TMP/tb"
mkdir -p ext
mv "$TMP/tb/mSOUND v01" "$DEST"
echo "mSOUND in $DEST"
