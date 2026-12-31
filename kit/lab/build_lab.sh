#!/bin/bash
# Compila la copia di ricerca del motore: ZeroDRAM 4.0.7 piu' capture.patch. Serve solo a registrare le attivazioni; il file
# .zdram finale va sempre provato con il motore standard.
#
#   ./build_lab.sh REPO_ZERODRAM CARTELLA_USCITA        # crea CARTELLA_USCITA/libzerodram.(so|dylib)
set -eu
repo=$(cd "$1" && pwd); out=$(mkdir -p "$2" && cd "$2" && pwd); here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
cp -R "$repo"/. "$work"/ && rm -rf "$work/.git"
(cd "$work" && patch -p1 < "$here/capture.patch")
(cd "$work" && NVCC=none ./build.sh "$work/out")
cp "$work"/out/libzerodram.* "$out"/
echo "motore di ricerca in $out; usalo con ZERODRAM_LIBRARY=$out/libzerodram.$( [ "$(uname)" = Darwin ] && echo dylib || echo so )"
