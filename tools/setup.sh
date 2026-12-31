#!/bin/bash
# Prepara un runner: sorgenti di ZeroDRAM (solo letti, mai modificati alla fonte), motore standard, motore di ricerca, modelli.
#
#   source tools/setup.sh std [lab] [base] [swift] [argo1] [node]
#
# Dopo: $ZD (programma standard), $ZD_LIB e $LAB_LIB (librerie), $M (cartella dei modelli), $REPO (sorgenti), $KIT, $OUT.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export WORK=${WORK:-$ROOT/_work} KIT=$ROOT/kit
export REPO=$WORK/zerodram M=$WORK/models ZERODRAM_FOLDER=$WORK/models ZERODRAM_FROM=
export OUT=${OUT:-$ROOT/out/${JOB_NAME:-local}}
mkdir -p "$WORK" "$M" "$OUT"
ZD_COMMIT=60ae802fa6da3b34e5c2bcf905247dde514ebd94   # ZeroDRAM 4.0.7
BASE_SHA=e8234bdca288b2ac2db40c14cab9610dcaf598c1df24474017a9c82a4b3bf266
SWIFT_SHA=c49166b71df54c9eb5f22f704a6e575c89673e4c9e90f274c36b3b1a8e8c9399
ARGO1_SHA=9cc9f6d07fe70afbfd48c471404c21e60472b562bfe79f34057048a539d5e51c
BASE_URL=https://huggingface.co/zerodram/Qwen4-35B-A3B-ZeroDRAM/resolve/main/qwen4-35b.zdram
SWIFT_URL=https://huggingface.co/zerodram/Swift-Qwen4-35B-A3B-ZeroDRAM/resolve/3f1b98d66cb0e89b05db649bba4953a24b99d08b/swift-qwen4-35b.zdram
SIDE_URL=https://github.com/zerodram/zerodram/releases/download/v4.0.0
SWIFT64_URL=https://huggingface.co/zerodram/Swift-Qwen4-35B-A3B-ZeroDRAM/resolve/1fda8db7876184c59cd202595b8d7b6af94359ae/rank-64/swift-qwen4-35b.zdram
SWIFT64_SHA=6fa9f13ae51211f46f215dce6979b94b7f9231d82a8c9e5f6715c420213ae6f6

fetch() { # URL FILE SHA256: scarica se manca, controlla l'impronta
    if [ ! -f "$2" ]; then
        echo "scarico $(basename "$2")"
        local t0=$SECONDS
        curl -sSfL --retry 8 --retry-delay 5 -C - -o "$2.part" "$1" && mv "$2.part" "$2"
        echo "$(basename "$2"): $(stat -c %s "$2") byte in $((SECONDS - t0)) s" | tee -a "$OUT/setup.txt"
    fi
    if [ -n "${3:-}" ]; then
        got=$(sha256sum "$2" | cut -d' ' -f1)
        if [ "$got" != "$3" ]; then echo "IMPRONTA DIVERSA per $2: $got, attesa $3" | tee -a "$OUT/setup.txt"; return 1; fi
    fi
}

for setup_piece in "$@"; do
    case $setup_piece in
    std)
        if [ ! -x "$WORK/std/zerodram" ]; then
            [ -d "$REPO/.git" ] || git clone -q https://github.com/zerodram/zerodram.git "$REPO"
            git -C "$REPO" checkout -q $ZD_COMMIT
            (cd "$REPO" && NVCC=none ./build.sh "$WORK/std" > "$WORK/build-std.log" 2>&1) || { tail -30 "$WORK/build-std.log"; exit 1; }
            cp "$WORK/std/libzerodram.so" "$WORK/std/zerodram" "$WORK/std/zerodram-reader" "$REPO/python/zerodram/"
        fi
        export ZD=$WORK/std/zerodram ZD_LIB=$WORK/std/libzerodram.so PYTHONPATH=$REPO/python:$REPO/tests:$KIT:$KIT/bench
        "$ZD" version | tee -a "$OUT/setup.txt"
        ;;
    lab)
        if [ ! -f "$WORK/lab/libzerodram.so" ]; then
            rm -rf "$WORK/lab-src" && cp -R "$REPO" "$WORK/lab-src" && rm -rf "$WORK/lab-src/.git"
            (cd "$WORK/lab-src" && patch -s -p1 < "$KIT/lab/capture.patch" && NVCC=none ./build.sh "$WORK/lab" > "$WORK/build-lab.log" 2>&1) || { tail -30 "$WORK/build-lab.log"; exit 1; }
        fi
        export LAB_LIB=$WORK/lab/libzerodram.so
        ;;
    base)
        fetch $BASE_URL "$M/qwen4-35b.zdram" $BASE_SHA
        fetch $SIDE_URL/qwen4-35b.scout "$M/qwen4-35b.scout" ""
        fetch $SIDE_URL/qwen4-35b.sieve "$M/qwen4-35b.sieve" ""
        ;;
    swift) fetch $SWIFT_URL "$M/swift-qwen4-35b.zdram" $SWIFT_SHA ;;
    swift64) fetch $SWIFT64_URL "$M/swift64-qwen4-35b.zdram" $SWIFT64_SHA ;;   # la stessa differenza con 64 direzioni per matrice
    torch) python3 -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu && python3 -m pip install -q safetensors ;;   # solo CPU
    room) sudo rm -rf /usr/share/dotnet /opt/ghc /usr/local/lib/android /opt/hostedtoolcache/CodeQL /usr/local/share/boost 2> /dev/null || true ;;
    argo1)
        if [ ! -f "$M/qwen4-35b-argo.zdram" ]; then
            python3 "$ROOT/v1/ricostruisci.py" "$M/swift-qwen4-35b.zdram" "$ROOT/v1/correzione.bin" "$M/qwen4-35b-argo.zdram" | tee -a "$OUT/setup.txt"
        fi
        got=$(sha256sum "$M/qwen4-35b-argo.zdram" | cut -d' ' -f1)
        [ "$got" = $ARGO1_SHA ] || { echo "Argo v1 ricostruito ha un'altra impronta: $got" | tee -a "$OUT/setup.txt"; exit 1; }
        ;;
    node) (cd "$KIT/bench" && npm install --no-audit --no-fund --silent) ;;
    *) echo "setup: non conosco $setup_piece"; exit 2 ;;
    esac
done
{ echo "runner: $(nproc) core, $(free -g | awk '/Mem:/{print $2}') GB, disco libero $(df -h "$WORK" | awk 'NR==2{print $4}'), $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"; ls -l "$M"; } | tee -a "$OUT/setup.txt"
