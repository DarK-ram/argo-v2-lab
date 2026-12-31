#!/bin/bash
# Strada GPU, controllo senza GPU: le direzioni nelle unita' del modello pubblicato, convertite nel file sottile con train.py thin
# (che usa large/thin.py di ZeroDRAM), fanno nel motore lo stesso effetto che fanno nel riferimento a 16 bit?
source tools/setup.sh room std lab base swift torch
tools/results.sh 31-insegnante "$WORK/ins"
python3 "$KIT/convcheck.py" run --zerodram "$REPO" --repo ukisai/Swift-Qwen4-35B-A3B --revision 1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f --work "$WORK/hf" \
    --seqs "$WORK/ins/data/seqs.npz" --norms "$WORK/ins/teacher/norms.npz" --base "$M/qwen4-35b.zdram" --swift "$M/swift-qwen4-35b.zdram" --lab "$LAB_LIB" --out "$OUT/conv"
rm -f "$OUT"/conv/cap-*.npz
