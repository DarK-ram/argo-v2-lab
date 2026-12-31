#!/bin/bash
# I giri veri e le chiusure dei pensieri, pezzo 3 di 6: il motore di ricerca rilegge i pensieri "fit" scritti da 22-lunghi-gen-3 e
# accumula gli ingressi della matrice 4 dentro i giri, prima dei giri e nel testo pulito, e i risultati medi nel punto di chiusura.
# Le statistiche restano nell'artefatto keep-24-lunghi-veri-3.
source tools/setup.sh room std lab base swift
tools/results.sh 22-lunghi-gen-3 "$WORK/gen"
mkdir -p "$WORK/keep"
ZERODRAM_LIBRARY=$LAB_LIB python3 "$KIT/longcal.py" replay2 --model "$M/swift-qwen4-35b.zdram" --data "$WORK/gen/data" --out "$WORK/keep/stats2" --budget-s 15000
cp "$WORK/keep/stats2/replay2.json" "$OUT/"
echo "$GITHUB_RUN_ID" > "$OUT/run.txt"
du -sh "$WORK/keep/stats2"
