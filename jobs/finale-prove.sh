#!/bin/bash
# Prova finale, preparazione: le prove dei loop indotti corti dalle domande tenute da parte (data/prova-finale.json), costruite
# con Swift come quelle di validazione. Le stesse prove vanno poi a tutti i modelli (finale.sh ... indotti).
set -euo pipefail
source tools/setup.sh std base swift
python3 "$KIT/bench/induced.py" make --split test --model "$M/swift-qwen4-35b.zdram" --out "$OUT" | tee "$OUT/make.txt"
