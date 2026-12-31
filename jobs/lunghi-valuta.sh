#!/bin/bash
# Valuta dei candidati sui giri a vuoto lunghi, con il motore standard e su pensieri mai usati nella stima. Si avvia a mano:
#   gh workflow run job.yml -f job=lunghi-valuta -f label=lunghi-valuta-a -f args="nome=spec;nome=spec"
#     spec: "39:d16_l10,38:d16_l10" (parti lunghe), "corte:39:r16_l10" (parti dei loop corti), unite da "+", oppure "file:modello.zdram"
set -euo pipefail
source tools/setup.sh std base swift argo1
tools/results.sh lunghi-fit "$WORK/lf"
tools/results.sh 20-calibra "$WORK/cal"
python3 "$KIT/longcal.py" evaluate --model "$M/swift-qwen4-35b.zdram" --data "$WORK/lf/eval" --parts "$WORK/lf/parts" --short-parts "$WORK/cal/parts" --out "$OUT" \
    --per-source 8 --candidates "${1:?candidati}" --budget-s 16500
rm -f "$OUT"/rows-*.json
