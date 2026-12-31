#!/bin/bash
# Valuta dei candidati sui giri veri, con il motore standard: probabilita' di chiudere i pensieri all'inizio della terza copia di
# un giro vero, e che cosa cambia sul testo pulito mai usato nella stima. Si avvia a mano o da 25-veri-fit:
#   gh workflow run job.yml -f job=veri-valuta -f label=veri-valuta-x -f args="nome=spec;nome=spec"
#     spec: gruppi uniti da "+": "veri@39:k2,38:k2" (giri veri), "corte@39:r16_l10" (loop corti), "lunghe@39:d16_l10" (blocchi
#     indotti); senza prefisso vale "veri"; oppure "file:modello.zdram"
set -euo pipefail
source tools/setup.sh std base swift argo1
tools/results.sh 25-veri-fit "$WORK/vf"
tools/results.sh 20-calibra "$WORK/cal"
tools/results.sh lunghi-fit "$WORK/lf" || mkdir -p "$WORK/lf/parts"
python3 "$KIT/longcal.py" evaluate2 --model "$M/swift-qwen4-35b.zdram" --data "$WORK/vf/eval" --cases "$WORK/vf/cases.json" \
    --roots "veri=$WORK/vf/parts,corte=$WORK/cal/parts,lunghe=$WORK/lf/parts" --out "$OUT" --candidates "${1:?candidati}" --budget-s 16500
