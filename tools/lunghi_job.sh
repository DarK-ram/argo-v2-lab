#!/bin/bash
# Uscita dai giri a vuoto lunghi (kit/bench/lunghi.py). Le prove si costruiscono dalle risposte del sondaggio di validazione dei tre
# modelli di partenza: ogni lavoro le ricostruisce uguali (stessa impronta) e poi fa continuare il suo modello.
#
#   tools/lunghi_job.sh NOME FILE_MODELLO [SEMI]
set -euo pipefail
name=$1 file=$2 seeds=${3:-813,7}
mkdir -p "$WORK/giri"
for m in base swift argo1; do   # GIRI: da quali lavori del sondaggio vengono le risposte (nella prova finale: finale-MODELLO-giri-813)
    tools/results.sh "$(printf "${GIRI:-43-giri-%s}" "$m")" "$WORK/giri/$m"
done
python3 "$KIT/bench/lunghi.py" make "$WORK/giri/base/base.jsonl" "$WORK/giri/swift/swift.jsonl" "$WORK/giri/argo1/argo1.jsonl" \
    --model "$M/swift-qwen4-35b.zdram" --out "$OUT/prove" | tee -a "$OUT/setup.txt"
status=0
python3 "$KIT/bench/lunghi.py" run --model "$M/$file" --name "$name" --cases "$OUT/prove/cases.json" --seeds "$seeds" --out "$OUT/$name.jsonl" --budget-s 16500 || status=$?
[ $status = 0 ] || [ $status = 3 ] || exit $status
python3 "$KIT/bench/lunghi.py" table "$OUT/$name.jsonl" | tee "$OUT/table.json" | head -40
