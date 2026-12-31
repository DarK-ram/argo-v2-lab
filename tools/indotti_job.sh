#!/bin/bash
# Un modello continua le prove di loop indotti preparate dal lavoro 40-indotti.
#
#   tools/indotti_job.sh NOME FILE_MODELLO [SEMI]
set -euo pipefail
tools/results.sh "${CASES:-40-indotti}" "$WORK/indotti"
status=0
python3 "$KIT/bench/induced.py" run --model "$M/$2" --name "$1" --cases "$WORK/indotti/cases.json" --seeds "${3:-813,7}" --out "$OUT/$1.jsonl" --budget-s 17000 || status=$?
[ $status = 0 ] || [ $status = 3 ] || exit $status
python3 "$KIT/bench/induced.py" table "$OUT/$1.jsonl" | tee "$OUT/table.json" | head -60
