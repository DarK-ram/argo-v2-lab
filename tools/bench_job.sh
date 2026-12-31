#!/bin/bash
# Un benchmark con il programma standard in modalita' server: un modello, una parte della serie.
#
#   tools/bench_job.sh NOME FILE_MODELLO SUITE SEMI PENSIERI(no|yes|both) [TEMPERATURA]
set -euo pipefail
name=$1 file=$2 suite=$3 seeds=$4 think=$5 temperature=${6:-0.2}
mkdir -p "$OUT"
cd "$KIT/bench"
# prova breve: se il server non risponde come previsto ci si ferma prima di sprecare ore
python3 serve_bench.py --program "$ZD" --model "$M/$file" --name "$name" --suite math:validazione --max-items 2 --seeds 813 --think both --raw --out "$OUT/smoke.jsonl"
head -c 1500 "$OUT/smoke.jsonl.first.json" || true
# il tempo che resta al lavoro intero (5 ore e 20 dall'inizio), non a questa sola chiamata
left=$(( ${JOB_T0:-$(date +%s)} + 19200 - $(date +%s) ))
budget=${BUDGET_S:-17500}
[ "$left" -lt "$budget" ] && budget=$left
[ "$budget" -gt 60 ] || { echo "tempo finito prima di cominciare $name"; exit 0; }
status=0
python3 serve_bench.py --program "$ZD" --model "$M/$file" --name "$name" --suite "$suite" --seeds "$seeds" --think "$think" --temperature "$temperature" \
    --budget-s "$budget" --parallel "${PARALLEL:-1}" --shard "${SHARD:-0/1}" --out "$OUT/$name.jsonl" || status=$?
[ $status = 0 ] || [ $status = 3 ] || exit $status
python3 run_bench.py --summary "$OUT/$name.jsonl" > "$OUT/summary.json"
python3 -c "
import json,sys
m = json.load(open(sys.argv[1]))['models']
for k, v in m.items():
    print(k, {x: v[x] for x in ('answers', 'graded', 'correct', 'loops', 'loop_kinds', 'engine_stopped', 'premature', 'hit_limit', 'errors', 'tokens_per_second_median', 'tokens_total')})
    print('  ', v['by_family'])
" "$OUT/summary.json"
echo "stato: $status (3 = tempo finito, da riprendere)"
