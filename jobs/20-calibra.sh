#!/bin/bash
# Calibrazione sul modello vero. Swift scrive le risposte di calibrazione; il motore di ricerca le rilegge con i loop indotti e
# registra ingressi e risultati della matrice 4 di sette strati; per ogni strato si stima il ripristino di rango ridotto.
# Alla fine avvia le valutazioni dei candidati (jobs/valuta-*.sh), che leggono le parti dal ramo results.
source tools/setup.sh std lab base swift
D=$OUT/data S=$WORK/keep/stats P=$OUT/parts
mkdir -p "$WORK/keep"
python3 "$KIT/calibrate.py" generate --program "$WORK/lab/zerodram" --model "$M/swift-qwen4-35b.zdram" --out "$D" --budget-s 9000
python3 - "$D/meta.jsonl" <<'PY'
import collections, json, sys
m = [json.loads(l) for l in open(sys.argv[1], encoding='utf-8')]
print(len(m), 'sorgenti;', sum(x['part'] == 'fit' for x in m), 'per la stima;', sum(x['tokens'] for x in m), 'token scritti')
print('token registrati in piu\' (scartati):', sorted(collections.Counter(x['recorded'] - x['rows'] for x in m).items()))
print('righe - (prompt + token - 1):', sorted(collections.Counter(x['rows'] - (x['n_prompt'] + x['tokens'] - 1) for x in m).items()))
print('testo uguale a quello del programma:', collections.Counter(x['same_text'] for x in m), '; stati:', collections.Counter(x['state'] for x in m))
PY
ZERODRAM_LIBRARY=$LAB_LIB python3 "$KIT/calibrate.py" replay --model "$M/swift-qwen4-35b.zdram" --data "$D" --layers 32,34,35,36,37,38,39 --out "$S" --budget-s 6000
cp "$S/replay.json" "$OUT/"
python3 "$KIT/calibrate.py" fit --stats "$S" --out "$P" --ranks 8,16,32 --lams 1,10,100
du -sh "$S" "$P" "$D"
# i risultati devono essere nel ramo results prima che partano le valutazioni
bash tools/publish.sh "$JOB_NAME" "$OUT"
for j in valuta-a valuta-b valuta-c valuta-d; do
    gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=$j && echo "avviato $j" || echo "non sono riuscito ad avviare $j"
done
