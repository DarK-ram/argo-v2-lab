#!/bin/bash
# Valuta dei candidati con il motore standard, sulle sorgenti "eval" della calibrazione (mai usate nella stima).
#
#   tools/valuta_job.sh "nome=spec;nome=spec;..."      spec: "39:r16_l10,38:r16_l10*0.5" oppure "file:modello.zdram"
set -euo pipefail
tools/results.sh "${CAL:-20-calibra}" "$WORK/cal"
python3 "$KIT/calibrate.py" evaluate --model "$M/swift-qwen4-35b.zdram" --data "$WORK/cal/data" --parts "$WORK/cal/parts" --out "$OUT" --candidates "$1" --budget-s 15500
mkdir -p "$WORK/rows" && find "$OUT" -name 'rows-*.json' ! -name 'rows-ref.json' -exec mv {} "$WORK/rows/" \;
python3 - "$OUT/evaluate.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
f = lambda v, k: '   -  ' if v is None or v.get(k) is None else f'{v[k]:6.3f}'
print(f'{"candidato":14s} continua riprende  KL-pulito | pensieri: cont. ripr. | risposte: cont. ripr. | normale: KL  KL95 stesso | volute: KL stesso')
for name, v in r.items():
    if v.get('error'):
        print(f'{name:14s} ERRORE {v["error"][-200:]}')
        continue
    e, t, a, n, w = (v.get(k) for k in ('exit_all', 'exit_thought', 'exit_answer', 'normal', 'wanted'))
    print(f'{name:14s} {f(e, "continues")} {f(e, "resumes")} {f(e, "kl_from_clean")} | {f(t, "continues")} {f(t, "resumes")} | {f(a, "continues")} {f(a, "resumes")} | '
          f'{f(n, "kl_mean")} {f(n, "kl_p95")} {f(n, "same_first")} | {f(w, "kl_mean")} {f(w, "same_first")}')
PY
