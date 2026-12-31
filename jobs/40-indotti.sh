#!/bin/bash
# Le prove di uscita dai loop indotti: Swift risponde a domande che non stanno in nessun'altra serie, e tratti delle sue risposte
# vengono ripetuti fino a quattro copie. Poi ogni modello continua le stesse prove (jobs/indotti-*.sh).
source tools/setup.sh std base swift
tools/results.sh 20-calibra "$WORK/cal" || true
check=""; [ -f "$WORK/cal/data/seqs.npz" ] && check="--check $WORK/cal/data"
python3 "$KIT/bench/induced.py" make --model "$M/swift-qwen4-35b.zdram" --out "$OUT" $check | tee "$OUT/make.txt"
grep -q "prompt uguali" "$OUT/make.txt" && ! python3 - "$OUT/make.txt" <<'PY' && { echo "i prompt costruiti non sono quelli del motore"; exit 1; }
import re, sys
m = re.search(r'prompt uguali a quelli registrati dal motore: (\d+) su (\d+)', open(sys.argv[1]).read())
sys.exit(0 if m and m.group(1) == m.group(2) and int(m.group(2)) > 0 else 1)
PY
bash tools/publish.sh "$JOB_NAME" "$OUT"
for j in indotti-base indotti-swift indotti-argo1; do
    gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=$j && echo "avviato $j" || echo "non sono riuscito ad avviare $j"
done
