#!/bin/bash
# Stima sui giri a vuoto lunghi. Si avvia a mano quando i sei pezzi 22-lunghi-gen-0..5 hanno finito:
#   gh workflow run job.yml -f job=lunghi-fit
# Scarica le statistiche dei pezzi (artefatti keep-22-lunghi-gen-N), le somma e stima le parti; poi mette insieme le sorgenti
# "eval" dei pezzi 6 e 7, che servono ai lavori lunghi-valuta.
set -euo pipefail
source tools/setup.sh
stats=""
for i in ${PIECES:-0 1 2 3 4 5}; do
    tools/results.sh "22-lunghi-gen-$i" "$WORK/g$i"
    [ -f "$WORK/g$i/run.txt" ] || { echo "il pezzo $i non ha finito: lo salto"; continue; }
    gh run download "$(cat "$WORK/g$i/run.txt")" --repo "$GITHUB_REPOSITORY" -n "keep-22-lunghi-gen-$i" -D "$WORK/a$i"
    cat "$WORK/a$i/stats/replay.json"
    stats="$stats,$WORK/a$i/stats"
done
python3 "$KIT/longcal.py" fit --stats "${stats#,}" --out "$OUT/parts" --ranks 8,16,32 --lams 1,10,100
for i in 6 7; do tools/results.sh "22-lunghi-gen-$i" "$WORK/e$i"; done
python3 - "$WORK/e6/data" "$WORK/e7/data" "$OUT/eval" <<'PY'
import sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
seqs, meta = {}, ''
for d in sys.argv[1:3]:
    seqs.update(np.load(Path(d) / 'seqs.npz'))
    meta += (Path(d) / 'meta.jsonl').read_text(encoding='utf-8')
np.savez_compressed(out / 'seqs.npz', **seqs)
(out / 'meta.jsonl').write_text(meta, encoding='utf-8')
print(len(seqs), 'sorgenti eval')
PY
du -sh "$OUT/parts" "$OUT/eval"
