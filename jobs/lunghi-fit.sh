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

bash tools/publish.sh "$JOB_NAME" "$OUT"
# i candidati di partenza, in cinque lavori: strati singoli, pesi, piu' strati, confronti, ranghi
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=lunghi-valuta -f label=lunghi-valuta-a -f args='L39=39:d16_l10;L38=38:d16_l10;L37=37:d16_l10;L36=36:d16_l10;L35=35:d16_l10' && echo "avviato lunghi-valuta-a" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=lunghi-valuta -f label=lunghi-valuta-b -f args='L34=34:d16_l10;L32=32:d16_l10;m39=39:m16_l10;c39=39:c16_l10;d39r32=39:d32_l10' && echo "avviato lunghi-valuta-b" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=lunghi-valuta -f label=lunghi-valuta-c -f args='tutti_d=32:d16_l10,34:d16_l10,35:d16_l10,36:d16_l10,37:d16_l10,38:d16_l10,39:d16_l10;ultimi3_d=37:d16_l10,38:d16_l10,39:d16_l10;tutti_m=32:m16_l10,34:m16_l10,35:m16_l10,36:m16_l10,37:m16_l10,38:m16_l10,39:m16_l10;tutti_d_l100=32:d16_l100,34:d16_l100,35:d16_l100,36:d16_l100,37:d16_l100,38:d16_l100,39:d16_l100;tutti_d_l1=32:d16_l1,34:d16_l1,35:d16_l1,36:d16_l1,37:d16_l1,38:d16_l1,39:d16_l1' && echo "avviato lunghi-valuta-c" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=lunghi-valuta -f label=lunghi-valuta-d -f args='argo1=file:qwen4-35b-argo.zdram;base=file:qwen4-35b.zdram;corte39=corte:39:r16_l10;corte_tutti=corte:32:r16_l10,34:r16_l10,35:r16_l10,36:r16_l10,37:r16_l10,38:r16_l10,39:r16_l10;misto=32:d16_l10,34:d16_l10,35:d16_l10,36:d16_l10,37:d16_l10,38:d16_l10,39:d16_l10+corte:32:r16_l10,34:r16_l10,35:r16_l10,36:r16_l10,37:r16_l10,38:r16_l10,39:r16_l10' && echo "avviato lunghi-valuta-d" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=lunghi-valuta -f label=lunghi-valuta-e -f args='tutti_d8=32:d8_l10,34:d8_l10,35:d8_l10,36:d8_l10,37:d8_l10,38:d8_l10,39:d8_l10;tutti_d32=32:d32_l10,34:d32_l10,35:d32_l10,36:d32_l10,37:d32_l10,38:d32_l10,39:d32_l10;tutti_c=32:c16_l10,34:c16_l10,35:c16_l10,36:c16_l10,37:c16_l10,38:c16_l10,39:c16_l10;ultimi3_m=37:m16_l10,38:m16_l10,39:m16_l10;d39r8=39:d8_l10' && echo "avviato lunghi-valuta-e" || true
