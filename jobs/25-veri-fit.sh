#!/bin/bash
# Stima sui giri veri: aspetta i sei pezzi 24-lunghi-veri-0..5, scarica le loro statistiche (artefatti keep-24-lunghi-veri-N), stima
# per ogni strato il rivelatore dei giri e la spinta verso la chiusura dei pensieri, prepara le sorgenti "eval" e le prove dei
# giri veri del sondaggio di validazione, poi avvia le valutazioni di partenza (veri-valuta).
set -euo pipefail
source tools/setup.sh
for turn in $(seq 1 280); do
    ready=0
    rm -rf "$WORK/w" && mkdir -p "$WORK/w"
    for i in 0 1 2 3 4 5; do
        tools/results.sh "24-lunghi-veri-$i" "$WORK/w/$i" > /dev/null 2>&1 && [ -f "$WORK/w/$i/run.txt" ] && ready=$((ready + 1)) || true
    done
    echo "$(date -u +%H:%M) pezzi pronti: $ready su 6"
    [ "$ready" = 6 ] && break
    [ "$turn" -ge 240 ] && [ "$ready" -ge 4 ] && break
    sleep 60
done
[ "$ready" -ge 4 ] || { echo "troppo pochi pezzi"; exit 1; }
sleep 240   # gli artefatti arrivano qualche minuto dopo la fine dei lavori
stats=""
for i in 0 1 2 3 4 5; do
    [ -f "$WORK/w/$i/run.txt" ] || continue
    gh run download "$(cat "$WORK/w/$i/run.txt")" --repo "$GITHUB_REPOSITORY" -n "keep-24-lunghi-veri-$i" -D "$WORK/a$i"
    cat "$WORK/a$i/stats2/replay2.json"
    stats="$stats,$WORK/a$i/stats2"
done
python3 "$KIT/longcal.py" fit2 --stats "${stats#,}" --out "$OUT/parts"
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
tools/results.sh 45-lunghi-swift "$WORK/lu"
cp "$WORK/lu/prove/cases.json" "$OUT/cases.json"
bash tools/publish.sh "$JOB_NAME" "$OUT"
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=veri-valuta -f label=veri-valuta-a -f args='k39_1=39:k1;k39_2=39:k2' && echo "avviato veri-valuta-a" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=veri-valuta -f label=veri-valuta-b -f args='k39_4=39:k4;r39_2=39:r2' && echo "avviato veri-valuta-b" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=veri-valuta -f label=veri-valuta-c -f args='kt_1=32:k1,34:k1,35:k1,36:k1,37:k1,38:k1,39:k1;kt_2=32:k2,34:k2,35:k2,36:k2,37:k2,38:k2,39:k2' && echo "avviato veri-valuta-c" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=veri-valuta -f label=veri-valuta-d -f args='rt_1=32:r1,34:r1,35:r1,36:r1,37:r1,38:r1,39:r1;rt_2=32:r2,34:r2,35:r2,36:r2,37:r2,38:r2,39:r2' && echo "avviato veri-valuta-d" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=veri-valuta -f label=veri-valuta-e -f args='k3_1=37:k1,38:k1,39:k1;k3_2=37:k2,38:k2,39:k2' && echo "avviato veri-valuta-e" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=veri-valuta -f label=veri-valuta-f -f args='k3_4=37:k4,38:k4,39:k4;kt_4=32:k4,34:k4,35:k4,36:k4,37:k4,38:k4,39:k4' && echo "avviato veri-valuta-f" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=veri-valuta -f label=veri-valuta-g -f args='argo1=file:qwen4-35b-argo.zdram;base=file:qwen4-35b.zdram' && echo "avviato veri-valuta-g" || true
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=veri-valuta -f label=veri-valuta-h -f args='corte=corte@32:r16_l10,34:r16_l10,35:r16_l10,36:r16_l10,37:r16_l10,38:r16_l10,39:r16_l10;kt1_corte=veri@32:k1,34:k1,35:k1,36:k1,37:k1,38:k1,39:k1+corte@32:r16_l10,34:r16_l10,35:r16_l10,36:r16_l10,37:r16_l10,38:r16_l10,39:r16_l10' && echo "avviato veri-valuta-h" || true
