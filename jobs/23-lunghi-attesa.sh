#!/bin/bash
# Aspetta che i sei pezzi della calibrazione lunga abbiano pubblicato le loro statistiche, poi avvia la stima (lunghi-fit).
set -euo pipefail
source tools/setup.sh
for turn in $(seq 1 300); do
    ready=0
    rm -rf "$WORK/w" && mkdir -p "$WORK/w"
    for i in 0 1 2 3 4 5; do
        tools/results.sh "22-lunghi-gen-$i" "$WORK/w/$i" > /dev/null 2>&1 && [ -f "$WORK/w/$i/run.txt" ] && ready=$((ready + 1)) || true
    done
    echo "$(date -u +%H:%M) pezzi pronti: $ready su 6"
    [ "$ready" = 6 ] && break
    # dopo quattro ore e mezza si parte con quelli che ci sono, se sono almeno quattro
    [ "$turn" -ge 270 ] && [ "$ready" -ge 4 ] && break
    sleep 60
done
[ "$ready" -ge 4 ] || { echo "troppo pochi pezzi"; exit 1; }
sleep 240   # gli artefatti arrivano qualche minuto dopo la fine dei lavori
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=lunghi-fit && echo "avviato lunghi-fit"
