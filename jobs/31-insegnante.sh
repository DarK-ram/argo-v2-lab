#!/bin/bash
# L'insegnante a piena precisione (Swift di UkisAI, 16 bit) calcolato sulla CPU sulle sequenze della calibrazione: per ogni strato
# cio' che l'attenzione aggiunge allo stato, e alla fine i token piu' probabili in ogni posizione. Poi avvia il lavoro che corregge
# il file compresso verso di lui (jobs/distilla-giri.sh).
source tools/setup.sh room std base swift torch
SW=$M/swift-qwen4-35b.zdram T=$WORK/keep/teacher Q=$OUT/seq
mkdir -p "$WORK/keep" "$OUT/teacher"
echo "$GITHUB_RUN_ID" > "$OUT/run.txt"
# le sequenze sono quelle del lavoro 20-calibra: si aspetta che le abbia scritte tutte
want=$(python3 -c "import calibrate; print(len(calibrate.prompts()))")
for i in $(seq 1 55); do
    rm -rf "$WORK/cal"
    tools/results.sh 20-calibra "$WORK/cal" > /dev/null 2>&1 || true
    have=$(wc -l < "$WORK/cal/data/meta.jsonl" 2> /dev/null || echo 0)
    saved=$(python3 -c "import numpy as np, sys; print(len(np.load(sys.argv[1]).files))" "$WORK/cal/data/seqs.npz" 2> /dev/null || echo 0)
    echo "calibrazione: $have sorgenti su $want, $saved sequenze salvate"
    # pronte quando ci sono tutte, o quando quel lavoro ha finito di scriverle (lo dice il suo registro, o il file della fase dopo)
    if [ "$saved" -ge "$have" ] && { [ "$have" -ge "$want" ] || grep -q "per la stima;" "$WORK/cal/log.txt" 2> /dev/null || [ -f "$WORK/cal/replay.json" ]; }; then break; fi
    sleep 240
done
[ "${saved:-0}" -ge 60 ] || { echo "le sequenze della calibrazione non ci sono"; exit 1; }
D=$WORK/cal/data
mkdir -p "$OUT/data" && cp "$D/meta.jsonl" "$D/seqs.npz" "$OUT/data/"   # le stesse sequenze, per il lavoro che segue
python3 "$KIT/distill.py" sequenze --model "$SW" --data "$D" --out "$Q"
python3 "$KIT/teacher.py" run --zerodram "$REPO" --repo ukisai/Swift-Qwen4-35B-A3B --revision 1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f --work "$WORK/hf" \
    --seqs "$Q/seqs.npz" --order "$Q/order.json" --out "$T" --keep fit__ --budget-s 9000
rm -rf "$WORK/hf"
cp "$T/index.json" "$T/top.npz" "$T/norms.npz" "$OUT/teacher/"
du -sh "$T"; df -h "$WORK" | tail -1
bash tools/publish.sh "$JOB_NAME" "$OUT"
gh workflow run job.yml --repo "$GITHUB_REPOSITORY" --ref main -f job=distilla-giri && echo "avviato distilla-giri" || echo "non sono riuscito ad avviare distilla-giri"
