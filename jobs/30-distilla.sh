#!/bin/bash
# L'insegnante a piena precisione (Swift di UkisAI, 16 bit) calcolato sulla CPU sulle sequenze della calibrazione; poi, strato per
# strato, la correzione di rango ridotto che porta i risultati dell'attenzione del file compresso verso quelli dell'insegnante; poi la
# misura: quanto ogni modello dista dall'insegnante su sorgenti mai usate nella stima, e come si comporta l'insegnante stesso nei loop.
source tools/setup.sh room std lab base swift swift64 argo1 torch
SW=$M/swift-qwen4-35b.zdram T=$WORK/keep/teacher Q=$OUT/seq
mkdir -p "$WORK/keep" "$OUT/teacher"
# le sequenze sono quelle del lavoro 20-calibra: si aspetta che le abbia scritte tutte
want=$(python3 -c "import calibrate; print(len(calibrate.prompts()))")
for i in $(seq 1 30); do
    rm -rf "$WORK/cal"
    tools/results.sh 20-calibra "$WORK/cal" > /dev/null 2>&1 || true
    have=$(wc -l < "$WORK/cal/data/meta.jsonl" 2> /dev/null || echo 0)
    saved=$(python3 -c "import numpy as np, sys; print(len(np.load(sys.argv[1]).files))" "$WORK/cal/data/seqs.npz" 2> /dev/null || echo 0)
    echo "calibrazione: $have sorgenti su $want, $saved sequenze salvate"
    if [ "$saved" -ge "$have" ] && { [ "$have" -ge "$want" ] || [ -f "$WORK/cal/replay.json" ]; }; then break; fi
    sleep 240
done
[ "${saved:-0}" -ge 60 ] || { echo "le sequenze della calibrazione non ci sono"; exit 1; }
D=$WORK/cal/data
python3 "$KIT/distill.py" sequenze --model "$SW" --data "$D" --out "$Q"
left() { echo $(( JOB_T0 + $1 - $(date +%s) )); }
if [ -n "${TEACHER_RUN:-}" ]; then  # l'insegnante di un'esecuzione precedente
    gh run download "$TEACHER_RUN" --repo "$GITHUB_REPOSITORY" -n keep-30-distilla -D "$WORK/keep"
else
    python3 "$KIT/teacher.py" run --zerodram "$REPO" --repo ukisai/Swift-Qwen4-35B-A3B --revision 1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f --work "$WORK/hf" \
        --seqs "$Q/seqs.npz" --order "$Q/order.json" --out "$T" --keep fit__ --budget-s "$(( $(left 9600) > 4200 ? $(left 9600) : 4200 ))"
    rm -rf "$WORK/hf"
fi
cp "$T/index.json" "$T/top.npz" "$T/norms.npz" "$OUT/teacher/"
du -sh "$T"; df -h "$WORK" | tail -1
# prima di correggere: quanto distano dall'insegnante i modelli che esistono gia'
python3 "$KIT/distill.py" misura --model "$SW" --data "$D" --teacher "$T" --sequences "$Q" --out "$OUT/misura" \
    --candidates "swift=file:swift-qwen4-35b.zdram;base=file:qwen4-35b.zdram" --budget-s "$(left 11000)"
python3 "$KIT/distill.py" giri --model "$SW" --data "$D" --teacher "$T" --zerodram "$REPO" --out "$OUT/giri" --lab "$LAB_LIB" --block 10 --ranks 31,63 --shrinks 0.01,0.1 \
    --budget-s "$(( $(left 15600) > 600 ? $(left 15600) : 600 ))"
python3 "$KIT/distill.py" misura --model "$SW" --data "$D" --teacher "$T" --sequences "$Q" --parts "$OUT/giri/parts" --rounds "$OUT/giri/rounds.json" --out "$OUT/misura" \
    --candidates "d31=scelte;swift64=file:swift64-qwen4-35b.zdram;argo1=file:qwen4-35b-argo.zdram;d63=scelte/q63;d31_mezzo=scelte*0.5;d31_k=$(python3 -c "print(','.join(f'{l}:k' for l in range(40)))")" \
    --budget-s "$(( $(left 19200) > 300 ? $(left 19200) : 300 ))"
mkdir -p "$WORK/rows" && find "$OUT/misura" -name 'righe-*.json' -size +20M -exec mv {} "$WORK/rows/" \;
