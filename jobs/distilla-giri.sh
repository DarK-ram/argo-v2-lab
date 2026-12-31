#!/bin/bash
# Dopo l'insegnante (31-insegnante): quanto distano da lui i modelli che esistono; poi, a blocchi di strati, la correzione di rango
# ridotto che porta i risultati dell'attenzione del file compresso verso i suoi; poi la misura dei candidati su sorgenti mai usate.
source tools/setup.sh std lab base swift swift64 argo1
SW=$M/swift-qwen4-35b.zdram T=$WORK/keep/teacher
tools/results.sh "${TEACHER:-31-insegnante}" "$WORK/ins"
D=$WORK/ins/data Q=$WORK/ins/seq
run=$(cat "$WORK/ins/run.txt")
for i in $(seq 1 30); do  # i contributi strato per strato sono nell'artefatto di quel lavoro, che arriva qualche minuto dopo la sua fine
    gh run download "$run" --repo "$GITHUB_REPOSITORY" -n "keep-${TEACHER:-31-insegnante}" -D "$WORK/keep" 2> /dev/null && break
    echo "aspetto l'artefatto dell'insegnante ($i)"; sleep 60
done
ls "$T" | head -5; du -sh "$T"
left() { echo $(( JOB_T0 + $1 - $(date +%s) )); }
python3 "$KIT/distill.py" misura --model "$SW" --data "$D" --teacher "$T" --sequences "$Q" --out "$OUT/misura" \
    --candidates "swift=file:swift-qwen4-35b.zdram;base=file:qwen4-35b.zdram" --budget-s 3000
python3 "$KIT/distill.py" giri --model "$SW" --data "$D" --teacher "$T" --zerodram "$REPO" --out "$OUT/giri" --lab "$LAB_LIB" --block 10 --ranks 31,63 --shrinks 0.01,0.1 \
    --budget-s "$(( $(left 13200) > 600 ? $(left 13200) : 600 ))"
python3 "$KIT/distill.py" misura --model "$SW" --data "$D" --teacher "$T" --sequences "$Q" --parts "$OUT/giri/parts" --rounds "$OUT/giri/rounds.json" --out "$OUT/misura" \
    --candidates "d31=scelte;swift64=file:swift64-qwen4-35b.zdram;argo1=file:qwen4-35b-argo.zdram;d63=scelte/q63;d31_mezzo=scelte*0.5;d31_k=$(python3 -c "print(','.join(f'{l}:k' for l in range(40)))")" \
    --budget-s "$(( $(left 19200) > 300 ? $(left 19200) : 300 ))"
