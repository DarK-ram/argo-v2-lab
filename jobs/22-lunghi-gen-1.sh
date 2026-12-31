#!/bin/bash
# Calibrazione sui giri a vuoto lunghi, pezzo 1 di 8: Swift scrive i pensieri (sorgenti "fit"), poi il motore di ricerca li rilegge
# con i blocchi ripetuti e accumula le statistiche. Le statistiche restano nell'artefatto keep-22-lunghi-gen-1.
source tools/setup.sh room std lab base swift
python3 "$KIT/longcal.py" generate --model "$M/swift-qwen4-35b.zdram" --out "$OUT/data" --shard 1/8 --budget-s 6600
bash tools/publish.sh "$JOB_NAME" "$OUT" || true
mkdir -p "$WORK/keep"
ZERODRAM_LIBRARY=$LAB_LIB python3 "$KIT/longcal.py" replay --model "$M/swift-qwen4-35b.zdram" --data "$OUT/data" --out "$WORK/keep/stats" --per-source 12 --copies 4 --budget-s 9000
cp "$WORK/keep/stats/replay.json" "$OUT/"
echo "$GITHUB_RUN_ID" > "$OUT/run.txt"
du -sh "$WORK/keep/stats"
