#!/bin/bash
# Calibrazione sui giri a vuoto lunghi, pezzo 7 di 8: sorgenti "eval", solo scritte. Non entrano mai nella stima.
source tools/setup.sh std base swift
python3 "$KIT/longcal.py" generate --model "$M/swift-qwen4-35b.zdram" --out "$OUT/data" --shard 7/8 --budget-s 15000
