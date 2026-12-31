#!/bin/bash
# Quanti token al secondo se piu' conversazioni avanzano nella stessa passata: con la libreria (kit/gen.py) e con il server standard.
# Serve a sapere quanto costa produrre molte risposte sui runner.
source tools/setup.sh std base swift
python3 "$KIT/gen.py" bench --model "$M/swift-qwen4-35b.zdram" --batches 1,2,4,8,16,32 --tokens 48 --out "$OUT/lotti-libreria.json"
python3 "$KIT/bench/probe_parallel.py" --program "$ZD" --model "$M/swift-qwen4-35b.zdram" --levels 1,4,8 --tokens 80 --out "$OUT/lotti-server.json"
python3 "$KIT/bench/probe_parallel.py" --program "$ZD" --model "$M/swift-qwen4-35b.zdram" --levels 1,8 --tokens 300 --think --out "$OUT/lotti-server-pensa.json"
