#!/bin/bash
# Esercizi piu' difficili (validazione), swift: senza pensieri
source tools/setup.sh std base swift
PARALLEL=8 SHARD=0/1 tools/bench_job.sh swift swift-qwen4-35b.zdram sfida:validazione 813,7 no
