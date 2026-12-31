#!/bin/bash
# Esercizi piu' difficili (validazione), base: senza pensieri
source tools/setup.sh std base
PARALLEL=8 SHARD=0/1 tools/bench_job.sh base qwen4-35b.zdram sfida:validazione 813,7 no
