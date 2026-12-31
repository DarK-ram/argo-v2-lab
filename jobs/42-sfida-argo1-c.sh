#!/bin/bash
# Esercizi piu' difficili (validazione), argo1: senza pensieri
source tools/setup.sh std base swift argo1
PARALLEL=8 SHARD=0/1 tools/bench_job.sh argo1 qwen4-35b-argo.zdram sfida:validazione 813,7 no
