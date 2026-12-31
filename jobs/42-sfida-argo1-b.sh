#!/bin/bash
# Esercizi piu' difficili (validazione), argo1: con i pensieri, parte 1/2
source tools/setup.sh std base swift argo1
PARALLEL=8 SHARD=1/2 tools/bench_job.sh argo1 qwen4-35b-argo.zdram sfida:validazione 813 yes
