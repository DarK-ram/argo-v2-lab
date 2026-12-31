#!/bin/bash
# Esercizi piu' difficili (validazione), swift: con i pensieri, parte 0/2
source tools/setup.sh std base swift
PARALLEL=8 SHARD=0/2 tools/bench_job.sh swift swift-qwen4-35b.zdram sfida:validazione 813 yes
