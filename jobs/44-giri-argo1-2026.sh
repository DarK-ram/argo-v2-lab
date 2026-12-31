#!/bin/bash
# Sondaggio dei loop spontanei, altri semi: con quaranta risposte per modello le differenze non si distinguono dal caso.
source tools/setup.sh std base swift argo1
PARALLEL=8 tools/bench_job.sh argo1 qwen4-35b-argo.zdram giri 2026 yes
