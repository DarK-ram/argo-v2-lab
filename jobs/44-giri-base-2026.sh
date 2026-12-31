#!/bin/bash
# Sondaggio dei loop spontanei, altri semi: con quaranta risposte per modello le differenze non si distinguono dal caso.
source tools/setup.sh std base
PARALLEL=8 tools/bench_job.sh base qwen4-35b.zdram giri 2026 yes
