#!/bin/bash
# Sondaggio dei loop spontanei, altri semi: con quaranta risposte per modello le differenze non si distinguono dal caso.
source tools/setup.sh std base swift
PARALLEL=8 tools/bench_job.sh swift swift-qwen4-35b.zdram giri 2026 yes
