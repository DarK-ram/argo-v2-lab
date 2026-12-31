#!/bin/bash
# Altre ripetizioni volute (wanted2), per avere piu' casi su cui vedere se una correzione contro i loop tocca cio' che l'utente chiede.
source tools/setup.sh std base swift
PARALLEL=8 tools/bench_job.sh swift swift-qwen4-35b.zdram wanted2 813,7,2026 both
