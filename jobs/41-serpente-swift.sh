#!/bin/bash
# Il gioco del serpente, dieci semi senza pensieri e dieci con: swift
source tools/setup.sh std base swift node
PARALLEL=8 tools/bench_job.sh swift swift-qwen4-35b.zdram snake 813,7,2026,11,12,13,14,15,16,17 both
