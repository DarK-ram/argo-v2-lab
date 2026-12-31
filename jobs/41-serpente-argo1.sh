#!/bin/bash
# Il gioco del serpente, dieci semi senza pensieri e dieci con: argo1
source tools/setup.sh std base swift argo1 node
PARALLEL=8 tools/bench_job.sh argo1 qwen4-35b-argo.zdram snake 813,7,2026,11,12,13,14,15,16,17 both
