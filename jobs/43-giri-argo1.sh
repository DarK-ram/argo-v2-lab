#!/bin/bash
# Sondaggio dei loop spontanei, con i pensieri: argo1
source tools/setup.sh std base swift argo1
PARALLEL=8 tools/bench_job.sh argo1 qwen4-35b-argo.zdram giri 813 yes
