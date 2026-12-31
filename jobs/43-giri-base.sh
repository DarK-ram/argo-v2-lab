#!/bin/bash
# Sondaggio dei loop spontanei, con i pensieri: base
source tools/setup.sh std base
PARALLEL=8 tools/bench_job.sh base qwen4-35b.zdram giri 813 yes
