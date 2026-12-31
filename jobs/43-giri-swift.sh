#!/bin/bash
# Sondaggio dei loop spontanei, con i pensieri: swift
source tools/setup.sh std base swift
PARALLEL=8 tools/bench_job.sh swift swift-qwen4-35b.zdram giri 813 yes
