#!/bin/bash
# Base di partenza: base, domande aperte e serpente, senza pensieri
source tools/setup.sh std base node
tools/bench_job.sh base qwen4-35b.zdram loops,snake 813,7,2026 no
