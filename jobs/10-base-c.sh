#!/bin/bash
# Base di partenza: base, domande aperte e serpente, con i pensieri
source tools/setup.sh std base node
tools/bench_job.sh base qwen4-35b.zdram loops,snake 813,7 yes
