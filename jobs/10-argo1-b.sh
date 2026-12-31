#!/bin/bash
# Base di partenza: argo1, domande aperte e serpente, senza pensieri
source tools/setup.sh std base swift argo1 node
tools/bench_job.sh argo1 qwen4-35b-argo.zdram loops,snake 813,7,2026 no
