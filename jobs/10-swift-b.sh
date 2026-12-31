#!/bin/bash
# Base di partenza: swift, domande aperte e serpente, senza pensieri
source tools/setup.sh std base swift node
tools/bench_job.sh swift swift-qwen4-35b.zdram loops,snake 813,7,2026 no
