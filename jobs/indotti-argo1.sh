#!/bin/bash
# Uscita dai loop indotti: argo1
source tools/setup.sh std base swift argo1
tools/indotti_job.sh argo1 qwen4-35b-argo.zdram
