#!/bin/bash
# Un candidato misurato con la generazione. Non parte da solo: si avvia con
#   gh workflow run job.yml -f job=cand -f label=cand-NOME-COSA -f args="NOME SPEC COSA"
set -euo pipefail
name=${1:?NOME} spec=${2:?SPEC} what=${3:?COSA}
source tools/setup.sh room std base swift node
tools/candidato_job.sh "$name" "$spec" "$what"
