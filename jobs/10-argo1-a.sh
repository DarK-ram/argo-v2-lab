#!/bin/bash
# Base di partenza, serie di validazione: argo1, esercizi, codice e ripetizioni richieste; senza e con pensieri
source tools/setup.sh std base swift argo1 node
OUT0=$OUT
OUT=$OUT0/senza tools/bench_job.sh argo1 qwen4-35b-argo.zdram math:validazione,code:validazione,wanted 813,7,2026 no
OUT=$OUT0/pensa tools/bench_job.sh argo1 qwen4-35b-argo.zdram math:validazione,code:validazione,wanted 813,7 yes
