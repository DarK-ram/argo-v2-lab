#!/bin/bash
# Base di partenza, serie di validazione: base, esercizi, codice e ripetizioni richieste; senza e con pensieri
source tools/setup.sh std base node
OUT0=$OUT
OUT=$OUT0/senza tools/bench_job.sh base qwen4-35b.zdram math:validazione,code:validazione,wanted 813,7,2026 no
OUT=$OUT0/pensa tools/bench_job.sh base qwen4-35b.zdram math:validazione,code:validazione,wanted 813,7 yes
