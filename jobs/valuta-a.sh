#!/bin/bash
# Uno strato alla volta, piu' i modelli gia' esistenti per confronto (l'originale e Argo v1 contro Swift)
source tools/setup.sh std base swift argo1
tools/valuta_job.sh "base=file:qwen4-35b.zdram;argo1=file:qwen4-35b-argo.zdram;L39=39:r16_l10;L38=38:r16_l10;L37=37:r16_l10;L36=36:r16_l10;L35=35:r16_l10;L34=34:r16_l10;L32=32:r16_l10"
