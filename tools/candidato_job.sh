#!/bin/bash
# Costruisce un candidato (Swift piu' le parti scelte) e lo misura con la generazione, con le stesse impostazioni usate
# per Qwen4, Swift e Argo v1.
#
#   tools/candidato_job.sh NOME SPEC COSA
#     SPEC  "39:r16_l10,38:r16_l10*0.5" (parti dei loop corti), o gruppi con prefisso uniti da "+": vedi sotto
#     COSA  indotti | lunghi | serpente | sfida-a | sfida-b | sfida-c | giri | giri-SEME | primi-senza | primi-pensa | volute
set -euo pipefail
name=$1 spec=$2 what=$3
file=qwen4-35b-$name.zdram
# Le parti stanno nei risultati di tre stime: loop corti (20-calibra), blocchi indotti (lunghi-fit), giri veri (25-veri-fit).
# SPEC: gruppi uniti da "+", ognuno "corte@39:r16_l10,38:r16_l10*0.5", "lunghe@39:d16_l10" o "veri@39:k2"; senza prefisso: corte.
tools/results.sh 20-calibra "$WORK/cal"
for pair in lunghi-fit:lf 25-veri-fit:vf; do
    tools/results.sh "${pair%%:*}" "$WORK/${pair##*:}" > /dev/null 2>&1 || mkdir -p "$WORK/${pair##*:}/parts"
done
python3 "$KIT/longcal.py" build --roots "corte=$WORK/cal/parts,lunghe=$WORK/lf/parts,veri=$WORK/vf/parts" --model "$M/swift-qwen4-35b.zdram" --spec "$spec" --out "$M/$file"
{ echo "candidato $name = Swift + $spec"; sha256sum "$M/$file"; stat -c '%s byte' "$M/$file"; } | tee -a "$OUT/setup.txt"
mkdir -p "$WORK/keep" && cp "$M/$file" "$WORK/keep/"   # il file intero resta nell'artefatto keep-...
case $what in
indotti)     tools/indotti_job.sh "$name" "$file" ;;
lunghi)      tools/lunghi_job.sh "$name" "$file" ;;
serpente)    PARALLEL=8 tools/bench_job.sh "$name" "$file" snake 813,7,2026,11,12,13,14,15,16,17 both ;;
sfida-a)     PARALLEL=8 SHARD=0/2 tools/bench_job.sh "$name" "$file" sfida:validazione 813 yes ;;
sfida-b)     PARALLEL=8 SHARD=1/2 tools/bench_job.sh "$name" "$file" sfida:validazione 813 yes ;;
sfida-c)     PARALLEL=8 SHARD=0/1 tools/bench_job.sh "$name" "$file" sfida:validazione 813,7 no ;;
giri|giri-*) seme=${what#giri}; seme=${seme#-}; PARALLEL=8 tools/bench_job.sh "$name" "$file" giri "${seme:-813}" yes ;;   # giri-7, giri-2026: altri semi
primi-senza) PARALLEL=8 tools/bench_job.sh "$name" "$file" math:validazione,code:validazione,wanted 813,7,2026 no ;;
primi-pensa) PARALLEL=8 tools/bench_job.sh "$name" "$file" math:validazione,code:validazione,wanted 813,7 yes ;;
volute)      PARALLEL=8 tools/bench_job.sh "$name" "$file" wanted,wanted2,loops 813,7,2026 both ;;
*) echo "non conosco la misura $what"; exit 2 ;;
esac
