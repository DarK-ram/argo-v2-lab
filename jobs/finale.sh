#!/bin/bash
# Prova finale: un modello, una misura, sulle serie tenute da parte. Si avvia a mano, una volta sola per coppia:
#   gh workflow run job.yml -f job=finale -f label=finale-MODELLO-COSA -f args="MODELLO COSA"
#     MODELLO  base | swift | argo1 | argo2 (ricostruito da v2/ con ricostruisci.py, che controlla le impronte)
#     COSA     mate-senza | mate-pensa | sfida-a | sfida-b | sfida-c | giri-813 | giri-7 | giri-2026 | serpente | volute |
#              indotti (dopo finale-prove) | lunghi (dopo i giri-813 di base, swift e argo1) | velocita
set -euo pipefail
model=${1:?MODELLO} what=${2:?COSA}
case $model in
base)  file=qwen4-35b.zdram; pieces="std base" ;;
swift) file=swift-qwen4-35b.zdram; pieces="std base swift" ;;
argo1) file=qwen4-35b-argo.zdram; pieces="std base swift argo1" ;;
argo2) file=qwen4-35b-argo-v2.zdram; pieces="std base swift" ;;
*) echo "non conosco il modello $model"; exit 2 ;;
esac
source tools/setup.sh room $pieces node
if [ "$model" = argo2 ]; then
    python3 v2/ricostruisci.py "$M/swift-qwen4-35b.zdram" v2/correzione-v2.npz "$M/$file" | tee -a "$OUT/setup.txt"
fi
(cd "$M" && sha256sum "$file") | tee -a "$OUT/setup.txt"
case $what in
mate-senza) PARALLEL=8 tools/bench_job.sh "$model" "$file" math:test,code:test 813,7,2026 no ;;
mate-pensa) PARALLEL=8 tools/bench_job.sh "$model" "$file" math:test,code:test 813,7 yes ;;
sfida-a)    PARALLEL=8 SHARD=0/2 tools/bench_job.sh "$model" "$file" sfida:test 813 yes ;;
sfida-b)    PARALLEL=8 SHARD=1/2 tools/bench_job.sh "$model" "$file" sfida:test 813 yes ;;
sfida-c)    PARALLEL=8 SHARD=0/1 tools/bench_job.sh "$model" "$file" sfida:test 813,7 no ;;
giri-*)     PARALLEL=8 tools/bench_job.sh "$model" "$file" giri:test "${what#giri-}" yes ;;
serpente)   PARALLEL=8 tools/bench_job.sh "$model" "$file" snake 101,102,103,104,105,106,107,108,109,110 both ;;
volute)     PARALLEL=8 tools/bench_job.sh "$model" "$file" wanted:test 813,7,2026 both ;;
indotti)    CASES=finale-prove tools/indotti_job.sh "$model" "$file" ;;
lunghi)     GIRI=finale-%s-giri-813 tools/lunghi_job.sh "$model" "$file" ;;
velocita)   PARALLEL=1 SHARD=0/6 tools/bench_job.sh "$model" "$file" sfida:test 813 both ;;
*) echo "non conosco la misura $what"; exit 2 ;;
esac
