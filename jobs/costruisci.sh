#!/bin/bash
# Costruisce il file finale qwen4-35b-argo-v2.zdram e l'archivio delle differenze. Si avvia a mano:
#   gh workflow run job.yml -f job=costruisci -f args="SPEC"
# SPEC come per i candidati: gruppi uniti da "+", "veri@39:k2,38:k2+corte@39:r16_l10+lunghe@39:d16_l10".
# Il file intero finisce nel ramo `final` e nell'artefatto; l'archivio delle differenze, piccolo, nei risultati.
set -euo pipefail
spec=${1:?SPEC}
source tools/setup.sh std base swift
tools/results.sh 20-calibra "$WORK/cal"
for pair in lunghi-fit:lf 25-veri-fit:vf; do
    tools/results.sh "${pair%%:*}" "$WORK/${pair##*:}" > /dev/null 2>&1 || mkdir -p "$WORK/${pair##*:}/parts"
done
roots="corte=$WORK/cal/parts,lunghe=$WORK/lf/parts,veri=$WORK/vf/parts"
name=qwen4-35b-argo-v2.zdram
python3 "$KIT/longcal.py" parts --roots "$roots" --spec "$spec" --out "$WORK/parti.npz"
python3 "$KIT/build.py" make --swift "$M/swift-qwen4-35b.zdram" --add "$WORK/parti.npz" --out "$M/$name" --delta "$OUT/delta" | tee "$OUT/costruzione.txt"
echo "$spec" > "$OUT/spec.txt"
# lo stesso file, rifatto come lo rifara' chi riceve l'archivio; e le stesse direzioni del candidato misurato
python3 "$OUT/delta/ricostruisci.py" "$M/swift-qwen4-35b.zdram" "$OUT/delta/correzione-v2.npz" "$WORK/rifatto.zdram"
cmp "$WORK/rifatto.zdram" "$M/$name" && echo "ricostruzione identica byte per byte" | tee -a "$OUT/costruzione.txt"
python3 "$KIT/longcal.py" build --roots "$roots" --spec "$spec" --model "$M/swift-qwen4-35b.zdram" --out "$M/cand-controllo.zdram" > /dev/null
python3 - "$M/$name" "$M/cand-controllo.zdram" <<'PY' | tee -a "$OUT/costruzione.txt"
import sys
sys.path.insert(0, 'kit')
import numpy as np
import zdthin
a, b = zdthin.read(sys.argv[1]), zdthin.read(sys.argv[2])
same = all((p is None and q is None) or (p is not None and q is not None and p.rank == q.rank and all(np.array_equal(getattr(p, k), getattr(q, k)) for k in ('D16', 'U16', 'unit', 'base')))
           for la, lb in zip(a.parts, b.parts) for p, q in zip(la, lb))
print('stesse direzioni del candidato misurato:', same)
sys.exit(0 if same else 1)
PY
rm -f "$M/cand-controllo.zdram"
"$ZD" info "$M/$name" | tee "$OUT/info.txt"
(cd "$M" && sha256sum "$name" swift-qwen4-35b.zdram qwen4-35b.zdram) | tee "$OUT/SHA256SUMS.txt"
(cd "$OUT" && zip -q -r argo-v2-differenze.zip delta && ls -l argo-v2-differenze.zip)
[ "$(stat -c %s "$OUT/argo-v2-differenze.zip")" -lt 30000000 ] || echo "ATTENZIONE: l'archivio delle differenze supera 30 MB" | tee -a "$OUT/costruzione.txt"
mkdir -p "$WORK/keep" && cp "$M/$name" "$WORK/keep/"
# il file intero in un ramo a parte
tmp=$(mktemp -d)
git init -q "$tmp/f"
cp "$M/$name" "$OUT/SHA256SUMS.txt" "$OUT/spec.txt" "$tmp/f/"
git -C "$tmp/f" checkout -q --orphan final
git -C "$tmp/f" add -A
git -C "$tmp/f" -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" commit -q -m "qwen4-35b-argo-v2.zdram (${GITHUB_RUN_ID:-locale})"
git -C "$tmp/f" push -q -f "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" final && echo "file intero nel ramo final"
