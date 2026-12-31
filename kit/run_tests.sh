#!/bin/bash
# Tutte le prove del kit. Serve il repository di ZeroDRAM compilato (./build.sh) e, per la parte sul motore di ricerca, lab/out.
#
#   ./run_tests.sh REPO_ZERODRAM [CARTELLA_ARGO_VERIFICA]
set -u
repo=$(cd "${1:?indica il repository di ZeroDRAM}" && pwd)
kit=$(cd "$(dirname "$0")" && pwd)
v1=${2:-}
lib=so; [ "$(uname)" = Darwin ] && lib=dylib
standard=$repo/python/zerodram/libzerodram.$lib
lab=${LAB:-$kit/lab/out/libzerodram.$lib}
export PYTHONPATH=$repo/python:$repo/tests:$kit
bad=0
step() { echo; echo "== $1"; shift; "$@" || { echo "FALLITA"; bad=1; }; }

cd "$kit"
[ -n "$v1" ] && export ARGO_V1=$v1/correzione.bin ARGO_V1_SNAKE=$v1/risposta-serpente.txt
step "formato ZDTHIN01 e motore standard" python3 -m unittest -q tests/test_zdthin.py
step "stima su dati con struttura nota" python3 -m unittest -q tests/test_fit.py
step "file finale e archivio delle differenze" python3 -m unittest -q tests/test_build.py
step "calibrazione lunga: blocchi e divisione delle sorgenti" python3 -m unittest -q tests/test_longcal.py
if [ -f "$lab" ]; then
    step "motore di ricerca contro motore standard" python3 tests/check_capture.py "$standard" "$lab"
    step "catena completa su modello sintetico" python3 tests/check_pipeline.py "$standard" "$lab"
else
    echo; echo "== motore di ricerca: saltato, manca $lab (lab/build_lab.sh)"
fi
if python3 -c "import torch, safetensors" 2> /dev/null; then
    step "insegnante a 16 bit contro il codice di riferimento" python3 -W ignore tests/test_teacher.py "$repo"
    step "addestramento delle direzioni: gradiente strato per strato e perdita che scende" python3 -W ignore tests/test_train.py "$repo"
else
    echo; echo "== insegnante a 16 bit: saltato (servono torch e safetensors)"
fi
cd "$kit/bench"
step "rilevatori di loop" python3 -m unittest -q tests/test_loops.py
step "giri a vuoto lunghi: blocchi e giudizio" python3 -m unittest -q tests/test_lunghi.py
step "esercizi verificabili" python3 mathgen.py check
step "esercizi piu' difficili, confermati per un'altra via" python3 challenge.py check
step "serie congelate" bash -c 'cd data && python3 - <<EOF
import hashlib, sys
bad = [l for l in open("SHA256SUMS") if hashlib.sha256(open(l.split()[1], "rb").read()).hexdigest() != l.split()[0]]
sys.exit(1 if bad else 0)
EOF'
step "compiti di programmazione" python3 codetasks.py check
if command -v node >/dev/null && [ -d node_modules ]; then
    step "gioco del serpente" node tests/test_snake.mjs ${v1:+"$v1/risposta-serpente.txt"}
else
    echo; echo "== gioco del serpente: saltato (serve node, poi npm install in bench/)"
fi
echo
[ $bad = 0 ] && echo "TUTTE LE PROVE PASSANO" || echo "ALCUNE PROVE SONO FALLITE"
exit $bad
