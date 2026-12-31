#!/bin/bash
# Nomi, forme e posizioni di tutti i tensori del modello a 16 bit (Swift di UkisAI), letti dalle intestazioni dei file safetensors
# senza scaricare i pesi. Serve a preparare il calcolo dell'insegnante a piena precisione.
set -uo pipefail
OUT=${OUT:-out/${JOB_NAME:-03-forme}}
mkdir -p "$OUT"
python3 - "$OUT" <<'PY'
import json, struct, sys, urllib.request
out = sys.argv[1]
def get(url, a=None, b=None):
    r = urllib.request.Request(url, headers={} if a is None else {'Range': f'bytes={a}-{b}'})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(r, timeout=120) as f:
                return f.read()
        except Exception as e:
            err = e
    raise err
for repo in ('ukisai/Swift-Qwen4-35B-A3B', 'Qwen/Qwen4-35B-A3B'):
    base = f'https://huggingface.co/{repo}/resolve/main/'
    index = json.loads(get(base + 'model.safetensors.index.json'))
    where, shapes = index['weight_map'], {}
    for shard in sorted(set(where.values())):
        n = struct.unpack('<Q', get(base + shard, 0, 7))[0]
        head = json.loads(get(base + shard, 8, 8 + n - 1))
        for k, v in head.items():
            if k != '__metadata__':
                shapes[k] = [v['dtype'], v['shape'], shard, v['data_offsets'][0] + 8 + n, v['data_offsets'][1] + 8 + n]
    name = repo.replace('/', '_')
    json.dump(shapes, open(f'{out}/{name}.shapes.json', 'w'))
    print(repo, len(shapes), 'tensori in', len(set(where.values())), 'file;', sum(v[4] - v[3] for v in shapes.values()) / 1e9, 'GB')
    if repo.startswith('ukisai'):
        import collections, re
        kinds = collections.Counter(re.sub(r'\d+', '#', k) for k in shapes)
        for k, n in sorted(kinds.items()):
            one = next(v for kk, v in shapes.items() if re.sub(r'\d+', '#', kk) == k)
            print(f'{n:5d}  {k:95s} {one[0]:5s} {one[1]}')
PY
ls -l "$OUT"
