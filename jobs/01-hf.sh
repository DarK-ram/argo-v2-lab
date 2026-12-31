#!/bin/bash
# Che cosa c'e' su Hugging Face per l'originale e per Swift: elenco dei file con le dimensioni, configurazione e scheda.
# Serve a sapere che macchina occorre per un addestramento vero. Non scarica pesi.
set -uo pipefail
OUT=${OUT:-out/${JOB_NAME:-01-hf}}
mkdir -p "$OUT"
for repo in Qwen/Qwen4-35B-A3B ukisai/Swift-Qwen4-35B-A3B zerodram/Swift-Qwen4-35B-A3B-ZeroDRAM zerodram/Qwen4-35B-A3B-ZeroDRAM; do
    name=$(echo "$repo" | tr '/' '_')
    curl -sSL --retry 4 "https://huggingface.co/api/models/$repo?blobs=true" -o "$OUT/$name.api.json" || echo "api: errore per $repo"
    for f in README.md config.json generation_config.json adapter_config.json chat_template.jinja tokenizer_config.json; do
        code=$(curl -sSL --retry 3 -o "$OUT/$name.$f" -w '%{http_code}' "https://huggingface.co/$repo/resolve/main/$f" || true)
        [ "$code" = 200 ] || rm -f "$OUT/$name.$f"
    done
    python3 - "$OUT/$name.api.json" "$repo" <<'PY'
import json, sys
try:
    j = json.load(open(sys.argv[1]))
except Exception as e:
    print(sys.argv[2], 'non letto:', e); sys.exit(0)
files = j.get('siblings', [])
total = sum(f.get('size') or 0 for f in files)
print(f"{sys.argv[2]}: {len(files)} file, {total / 1e9:.1f} GB, sha {j.get('sha')}, licenza {(j.get('cardData') or {}).get('license')}, "
      f"base {(j.get('cardData') or {}).get('base_model')}, libreria {j.get('library_name')}, tag {j.get('tags')}")
for f in sorted(files, key=lambda f: -(f.get('size') or 0))[:12]:
    print(f"   {(f.get('size') or 0) / 1e9:8.2f} GB  {f['rfilename']}")
PY
done
ls -l "$OUT"
