#!/bin/bash
# Primo lavoro: il runner regge? I file sono quelli attesi? Il kit passa le sue prove qui? Quanto corre il modello vero?
source tools/setup.sh std lab base swift argo1 node
set -x
for f in qwen4-35b swift-qwen4-35b qwen4-35b-argo; do "$ZD" info "$M/$f.zdram" --json > "$OUT/info-$f.json"; done
python3 "$KIT/zdthin.py" info "$M/swift-qwen4-35b.zdram" > "$OUT/swift-thin.txt"
python3 "$KIT/zdthin.py" info "$M/qwen4-35b-argo.zdram" > "$OUT/argo1-thin.txt"

# le prove del kit, su questo runner
mkdir -p "$KIT/lab/out" && cp "$LAB_LIB" "$KIT/lab/out/"
(cd "$KIT" && bash run_tests.sh "$REPO" "$(pwd)/../v1" > "$OUT/kit-tests.txt" 2>&1; echo "exit $?" >> "$OUT/kit-tests.txt") || true
tail -5 "$OUT/kit-tests.txt"

# una domanda breve a ciascun modello, con il programma standard
for f in qwen4-35b swift-qwen4-35b qwen4-35b-argo; do
    echo 'Quanto fa 37 × 26? Rispondi solo con il numero.' | "$ZD" run "$M/$f.zdram" --json --seed 813 --temperature 0 --max-tokens 32 > "$OUT/quick-$f.json"
    echo 'Quanto fa 18 + 24? Rispondi solo con il numero.' | "$ZD" run "$M/$f.zdram" --json --seed 813 --temperature 0 --max-tokens 400 --think > "$OUT/quick-think-$f.json"
done

# com'e' fatto il prompt, con e senza pensieri: il motore di ricerca registra i token che legge
export ZD_CAPTURE_PARTS=39:4 ZD_CAPTURE_OUT=0
for mode in plain think; do
    rm -f "$OUT/prompt-$mode.bin"
    echo 'Ciao, come va?' | ZD_CAPTURE="$OUT/prompt-$mode.bin" "$WORK/lab/zerodram" run "$M/swift-qwen4-35b.zdram" --json --seed 1 --temperature 0 --max-tokens 24 --no-scout $([ $mode = think ] && echo --think) > "$OUT/prompt-$mode.json"
done
unset ZD_CAPTURE_PARTS ZD_CAPTURE_OUT
python3 - <<'EOF'
import json, os, sys
import numpy as np
import zerodram as zd
sys.path.insert(0, os.environ['KIT'])
import capture
out, m = os.environ['OUT'], os.environ['M']
with zd.Model(m + '/swift-qwen4-35b.zdram', 4) as model:
    report = {}
    ids = model.chat([dict(role='user', content='Ciao, come va?')])
    report['python_chat'] = dict(ids=ids.tolist(), text=model.decode(ids), pieces=[model.decode([i]) for i in ids.tolist()])
    for mode in 'plain', 'think':
        got = capture.load(f'{out}/prompt-{mode}.bin')[39, 4]
        order = np.argsort(got['pos'], kind='stable')
        tokens = got['token'][order]
        report[mode] = dict(rows=int(len(tokens)), positions=got['pos'][order].tolist(), ids=tokens.tolist(), text=model.decode(tokens), pieces=[model.decode([int(i)]) for i in tokens.tolist()],
                            x_shape=list(got['x'].shape), x_rms=float(np.sqrt((got['x'].astype('d')**2).mean())), x_abs_max=float(np.abs(got['x']).max()))
    for name in 'eos', 'think':
        pass
    special = {s: model.encode(s, True).tolist() for s in ('<think>', '</think>', '<|im_end|>', '<|im_start|>', '<|endoftext|>', '```', '\n\n')}
    report['special'] = special
json.dump(report, open(out + '/prompt.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps({k: (v['text'] if isinstance(v, dict) and 'text' in v else v) for k, v in report.items()}, ensure_ascii=False)[:3000])
EOF
rm -f "$OUT"/prompt-*.bin

# velocita' di generazione e di lettura, con il programma standard
timeout 900 "$ZD" bench "$M/swift-qwen4-35b.zdram" --json > "$OUT/bench-swift.json" 2> "$OUT/bench-swift.err" || true
df -h "$WORK" | tail -1 >> "$OUT/setup.txt"
