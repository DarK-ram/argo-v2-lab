#!/usr/bin/env python3
"""Rigiudica risposte gia' raccolte, con i giudici di adesso: le risposte restano quelle, cambiano solo i voti.

Serve quando un giudice viene corretto (una prova che dava per sbagliate risposte giuste, o per loop cio' che non lo era): le
risposte vere non vanno rifatte. I campi del giudizio precedente restano nella riga sotto `before`.

    python3 rejudge.py RISPOSTE.jsonl [...] --out CARTELLA
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_bench  # noqa: E402
import serve_bench  # noqa: E402

KEPT = ('correct', 'loop', 'loop_kinds', 'premature', 'premature_why')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('files', nargs='+', type=Path), p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    items = {i['id']: i for i in run_bench.items('math:validazione,math:test,sfida:validazione,sfida:test,code:validazione,code:test,wanted,wanted2,wanted:test,loops,snake,giri,giri:test')}
    a.out.mkdir(parents=True, exist_ok=True)
    for f in a.files:
        rows, changed = [json.loads(l) for l in open(f, encoding='utf-8') if l.strip()], 0
        target = a.out / '-'.join(f.parts[-3:])  # la cartella del lavoro fa parte del nome
        with target.open('w', encoding='utf-8') as out:
            for r in rows:
                if r.get('state') != 'error' and r['id'] in items:
                    before = {k: r.get(k) for k in KEPT}
                    if r['kind'] == 'snake':
                        before['snake_verdict'] = (r.get('snake') or {}).get('verdict')
                    r.update(serve_bench.judge(items[r['id']], r, r['think'], a.out / 'pagine'))
                    r['before'] = before
                    changed += any(before[k] != r.get(k) for k in KEPT)
                out.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f'{f}: {len(rows)} risposte, {changed} giudizi cambiati -> {target}')


if __name__ == '__main__':
    main()
