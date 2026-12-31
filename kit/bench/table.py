#!/usr/bin/env python3
"""La tabella di confronto dai file delle risposte (uno o piu' per modello): per ogni modello e modalita', quante giuste per tipo di
prova, loop, interruzioni, token; e il confronto a coppie con un modello di riferimento sulle stesse domande e gli stessi semi.

    python3 table.py FILE.jsonl [...] [--against swift] [--json]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_bench import mcnemar  # noqa: E402

KINDS = ('math', 'sfida', 'code', 'wanted', 'snake', 'loops', 'giri')


def kind_of(r):
    return 'sfida' if r['id'].startswith('sfida-') else 'giri' if r['id'].startswith('giri/') else r['kind']


def load(files):
    rows = {}
    for f in files:
        for l in open(f, encoding='utf-8'):
            if l.strip():
                r = json.loads(l)
                if r.get('state') != 'error':
                    rows[r['model'], r['id'], r['seed'], bool(r['think'])] = r  # una risposta per domanda, seme e modalita'
    return list(rows.values())


def table(rows, against=None):
    models = list(dict.fromkeys(r['model'] for r in rows))
    out = dict(models={}, paired={})
    for m in models:
        for think in (False, True):
            mine = [r for r in rows if r['model'] == m and bool(r['think']) == think]
            if not mine:
                continue
            cell = out['models'].setdefault(m, {})['pensa' if think else 'senza'] = {}
            for k in KINDS:
                sel = [r for r in mine if kind_of(r) == k]
                if not sel:
                    continue
                graded = [r for r in sel if r.get('correct') is not None]
                think_tokens = [r.get('thinking_tokens') for r in sel if r.get('thinking_tokens') is not None]
                cell[k] = dict(answers=len(sel), graded=len(graded), correct=sum(bool(r['correct']) for r in graded),
                               strict=sum(bool(r.get('correct_strict')) for r in graded) if any('correct_strict' in r for r in graded) else None,
                               loops=sum(bool(r.get('loop')) for r in sel), loop_kinds=sorted({x for r in sel if r.get('loop') for x in r['loop_kinds']}),
                               engine_stopped=sum(bool(r.get('engine_stopped_loop')) for r in sel), premature=sum(bool(r.get('premature')) for r in sel), hit_limit=sum(bool(r.get('hit_limit')) for r in sel),
                               tokens=sum(r.get('tokens', 0) for r in sel), thinking_tokens=sum(think_tokens) if think_tokens else None,
                               tokens_median=statistics.median(r.get('tokens', 0) for r in sel), not_verifiable=sum((r.get('snake') or {}).get('verdict') == 'non_verificabile' for r in sel) if k == 'snake' else None)
    ref = against or (models[0] if models else None)
    for m in models:
        if m == ref:
            continue
        for think in (False, True):
            for k in KINDS:
                A, B = ({(r['id'], r['seed']): r for r in rows if r['model'] == x and bool(r['think']) == think and kind_of(r) == k and r.get('correct') is not None} for x in (ref, m))
                both = set(A) & set(B)
                if both:
                    won, lost = sum(bool(B[q]['correct']) and not A[q]['correct'] for q in both), sum(bool(A[q]['correct']) and not B[q]['correct'] for q in both)
                    out['paired'][f'{m} contro {ref}, {k}, {"pensa" if think else "senza"}'] = dict(pairs=len(both), only_first=won, only_second=lost, p_mcnemar=round(mcnemar(won, lost), 4),
                                                                                                      tokens_first=sum(B[q].get('tokens', 0) for q in both), tokens_second=sum(A[q].get('tokens', 0) for q in both))
    return out


def show(t):
    for m, modes in t['models'].items():
        for mode, kinds in modes.items():
            print(f'{m:10s} {mode:6s} ' + ' | '.join(f'{k} {v["correct"]}/{v["graded"]}' + (f' (lett. {v["strict"]})' if v['strict'] is not None else '') + f' loop {v["loops"]} interr. {v["premature"]} tok {v["tokens"]}'
                                                    + (f' pens. {v["thinking_tokens"]}' if v['thinking_tokens'] else '') for k, v in kinds.items()))
    for name, p in t['paired'].items():
        print(f'  {name}: {p["pairs"]} coppie, solo il primo {p["only_first"]}, solo il secondo {p["only_second"]}, p = {p["p_mcnemar"]}, token {p["tokens_first"]} contro {p["tokens_second"]}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('files', nargs='+'), p.add_argument('--against'), p.add_argument('--json', action='store_true')
    a = p.parse_args()
    t = table(load(a.files), a.against)
    print(json.dumps(t, ensure_ascii=False, indent=1)) if a.json else show(t)
