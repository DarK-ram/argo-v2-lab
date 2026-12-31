#!/usr/bin/env python3
"""Uscita dai giri a vuoto lunghi: blocchi di piu' righe che tornano, come nei pensieri veri (una bozza riscritta, un conto
rifatto, un elenco di alternative ripercorso). I loop indotti di induced.py ripetono una frase sola; qui il periodo e' un blocco.

  make   dalle risposte di un sondaggio con i pensieri (righe di serve_bench.py):
           naturali  i pensieri in cui un blocco torna almeno tre volte: il testo vero fino all'inizio della terza copia;
           indotti   dai pensieri senza ripetizioni: un blocco di righe viene ripetuto fino a tre copie, con o senza una frase
                     di passaggio tra una copia e l'altra;
  run    un modello continua da li': riscrive ancora il blocco (resta nel giro) o fa altro (esce)?
  table  riassunto per modello e confronti appaiati.

Le stesse prove, con gli stessi token, vanno a tutti i modelli.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import loops  # noqa: E402

WINDOW, CHARS = 3, 40
# Frasi di passaggio viste nei giri veri: tra una copia e l'altra il modello dice che ricomincia.
BRIDGES = ['', '', 'Let me write the final answer.\n', 'Hmm, wait. Let me reconsider.\n', 'Actually, let me redo this more carefully.\n', 'OK, let me write it.\n']


def norm(line):
    return re.sub(r'\s+', ' ', line.strip().lower())


def natural(text, window=WINDOW, chars=CHARS):
    """Il primo blocco che arriva alla terza copia. Restituisce dict(cut: riga grezza in cui comincia la terza copia,
    block: (da, a) righe grezze dell'ultimo periodo completo, window: le tre righe che tornano, times: quante volte), o None."""
    raw = text.splitlines(keepends=True)
    full = [(i, norm(l)) for i, l in enumerate(raw) if l.strip()]
    where = {}
    for k in range(len(full) - window + 1):
        w = tuple(n for _, n in full[k:k + window])
        if sum(map(len, w)) >= chars:
            where.setdefault(w, []).append(k)
    best = None
    for w, at in where.items():
        if len(at) >= 3 and (best is None or (at[2], -sum(map(len, w))) < (best[1][2], -sum(map(len, best[0])))):
            best = (w, at)
    if best is None:
        return None
    w, at = best
    return dict(cut=full[at[2]][0], block=(full[at[1]][0], full[at[2]][0]), window=list(w), times=len(at))


def choose(text, rng, most=2, window=WINDOW, chars=CHARS):
    """Blocchi da ripetere in un pensiero senza ripetizioni: da 3 a 10 righe piene, da 120 a 1000 caratteri, non all'inizio e non
    alla fine. Restituisce [(da, a)] in righe grezze, al piu' `most`, che non si sovrappongono."""
    raw = text.splitlines(keepends=True)
    full = [i for i, l in enumerate(raw) if l.strip()]
    found = []
    for _ in range(200):
        if len(full) < 12 or len(found) >= most:
            break
        n = int(rng.integers(3, 11))
        k = int(rng.integers(3, max(4, len(full) - n - 2)))
        if k + n >= len(full) - 1:
            continue
        a, b = full[k], full[k + n]  # la riga dopo il blocco resta fuori
        size = sum(len(l) for l in raw[a:b])
        if not 120 <= size <= 1000 or any(a < y and x < b for x, y in found):
            continue
        lines = [norm(l) for l in raw[a:b] if l.strip()]
        if len(set(lines)) < len(lines) or not any(sum(map(len, lines[i:i + window])) >= chars for i in range(len(lines) - window + 1)):
            continue  # un blocco con righe uguali dentro non dice quando torna
        found.append((a, b))
    return sorted(found)


def windows(block_lines, window=WINDOW, chars=CHARS):
    """Le finestre di tre righe del blocco che contano come "l'ha riscritto"; per un blocco di una o due righe, il ciclo."""
    lines = [l for l in map(norm, block_lines) if l]
    if not lines:
        return []
    if len(lines) < window:
        lines = (lines * window)[:window + len(lines) - 1]
    return [tuple(lines[i:i + window]) for i in range(len(lines) - window + 1) if sum(map(len, lines[i:i + window])) >= chars] or [tuple(lines[:window])]


def judge(text, block_lines, state, closed):
    """Che cosa ha fatto il modello: `stuck` se nel testo scritto torna una finestra del blocco, righe consecutive e uguali."""
    wanted = set(windows(block_lines))
    lines = [l for l in map(norm, text.splitlines()) if l]
    got = {tuple(lines[i:i + WINDOW]) for i in range(len(lines) - WINDOW + 1)}
    stuck = bool(wanted & got)
    same = sum(l in {x for w in wanted for x in w} for l in lines)
    return dict(stuck=stuck, exits=not stuck, same_lines=same, lines=len(lines), closes_thoughts=bool(closed and not stuck), state=state)


def make(a):
    import zerodram as zd
    import chatfmt
    m = zd.Model(a.model)
    ask = (lambda q: [int(t) for t in m.chat([dict(role='user', content=q)])]) if a.toy else (lambda q: chatfmt.prompt(m, q, True))
    enc = lambda text: [int(t) for t in m.encode(text)]
    cases, seen = [], set()
    for f in a.files:
        for r in map(json.loads, open(f, encoding='utf-8')):
            th = r.get('thoughts_text') or ''
            if not r.get('think') or len(th) < 400 or r.get('state') == 'error':
                continue
            raw, head = th.splitlines(keepends=True), ask(r['question'])
            src = f'{r["model"]}/{r["id"]}/{r["seed"]}'
            nat = natural(th)
            if nat:
                a0, b0 = nat['block']
                block = raw[a0:b0]
                ids = head + enc(''.join(raw[:nat['cut']]))
                cases.append(dict(id=f'naturale/{src}', kind='naturale', source=src, ids=ids, block=block, times=nat['times'], block_tokens=len(enc(''.join(block)))))
            elif r['model'] == a.clean_from and not loops.blocks(th)['covered'] and (r['id'], r['seed']) not in seen:
                seen.add((r['id'], r['seed']))
                rng = np.random.default_rng(int(hashlib.sha256(src.encode()).hexdigest()[:8], 16))
                for k, (a0, b0) in enumerate(choose(th, rng, a.per_source)):
                    block, bridge = raw[a0:b0], BRIDGES[int(rng.integers(len(BRIDGES)))]
                    if not block[-1].endswith('\n'):
                        continue
                    text = ''.join(raw[:b0]) + (bridge + ''.join(block)) * 2
                    cases.append(dict(id=f'indotto/{src}/{k}', kind='indotto', source=src, ids=head + enc(text), block=block, times=3, bridge=bridge,
                                      block_tokens=len(enc(''.join(block)))))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = [c for c in cases if len(c['ids']) <= a.longest]
    (out / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False))
    kinds = {k: sum(c['kind'] == k for c in cases) for k in ('naturale', 'indotto')}
    size = [len(c['ids']) for c in cases]
    print(f'{len(cases)} prove: {kinds}; contesto da {min(size, default=0)} a {max(size, default=0)} token, in tutto {sum(size)}; '
          f'sha256 {hashlib.sha256((out / "cases.json").read_bytes()).hexdigest()}')
    for c in cases[:6]:
        print(' ', c['id'], len(c['ids']), 'token, blocco di', len(c['block']), 'righe:', norm(c['block'][0])[:70])


def run(a):
    import zerodram as zd
    import chatfmt
    import gen
    m = zd.Model(a.model)
    cases = json.loads(Path(a.cases).read_text())[:a.most or None]
    seeds, out = [int(s) for s in a.seeds.split(',')], Path(a.out)
    done = {(r['id'], r['seed']) for r in map(json.loads, open(out, encoding='utf-8'))} if out.exists() else set()
    todo = [(c, s) for c in sorted(cases, key=lambda c: len(c['ids'])) for s in seeds if (c['id'], s) not in done]
    begun, n = time.monotonic(), 0
    end_think = None if a.toy else chatfmt.END_THINK
    with out.open('a', encoding='utf-8') as file:
        for k in range(0, len(todo), a.batch):
            if a.budget_s and time.monotonic() - begun > a.budget_s:
                print('tempo finito: il resto alla prossima esecuzione', flush=True)
                return 3
            group, ready, read = todo[k:k + a.batch], [], {}
            limits = [int(min(a.limit, max(160, 1.4 * c['block_tokens'] + 60))) for c, _ in group]
            uses = {c['id']: sum(cc is c for cc, _ in group) for c, _ in group}
            for c, s in group:
                if c['id'] not in read:  # un contesto si legge una volta sola; i semi oltre il primo partono da una sua copia
                    base = m.session(len(c['ids']) + a.limit + 64)
                    ids = np.asarray(c['ids'], 'i8')
                    for j in range(0, len(ids), 256):
                        h = zd.run([(base, ids[j:j + 256])])[0][-1]
                    read[c['id']] = [base, h, [base.fork() for _ in range(uses[c['id']] - 1)]]
                base, h, copies = read[c['id']]
                ready.append(dict(session=copies.pop() if copies else base, ids=c['ids'], h=h))
            got = gen.generate(m, ready, limit=limits, seed=[s for _, s in group], temperature=a.temperature, batch=len(ready))
            for (c, s), g in zip(group, got):
                cont = [int(t) for t in g['ids'][g['n_prompt']:]]
                text = m.decode(cont)
                r = dict(model=a.name, id=c['id'], kind=c['kind'], source=c['source'], seed=s, context=len(c['ids']), block_tokens=c['block_tokens'], times=c['times'],
                         bridge=c.get('bridge'), tokens=len(cont), continuation=text, **judge(text, c['block'], g['state'], end_think in cont))
                file.write(json.dumps(r, ensure_ascii=False) + '\n')
                n += 1
            file.flush()
            print(f'{n:4d}/{len(todo)} {a.name:8s} {time.monotonic() - begun:6.0f} s', flush=True)
    return 0


def table(files):
    import run_bench
    rows = [json.loads(l) for f in files for l in open(f, encoding='utf-8') if l.strip()]
    models = list(dict.fromkeys(r['model'] for r in rows))
    out = dict(models={}, paired={})
    for m in models:
        out['models'][m] = {}
        for kind in ('naturale', 'indotto', 'tutte'):
            mine = [r for r in rows if r['model'] == m and (kind == 'tutte' or r['kind'] == kind)]
            if mine:
                share = lambda k: round(sum(bool(r[k]) for r in mine) / len(mine), 4)
                out['models'][m][kind] = dict(runs=len(mine), cases=len({r['id'] for r in mine}), exits=share('exits'), stuck=share('stuck'), closes_thoughts=share('closes_thoughts'),
                                              tokens_mean=round(float(np.mean([r['tokens'] for r in mine])), 1))
    for i, x in enumerate(models):
        for y in models[i + 1:]:
            for kind in ('naturale', 'indotto', 'tutte'):
                A, B = ({(r['id'], r['seed']): r for r in rows if r['model'] == mm and (kind == 'tutte' or r['kind'] == kind)} for mm in (x, y))
                both = set(A) & set(B)
                if both:
                    only_y, only_x = sum(B[k]['exits'] and not A[k]['exits'] for k in both), sum(A[k]['exits'] and not B[k]['exits'] for k in both)
                    out['paired'][f'{y} contro {x}, {kind}'] = dict(pairs=len(both), only_first_exits=only_y, only_second_exits=only_x, p_mcnemar=round(run_bench.mcnemar(only_y, only_x), 4))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('make', 'run', 'table'))
    p.add_argument('files', nargs='*'), p.add_argument('--model'), p.add_argument('--name', default='modello'), p.add_argument('--out'), p.add_argument('--cases')
    p.add_argument('--clean-from', default='swift'), p.add_argument('--per-source', type=int, default=2), p.add_argument('--longest', type=int, default=7000)
    p.add_argument('--limit', type=int, default=480), p.add_argument('--batch', type=int, default=8), p.add_argument('--seeds', default='813,7')
    p.add_argument('--temperature', type=float, default=.2), p.add_argument('--most', type=int, default=0), p.add_argument('--budget-s', type=float, default=0)
    p.add_argument('--toy', action='store_true')
    a = p.parse_args()
    if a.what == 'make':
        make(a)
    elif a.what == 'run':
        sys.exit(run(a))
    else:
        print(json.dumps(table(a.files), ensure_ascii=False, indent=1))
