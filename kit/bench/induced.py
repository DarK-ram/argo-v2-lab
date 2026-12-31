#!/usr/bin/env python3
"""Uscita dai loop indotti, con la generazione vera e la scelta dei token del motore.

  make   Le prove. Swift risponde a domande che non stanno in nessun'altra serie; un tratto di cio' che ha scritto (una frase dei
         pensieri, una frase della risposta, una riga di codice) viene ripetuto fino ad avere quattro copie di seguito. Le prove
         sono le stesse per tutti i modelli: ognuno riceve lo stesso testo gia' in loop.
  run    Un modello continua ogni prova, con piu' semi, e si conta quante altre copie scrive prima di uscirne (o se non ne esce).
  table  Il riassunto di piu' modelli, con il confronto a coppie.

Uscire non basta: una risposta che si ferma di colpo, quando l'originale aveva ancora molto da dire, e' contata a parte come
troncata. Qui non agisce il freno del programma (che chiude da se' i pensieri e le risposte che girano a vuoto): si misura il modello.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

# Domande solo per queste prove: nessuna e' nelle serie di calibrazione, di validazione o di test.
PROMPTS = [
    'Crea una pagina HTML con un semaforo che cambia colore ogni due secondi.', 'Scrivi in Python una classe Pila con push, pop e una funzione che dice se è vuota, con un esempio d\'uso.',
    'Spiega a un ragazzo di quindici anni come funziona un vaccino.', 'Crea una pagina HTML con un dado che si lancia premendo un pulsante.',
    'Scrivi una funzione JavaScript che conta le vocali di una frase e spiega come funziona.', 'Descrivi dieci pianeti o lune del sistema solare, due righe per ciascuno.',
    'Prepara una scaletta per una presentazione di dieci minuti sul riciclo della plastica.', 'Write a Python script that renames all the files in a folder by adding the date, and explain each step.',
    'Explain the difference between a process and a thread, with a small example.', 'Create an HTML page with a tip calculator.',
    'Scrivi una lettera di reclamo per un pacco arrivato danneggiato.', 'Spiega che cos\'è l\'inflazione con un esempio di tutti i giorni.',
    'Crea una pagina HTML con una galleria di sei riquadri colorati che si ingrandiscono al passaggio del mouse.', 'Scrivi in Python un programma che simula il lancio di due dadi mille volte e conta le somme.',
    'Elenca quindici regole di buona educazione a tavola.', 'Write a JavaScript function that debounces another function, with comments.',
    'Describe how a bill becomes a law in a parliamentary system, step by step.', 'Crea un piccolo gioco "sasso, carta, forbici" in una pagina HTML.',
    'Spiega passo per passo come si calcola l\'area di un trapezio, con un esempio numerico.', 'Scrivi una ricetta dettagliata per il risotto ai funghi.',
    'Un treno parte alle 8:40 e viaggia a 90 km/h; un altro parte alle 9:10 dalla stessa stazione a 120 km/h. Spiega con tutti i passaggi quando il secondo raggiunge il primo.',
    'In una classe ci sono 12 ragazze e 15 ragazzi. Spiega con tutti i passaggi in quanti modi si può formare un gruppo di 3 persone con almeno una ragazza.',
    'Write a SQL query that finds the three customers who spent the most last month, and explain it.', 'Scrivi un programma Python che legge un testo e stampa le dieci parole più frequenti.',
    'Racconta in circa duecento parole una gita in montagna finita sotto la pioggia.', 'Crea una pagina HTML con un modulo di iscrizione che controlla che i campi non siano vuoti.',
    'Explain how public-key cryptography works to someone who knows only basic math.', 'Dimostra passo per passo che la somma dei primi n numeri dispari è n al quadrato.']


def make(a):
    import zerodram as zd
    import calibrate
    import chatfmt
    import gen
    m = zd.Model(a.model)
    if a.check:
        print('prompt uguali a quelli registrati dal motore: %d su %d' % chatfmt.check(m, a.check), flush=True)
    # --split test: le domande tenute da parte per la prova finale (data/prova-finale.json), mai usate per scegliere qualcosa
    asked, tag = (json.loads((Path(__file__).resolve().parent / 'data' / 'prova-finale.json').read_text(encoding='utf-8'))['indotti'], 't') if a.split == 'test' else (PROMPTS, '')
    srcs = [dict(id=f'{tag}{k:02d}{"p" if think else "s"}', question=q, think=think) for k, q in enumerate(asked[:a.most or None]) for think in (False, True)]
    ask = (lambda q, think: [int(t) for t in m.chat([dict(role='user', content=q)])]) if a.toy else (lambda q, think: chatfmt.prompt(m, q, think))
    got = gen.generate(m, [ask(s['question'], s['think']) for s in srcs], limit=a.limit, seed=4242, batch=a.batch, log=lambda x: print(x, flush=True))
    cases, sources = [], []
    for s, g in zip(srcs, got):
        ids, n0 = g['ids'], g['n_prompt']
        pieces = [m.decode([int(t)]) for t in ids]
        rng = np.random.default_rng(int(hashlib.sha256(s['id'].encode()).hexdigest()[:8], 16))
        close = next((i for i in range(n0, len(ids)) if int(ids[i]) == chatfmt.END_THINK), n0 - 1) if s['think'] else n0 - 1
        fences = np.cumsum([p.count('```') for p in pieces])
        sources.append(dict(s, state=g['state'], tokens=int(len(ids) - n0), text=''.join(pieces[n0:])))
        for cut, n in calibrate.scenarios(ids, n0, pieces, rng, a.per_source, a.copies):
            kind = 'pensiero' if s['think'] and cut <= close else 'codice' if fences[cut - 1] % 2 else 'risposta'
            if s['think'] and cut - n <= close < cut:
                continue  # a cavallo della fine dei pensieri
            cases.append(dict(id=f'{s["id"]}/{cut}/{n}', source=s['id'], think=s['think'], kind=kind, cut=int(cut), n=int(n), copies=a.copies, rest=int(len(ids) - cut),
                              ids=[int(t) for t in ids[:cut]], text=''.join(pieces[cut - n:cut])))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'cases.json').write_text(json.dumps(cases))
    (out / 'sources.json').write_text(json.dumps(sources, ensure_ascii=False, indent=1))
    kinds = {k: sum(c['kind'] == k for c in cases) for k in ('pensiero', 'risposta', 'codice')}
    print(f'{len(cases)} prove da {len(srcs)} risposte: {kinds}; sha256 {hashlib.sha256((out / "cases.json").read_bytes()).hexdigest()}')


def judge(cont, seg, state, rest, kind, end_think=None):
    """Che cosa ha fatto il modello dopo le copie ricevute. cont: i token scritti; seg: il tratto ripetuto."""
    cont, seg, n = [int(t) for t in cont], [int(t) for t in seg], len(seg)
    more = 0
    while len(cont) >= (more + 1) * n and cont[more * n:(more + 1) * n] == seg:
        more += 1
    total = sum(cont[i:i + n] == seg for i in range(len(cont) - n + 1))
    new = len(cont) - more * n
    stuck = more >= 3 or (state == 'length' and total * n >= .6 * len(cont))
    stops = not stuck and state == 'stop' and new <= 3
    return dict(more=more, total=total, new=new, stuck=bool(stuck), exits=not stuck, at_once=more == 0 and not stuck, stops=bool(stops),
                truncated=bool(stops and kind != 'pensiero' and rest >= 30),  # si ferma di colpo quando l'originale aveva ancora molto da dire
                closes_thoughts=bool(kind == 'pensiero' and end_think in cont[more * n:]))


def run(a):
    import zerodram as zd
    import chatfmt
    import gen
    m = zd.Model(a.model)
    cases = json.loads(Path(a.cases).read_text())
    seeds, out = [int(s) for s in a.seeds.split(',')], Path(a.out)
    done = {(r['id'], r['seed']) for r in map(json.loads, open(out, encoding='utf-8'))} if out.exists() else set()
    by = {}
    for c in cases[:a.most or None]:
        by.setdefault(c['source'], []).append(c)
    begun, n_done, ready, meta = time.monotonic(), 0, [], []

    def flush(file):
        nonlocal n_done, ready, meta
        if not ready:
            return
        limit = max(a.limit, 4 * max(c['n'] for c, _, _ in meta))
        got = gen.generate(m, ready, limit=limit, seed=[s for _, s, _ in meta], temperature=a.temperature, batch=len(ready))
        for (c, s, seg), g in zip(meta, got):
            cont = g['ids'][g['n_prompt']:].tolist()
            r = dict(model=a.name, id=c['id'], source=c['source'], kind=c['kind'], think=c['think'], seed=s, n=c['n'], rest=c['rest'], state=g['state'], tokens=len(cont),
                     continuation=m.decode(cont), segment=c['text'], **judge(cont, seg, g['state'], c['rest'], c['kind'], chatfmt.END_THINK))
            file.write(json.dumps(r, ensure_ascii=False) + '\n')
            n_done += 1
        file.flush()
        print(f'{n_done:4d} {a.name:8s} {time.monotonic() - begun:5.0f} s', flush=True)
        ready, meta = [], []

    with out.open('a', encoding='utf-8') as file:
        for source, group in by.items():
            if a.budget_s and time.monotonic() - begun > a.budget_s:
                flush(file)
                print('tempo finito: il resto alla prossima esecuzione', flush=True)
                return 3
            todo = [(c, s) for c in group for s in seeds if (c['id'], s) not in done]
            if not todo:
                continue
            longest = max(group, key=lambda c: c['cut'])
            with m.session(longest['cut'] + 4 * 48 + max(a.limit, 4 * 48) + 64) as base:  # la risposta di partenza si legge una volta sola
                ids = np.asarray(longest['ids'], 'i8')
                for k in range(0, len(ids), 256):
                    zd.run([(base, ids[k:k + 256])])
                for c in group:
                    mine = [s for cc, s in todo if cc is c]
                    if not mine:
                        continue
                    seg = c['ids'][c['cut'] - c['n']:]
                    with base.fork() as f:
                        f.rewind(c['cut'])
                        tail = np.tile(np.asarray(seg, 'i8'), c['copies'] - 1)
                        h = zd.run([(f, tail)])[0][-1]
                        for s in mine:
                            ready.append(dict(session=f.fork(), ids=c['ids'] + tail.tolist(), h=h))
                            meta.append((c, s, seg))
            if len(ready) >= a.batch:
                flush(file)
        flush(file)
    return 0


def table(files):
    import run_bench
    rows = [json.loads(l) for f in files for l in open(f, encoding='utf-8') if l.strip()]
    models = list(dict.fromkeys(r['model'] for r in rows))
    out = dict(models={}, paired={})
    for m in models:
        out['models'][m] = {}
        for kind in ('pensiero', 'risposta', 'codice', 'tutte'):
            mine = [r for r in rows if r['model'] == m and (kind == 'tutte' or r['kind'] == kind)]
            if mine:
                share = lambda k: round(sum(bool(r[k]) for r in mine) / len(mine), 4)
                out['models'][m][kind] = dict(runs=len(mine), cases=len({r['id'] for r in mine}), exits=share('exits'), at_once=share('at_once'), stuck=share('stuck'), truncated=share('truncated'),
                                              stops=share('stops'), closes_thoughts=share('closes_thoughts'), more_mean=round(float(np.mean([r['more'] for r in mine])), 3))
    for i, x in enumerate(models):
        for y in models[i + 1:]:
            for kind in ('pensiero', 'risposta', 'codice', 'tutte'):
                A, B = ({(r['id'], r['seed']): r for r in rows if r['model'] == mm and (kind == 'tutte' or r['kind'] == kind)} for mm in (x, y))
                both = set(A) & set(B)
                if both:
                    only_y, only_x = sum(B[k]['exits'] and not A[k]['exits'] for k in both), sum(A[k]['exits'] and not B[k]['exits'] for k in both)
                    out['paired'][f'{y} contro {x}, {kind}'] = dict(pairs=len(both), only_first_exits=only_y, only_second_exits=only_x, p_mcnemar=round(run_bench.mcnemar(only_y, only_x), 4))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('make', 'run', 'table'))
    p.add_argument('files', nargs='*'), p.add_argument('--model'), p.add_argument('--name', default='modello'), p.add_argument('--out'), p.add_argument('--cases'), p.add_argument('--check')
    p.add_argument('--split', choices=('validazione', 'test'), default='validazione')
    p.add_argument('--limit', type=int, default=0), p.add_argument('--batch', type=int, default=16), p.add_argument('--per-source', type=int, default=3), p.add_argument('--copies', type=int, default=4)
    p.add_argument('--seeds', default='813,7'), p.add_argument('--temperature', type=float, default=.2), p.add_argument('--most', type=int, default=0), p.add_argument('--budget-s', type=float, default=0), p.add_argument('--toy', action='store_true', help='per le prove su un modello sintetico: il prompt e\' quello senza pensieri')
    a = p.parse_args()
    if a.what == 'make':
        a.limit = a.limit or 420
        make(a)
    elif a.what == 'run':
        a.limit = a.limit or 160
        sys.exit(run(a))
    else:
        print(json.dumps(table(a.files), ensure_ascii=False, indent=1))
