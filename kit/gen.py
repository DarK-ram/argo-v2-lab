"""Generazione a lotti con la libreria del motore: piu' conversazioni avanzano di un token nella stessa passata sui pesi.

La scelta del token ricalca `choose` di src/scheduler.cpp (temperatura, top-p sui top-k migliori, un tempo d'arrivo per token
ricavato da seme e posizione): a parita' di seme il risultato non dipende da quante conversazioni girano insieme.
Qui non ci sono i controlli che il programma aggiunge intorno alla generazione (limite ai pensieri, arresto dei giri a vuoto):
`rounds` permette di fermare da soli i testi che girano in tondo, con la stessa regola del motore.

    python3 gen.py bench --model FILE.zdram [--batches 1,2,4,8,16] [--tokens 40]     quanti token al secondo, lotto per lotto
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'bench'))

M64 = (1 << 64) - 1


def mix(seed, n):
    z = (seed + 0x9E3779B97F4A7C15 * (n + 1)) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def choose(ids, scores, seed, position, temperature=.2, top_p=.9):
    """Il prossimo token tra i migliori, gia' in ordine. Come il motore: ogni token estrae un tempo, piu' breve quanto piu' pesa."""
    if temperature <= 0:
        return int(ids[0])
    w = [math.exp((float(s) - float(scores[0])) / temperature) for s in scores]
    total, part, n = sum(w), 0., 0
    while n < len(w) and (not n or part < top_p * total):
        part += w[n]
        n += 1
    here, best, first = mix(seed & M64, position), -1., 0
    for i in range(n):
        u = (mix(here, int(ids[i])) >> 11) * 2.0**-53
        speed = w[i] / -math.log(u) if 0 < u < 1 else 0.
        if speed > best:
            best, first = speed, i
    return int(ids[first])


def ends(model, cache={}):
    """Dice se un token chiude il testo. Per i modelli senza canali il motore si ferma a qualunque token speciale (Text::next),
    cioe' a quelli che non danno testo."""
    known = cache.setdefault(id(model), {})

    def end(t):
        if t not in known:
            known[t] = not model.decode_bytes([t])
        return known[t]
    return end


def generate(model, prompts, limit=256, seed=813, temperature=.2, top_p=.9, top_k=40, batch=8, stop=None, rounds=False, budget_s=0, on_done=None, log=None):
    """prompts: liste di token (il prompt intero di ogni conversazione). limit e seed: un numero, o uno per conversazione.

    Restituisce per ogni conversazione dict(ids=tutti i token, n_prompt, state: stop|length|round|budget). on_done(i, r) arriva appena una finisce."""
    import zerodram as zd
    from loops import circles
    end = ends(model) if stop is None else set(stop).__contains__
    per = lambda v, i: v[i] if isinstance(v, (list, tuple, np.ndarray)) else v
    queue, active, out, begun, passes, written = list(range(len(prompts))), [], [None] * len(prompts), time.monotonic(), 0, 0

    def finish(a, state):
        a['s'].close()
        out[a['i']] = dict(ids=np.asarray(a['ids'], 'i8'), n_prompt=a['n'], state=state)
        if on_done:
            on_done(a['i'], out[a['i']])

    while queue or active:
        late = budget_s and time.monotonic() - begun > budget_s
        while queue and len(active) < batch and not late:  # una nuova conversazione legge il suo prompt, 256 token per passata
            i = queue.pop(0)
            if isinstance(prompts[i], dict):  # gia' letta: dict(session, ids, h), per continuare da un punto preparato da chi chiama
                active.append(dict(i=i, s=prompts[i]['session'], ids=[int(t) for t in prompts[i]['ids']], n=len(prompts[i]['ids']), h=prompts[i]['h']))
                continue
            ids = [int(t) for t in prompts[i]]
            s = model.session(len(ids) + per(limit, i) + 16)
            for k in range(0, len(ids), 256):
                h = zd.run([(s, np.asarray(ids[k:k + 256], 'i8'))])[0][-1]
            active.append(dict(i=i, s=s, ids=ids, n=len(ids), h=h))
        if late:
            for a in active:
                finish(a, 'budget')
            for i in queue:
                ids = prompts[i]['ids'] if isinstance(prompts[i], dict) else prompts[i]
                out[i] = dict(ids=np.asarray(ids, 'i8'), n_prompt=len(ids), state='budget')
            break
        tokens, scores = model.select(np.stack([a['h'] for a in active]), top_k, exact=False)
        still = []
        for a, t, sc in zip(active, tokens, scores):
            x = choose(t, sc, per(seed, a['i']), len(a['ids']), temperature, top_p)
            a['ids'].append(x)
            made = len(a['ids']) - a['n']
            if end(x):
                a['ids'].pop()
                finish(a, 'stop')
            elif made >= per(limit, a['i']):
                finish(a, 'length')
            elif rounds and made >= 200 and made % 16 == 0 and circles(a['ids'][a['n']:], None, 200, 3):
                finish(a, 'round')
            else:
                still.append(a)
        active = still
        if active:
            hidden = zd.run([(a['s'], np.asarray(a['ids'][-1:], 'i8')) for a in active])
            for a, h in zip(active, hidden):
                a['h'] = h[0]
            passes, written = passes + 1, written + len(active)
            if log and passes % 50 == 0:
                log(f'{passes} passate, {written} token, {written / (time.monotonic() - begun):.1f} token/s, {len(active)} in corso, {len(queue)} in attesa')
    return out


def bench(a):
    """Token al secondo al variare del numero di conversazioni per passata, sul modello vero."""
    import zerodram as zd
    m = zd.Model(a.model, memory=a.memory)
    questions = ['Spiega in dieci righe come funziona un motore a scoppio.', 'Write a Python function that checks whether a string is a palindrome, with comments.',
                 'Racconta in breve la storia di Roma antica.', 'Descrivi il ciclo dell\'acqua.', 'Explain what a hash map is.', 'Scrivi una pagina HTML con un titolo e tre paragrafi.',
                 'Elenca dieci capitali europee con una frase ciascuna.', 'Spiega la differenza tra una lista e una tupla in Python.']
    prompts = [m.chat([dict(role='user', content=q)]) for q in questions]
    report = dict(model=str(a.model), tier=m.tier, rows=[])
    for b in (int(x) for x in a.batches.split(',')):
        use = [prompts[i % len(prompts)] for i in range(b)]
        t0 = time.monotonic()
        got = generate(m, use, limit=a.tokens, seed=list(range(11, 11 + b)), batch=b)
        t = time.monotonic() - t0
        made = sum(len(g['ids']) - g['n_prompt'] for g in got)
        row = dict(batch=b, seconds=round(t, 2), tokens=made, tokens_per_second=round(made / t, 2), states=[g['state'] for g in got])
        report['rows'].append(row)
        print(json.dumps(row), flush=True)
        if b == 1:
            report['sample'] = m.decode(got[0]['ids'][got[0]['n_prompt']:])
    if a.out:
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('bench',))
    p.add_argument('--model', required=True), p.add_argument('--batches', default='1,2,4,8,16'), p.add_argument('--tokens', type=int, default=40)
    p.add_argument('--memory', type=int, default=0), p.add_argument('--out')
    bench(p.parse_args())
