"""Confronto di due modelli sulle stesse sequenze di token, con il motore standard: quanto si allontanano le probabilita' del
prossimo token (divergenza KL su tutto il vocabolario) e quante volte il token piu' probabile resta lo stesso.

    PYTHONPATH=REPO/python python3 evaluate.py states MODELLO.zdram SEQUENZE.npz STATI.npz      # gli stati finali di ogni token
    PYTHONPATH=REPO/python python3 evaluate.py compare MODELLO.zdram A.npz B.npz [--json F]    # A: riferimento

Le sequenze sono lette cosi' come sono (teacher forcing): non si genera testo, quindi i due modelli vedono gli stessi token.
"""
import argparse
import json
import sys

import numpy as np


def states(model, sequences, threads=None, memory=0, rows=32):
    """{nome: stati finali [token, dim]}"""
    import zerodram as zd
    out = {}
    with zd.Model(model, threads, memory=memory) as m:
        for name, ids in sequences.items():
            ids = np.asarray(ids, 'i8')
            with m.session(max(2048, len(ids) + 64)) as s:
                out[name] = np.concatenate([zd.run([(s, ids[i:i + rows])])[0] for i in range(0, len(ids), rows)])
    return out


def log_probabilities(scores):
    s = np.asarray(scores, 'd')
    s = s - s.max(-1, keepdims=True)
    return s - np.log(np.exp(s).sum(-1, keepdims=True))


def compare(model, A, B, chunk=8, threads=None, memory=0):
    """Per ogni sequenza e posizione: KL(A || B) e se il primo token coincide. model: un file con la stessa tabella dei token dei
    due (quello base o uno sottile: la tabella non cambia). Restituisce {nome: dict(kl [n], same [n], first_a [n], first_b [n])}."""
    import zerodram as zd
    out = {}
    with zd.Model(model, threads, memory=memory) as m:
        for name in A:
            a, b = A[name], B[name]
            assert a.shape == b.shape, name
            kl, fa, fb = [], [], []
            for i in range(0, len(a), chunk):
                la, lb = log_probabilities(m.scores(a[i:i + chunk])), log_probabilities(m.scores(b[i:i + chunk]))
                kl.append((np.exp(la) * (la - lb)).sum(1))
                fa.append(la.argmax(1)), fb.append(lb.argmax(1))
            kl, fa, fb = (np.concatenate(v) for v in (kl, fa, fb))
            out[name] = dict(kl=kl, same=fa == fb, first_a=fa, first_b=fb)
    return out


def summary(result, select=None):
    """Media della KL e quota di primi token uguali, su tutte le posizioni o su quelle scelte: select(nome) -> indici o maschera."""
    kl, same = [], []
    for name, r in result.items():
        at = slice(None) if select is None else select(name)
        kl.append(r['kl'][at]), same.append(r['same'][at])
    kl, same = np.concatenate(kl), np.concatenate(same)
    return dict(positions=int(len(kl)), kl_mean=float(kl.mean()) if len(kl) else None, kl_median=float(np.median(kl)) if len(kl) else None,
                kl_p95=float(np.quantile(kl, .95)) if len(kl) else None, same_first=float(same.mean()) if len(kl) else None)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('states', 'compare')), p.add_argument('model'), p.add_argument('a'), p.add_argument('b')
    p.add_argument('--json'), p.add_argument('--threads', type=int), p.add_argument('--memory', type=int, default=0)
    a = p.parse_args()
    if a.what == 'states':
        d = np.load(a.a)
        np.savez_compressed(a.b, **states(a.model, {k: d[k] for k in d.files}, a.threads, a.memory))
    else:
        A, B = np.load(a.a), np.load(a.b)
        r = compare(a.model, {k: A[k] for k in A.files}, {k: B[k] for k in B.files}, threads=a.threads, memory=a.memory)
        s = summary(r)
        print(json.dumps(s))
        if a.json:
            json.dump(dict(summary=s, sequences={k: dict(kl=v['kl'].tolist(), same=v['same'].tolist()) for k, v in r.items()}), open(a.json, 'w'))
