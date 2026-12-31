"""Attivazioni dal motore di ricerca (ZeroDRAM + lab/capture.patch): gli ingressi delle matrici 3 e 4 degli strati scelti, cioe'
esattamente cio' che un file ZDTHIN01 moltiplica per D, piu' lo stato finale di ogni token e i suoi token piu' probabili.

    ZERODRAM_LIBRARY=LAB/libzerodram.so PYTHONPATH=REPO/python python3 capture.py MODELLO.zdram SEQUENZE.npz USCITA \\
        --parts 39:4,38:4 [--out] [--top 16] [--threads N] [--memory BYTE]

SEQUENZE.npz: un vettore di numeri di token per ogni chiave (una conversazione ciascuno). Scrive USCITA.bin (le attivazioni) e
USCITA.npz (per ogni chiave: hidden, top_tokens, top_scores). `load(USCITA.bin)` le rilegge.
"""
import argparse
import os
import struct
import sys

import numpy as np

MAGIC = 0x4F475241  # "ARGO"


def records(path):
    """Le registrazioni una dopo l'altra: (strato, matrice, posizioni [n], token [n], x [n, k], risultati [n, colonne] o None)."""
    with open(path, 'rb') as f:
        while True:
            head = f.read(32)
            if not head:
                return
            magic, l, i, n, k, columns, out, _ = struct.unpack('<8i', head)
            if magic != MAGIC or len(head) != 32:
                raise ValueError('non e\' un file di attivazioni, o e\' troncato')
            at = np.frombuffer(f.read(8 * n), '<i4').reshape(n, 2)
            x = np.frombuffer(f.read(4 * n * k), '<f4').reshape(n, k)
            o = np.frombuffer(f.read(4 * n * columns), '<f4').reshape(n, columns) if out else None
            yield l, i, at[:, 0], at[:, 1], x, o


def load(path):
    """{(strato, matrice): dict(pos, token, x, out)} con le righe nell'ordine in cui il motore le ha calcolate."""
    parts = {}
    for l, i, pos, token, x, o in records(path):
        p = parts.setdefault((l, i), dict(pos=[], token=[], x=[], out=[]))
        p['pos'].append(pos), p['token'].append(token), p['x'].append(x)
        if o is not None:
            p['out'].append(o)
    return {k: {name: np.concatenate(v) if v else None for name, v in p.items()} for k, p in parts.items()}


def run(model, sequences, target, parts='', out=False, top=16, threads=None, memory=0, rows=32):
    """Fa leggere al modello ogni sequenza in una conversazione nuova, `rows` token per passata, e registra."""
    if os.path.exists(target + '.bin'):
        raise FileExistsError(target + '.bin')
    os.environ['ZD_CAPTURE'], os.environ['ZD_CAPTURE_PARTS'], os.environ['ZD_CAPTURE_OUT'] = target + '.bin', parts, '1' if out else '0'
    import zerodram as zd  # dopo le variabili: il motore le legge alla prima passata
    result = {}
    with zd.Model(model, threads, memory=memory) as m:
        for name, ids in sequences.items():
            ids = np.asarray(ids, 'i8')
            with m.session(max(2048, len(ids) + 64)) as s:
                h = np.concatenate([zd.run([(s, ids[i:i + rows])])[0] for i in range(0, len(ids), rows)])
            tokens, scores = m.select(h, top, True)
            result[name + '/hidden'], result[name + '/top_tokens'], result[name + '/top_scores'] = h, tokens, scores
    np.savez_compressed(target + '.npz', **result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('model'), p.add_argument('sequences'), p.add_argument('target')
    p.add_argument('--parts', default=''), p.add_argument('--out', action='store_true'), p.add_argument('--top', type=int, default=16)
    p.add_argument('--threads', type=int), p.add_argument('--memory', type=int, default=0), p.add_argument('--rows', type=int, default=32)
    a = p.parse_args()
    if 'ZERODRAM_LIBRARY' not in os.environ:
        sys.exit('indica il motore di ricerca con ZERODRAM_LIBRARY (lab/build_lab.sh)')
    d = np.load(a.sequences)
    run(a.model, {k: d[k] for k in d.files}, a.target, a.parts, a.out, a.top, a.threads, a.memory, a.rows)
    print(a.target + '.bin', os.path.getsize(a.target + '.bin'), 'byte')
