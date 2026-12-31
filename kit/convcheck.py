#!/usr/bin/env python3
"""Controllo della conversione delle direzioni addestrate nel file sottile, sul modello vero e senza GPU.

Si mettono direzioni a caso in uno strato, in una sola delle due matrici. Il loro effetto sul contributo dell'attenzione di quello
strato si calcola in due modi: con il riferimento a 16 bit sulla CPU (dove le direzioni sono nelle unita' del modello pubblicato) e
con il motore, che legge il file sottile ottenuto da train.py thin. Se la conversione e' giusta i due effetti coincidono, a meno
dell'arrotondamento del file compresso.

    convcheck.py capture --model FILE.zdram --seqs seqs.npz --layers 0,3 --out FILE.npz        (motore di ricerca, un file per volta)
    convcheck.py run --zerodram SORGENTI --repo ukisai/Swift-Qwen4-35B-A3B --work CARTELLA --seqs seqs.npz --norms norms.npz
                     --base qwen4-35b.zdram --swift swift-qwen4-35b.zdram --lab LIBRERIA --out CARTELLA
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def sequences(path, count, length):
    d = np.load(path)
    names = sorted(n for n in d.files if n.startswith('fit__'))[:count]
    return np.stack([d[n][:length].astype('i8') for n in names if len(d[n]) >= length])


def capture(a):
    import calibrate
    layers = [int(l) for l in a.layers.split(',')]
    reader, ids, out = calibrate.Reader(a.model, layers), sequences(a.seqs, a.count, a.length), {}
    for k, s in enumerate(ids):
        with reader.m.session(len(s) + 64) as session:
            _, got = reader.read(session, s)
        for l in layers:
            out[f'x-{l}-{k}'], out[f'o-{l}-{k}'] = got[l]
    np.savez(a.out, **out)


def run(a):
    import torch
    import teacher
    import train
    q = train.reference(a.zerodram, 'cpu')
    store = teacher.Store(a.repo, a.work, a.revision)
    store.get('config.json'), store.get('model.safetensors.index.json')
    files = teacher.Lazy(a.work, store.need)
    out, layers, rank = Path(a.out), [int(l) for l in a.layers.split(',')], a.rank
    out.mkdir(parents=True, exist_ok=True)
    ids = sequences(a.seqs, a.count, a.length)
    model = train.Model(q, files, 'cpu', rank, keep=True, seed=3)
    norms = dict(np.load(a.norms))
    # Il riferimento: gli strati fino all'ultimo provato, tenendo per ognuno ingresso, risultati delle teste (x4) e contributo (gx).
    h, e = model.embed(ids)
    T, before, plain = ids.shape[1], {}, {}

    def forward(i, x, change=None):
        L, got = model.layer(i), {}
        inner = model.seen(i, on=change is not None)

        def seen(k, v):
            v = inner(k, v)
            if k in ('x4', 'gx'):
                got[k] = v
            return v
        net = model.net(T)
        hh, z, w = net.before(L, x, e if L.K is not None else None, seen)
        return hh + net.mixture(z, L, *net.route(z @ L.R))[:, None] * w[..., None], got

    with torch.no_grad():
        for i in range(max(layers) + 1):
            before[i] = h
            new, plain[i] = forward(i, h.float())
            h = new.to(torch.bfloat16)
    cases, report = [], {}
    g = torch.Generator().manual_seed(11)
    for l in layers:
        p = model.params[l]
        for which in ('3', '4'):
            # direzioni a caso nella sola matrice scelta; l'altra resta a zero
            for k in p:
                p[k].data.zero_()
            A, Bm = p['A' + which], p['B' + which]
            A.data = torch.randn(A.shape, generator=g) / A.shape[0]**.5
            Bm.data = torch.randn(Bm.shape, generator=g)
            with torch.no_grad():
                _, got = forward(l, before[l].float(), True)
                size = float((got['gx'] - plain[l]['gx']).norm() / plain[l]['gx'].norm())
                Bm.data *= a.strength / max(size, 1e-9)  # l'effetto vale circa `strength` volte il contributo dello strato
                _, got = forward(l, before[l].float(), True)
            name = f'L{l}m{which}'
            d = {f'{n}-{rank}-{l}': p[k].detach().numpy().astype('d') for n, k in (('da', 'A3'), ('ua', 'B3'), ('do', 'A4'), ('uo', 'B4'))}
            np.savez(out / f'{name}.npz', **d, **norms)
            cases.append((name, l, (got['gx'] - plain[l]['gx']).numpy(), (got['x4'] - plain[l]['x4']).numpy(), plain[l]['gx'].numpy()))
    del model
    # Il motore: una registrazione con il file di Swift e una per ogni file di prova.
    env = dict(os.environ, ZERODRAM_LIBRARY=a.lab)
    cap = lambda model, target: subprocess.run([sys.executable, __file__, 'capture', '--model', str(model), '--seqs', a.seqs, '--layers', a.layers, '--out', str(target),
                                                '--count', str(a.count), '--length', str(a.length)], check=True, env=env)
    cap(a.swift, out / 'cap-swift.npz')
    zero = np.load(out / 'cap-swift.npz')
    sys.path.insert(0, str(Path(a.zerodram) / 'large'))
    import thin as zthin
    base = zthin.Base(a.base)
    place = zthin.order(base, [norms[f'n{i}'] for i in range(base.layers)])
    for name, l, d_gx, d_x4, gx in cases:
        target = Path(a.swift).parent / f'conv-{name}.zdram'
        subprocess.run([sys.executable, str(HERE / 'train.py'), 'thin', '--zerodram', a.zerodram, '--npz', str(out / f'{name}.npz'), '--base', a.base, '--swift', a.swift,
                        '--out', str(target)], check=True)
        cap(target, out / f'cap-{name}.npz')
        one = np.load(out / f'cap-{name}.npz')
        target.unlink()
        n, T = ids.shape
        eng = np.concatenate([one[f'o-{l}-{k}'].astype('d') - zero[f'o-{l}-{k}'].astype('d') for k in range(n)])
        ref = d_gx.astype('d')[:, place]  # nell'ordine delle dimensioni del file
        cos = float((eng * ref).sum() / (np.linalg.norm(eng) * np.linalg.norm(ref) + 1e-30))
        report[name] = dict(layer=l, effect_reference=float(np.linalg.norm(ref) / np.linalg.norm(gx)), effect_engine=float(np.linalg.norm(eng) / np.linalg.norm(gx)),
                            cosine=cos, relative_error=float(np.linalg.norm(eng - ref) / (np.linalg.norm(ref) + 1e-30)),
                            rows_cosine_median=float(np.median((eng * ref).sum(1) / (np.linalg.norm(eng, axis=1) * np.linalg.norm(ref, axis=1) + 1e-30))))
        print(name, json.dumps(report[name]), flush=True)
        (out / 'convcheck.json').write_text(json.dumps(report, indent=1))
    ok = all(v['cosine'] > .9 and .7 < v['effect_engine'] / v['effect_reference'] < 1.4 for v in report.values())
    print('CONVERSIONE GIUSTA' if ok else 'CONVERSIONE DA RIVEDERE')
    return 0 if ok else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('capture', 'run'))
    p.add_argument('--zerodram'), p.add_argument('--repo'), p.add_argument('--revision', default='main'), p.add_argument('--work'), p.add_argument('--seqs'), p.add_argument('--norms')
    p.add_argument('--base'), p.add_argument('--swift'), p.add_argument('--lab'), p.add_argument('--out'), p.add_argument('--model'), p.add_argument('--layers', default='0,3')
    p.add_argument('--rank', type=int, default=4), p.add_argument('--count', type=int, default=6), p.add_argument('--length', type=int, default=256)
    p.add_argument('--strength', type=float, default=.2)
    a = p.parse_args()
    sys.exit(capture(a) if a.what == 'capture' else run(a))
