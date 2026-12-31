"""Prova del motore di ricerca su un modello ibrido sintetico, contro il motore standard:

1. senza registrare, il motore di ricerca da' gli stessi bit del motore standard, con e senza file sottile;
2. gli ingressi registrati sono quelli giusti: per un file sottile che cambia una sola matrice, la differenza tra i risultati
   registrati con e senza il file e' ((x D) unit + base) U calcolato da zdthin con gli x registrati;
3. lo stato finale previsto dal motore standard con quel file cambia come ci si aspetta (i file sono gli stessi).

    PYTHONPATH=REPO/python:REPO/tests:KIT python3 tests/check_capture.py STANDARD/libzerodram.so LAB/libzerodram.so
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CHILD = r'''
import json, os, sys
import numpy as np
import zerodram as zd
model, ids, out = sys.argv[1], np.load(sys.argv[2]), sys.argv[3]
with zd.Model(model, 2) as m, m.session(600) as s:
    h = np.concatenate([zd.run([(s, ids[i:i + 40])])[0] for i in range(0, len(ids), 40)])
np.save(out, h)
'''


def child(library, model, ids, out, capture=None, parts='', results=False):
    env = dict(os.environ, ZERODRAM_LIBRARY=str(library))
    for k in ('ZD_CAPTURE', 'ZD_CAPTURE_PARTS', 'ZD_CAPTURE_OUT'):
        env.pop(k, None)
    if capture:
        env.update(ZD_CAPTURE=str(capture), ZD_CAPTURE_PARTS=parts, ZD_CAPTURE_OUT='1' if results else '0')
    subprocess.run([sys.executable, '-c', CHILD, str(model), str(ids), str(out)], env=env, check=True)
    return np.load(out)


def main(standard, lab):
    import hybrids
    import zdthin
    import capture
    from test_engine import tokens
    from zerodram.convert import lift
    report = {}
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        base = d / 'base.zdram'
        m = hybrids.hybrid(base, seed=11, looks=(0, 1, 0, 0), positions=2048)
        np.save(d / 'ids.npy', tokens(11, 130))
        ids = d / 'ids.npy'
        # un file "come Swift" e il motore standard contro quello di ricerca, senza registrare
        swift = d / 'swift.zdram'
        hybrids.changes(swift, base, m, .3, 32)
        for name, file in ('base', base), ('thin', swift):
            a, b = child(standard, file, ids, d / 'a.npy'), child(lab, file, ids, d / 'b.npy')
            report[f'same_bits_{name}'] = bool(np.array_equal(a, b))
        # registrando: i risultati non cambiano
        b = child(lab, swift, ids, d / 'b.npy', d / 'all.bin', '', True)
        report['same_bits_while_recording'] = bool(np.array_equal(child(standard, swift, ids, d / 'a.npy'), b))
        got = capture.load(d / 'all.bin')
        report['parts_recorded'] = sorted(f'{l}:{i}' for l, i in got)
        report['rows_recorded'] = {f'{l}:{i}': int(len(v['x'])) for (l, i), v in got.items()}
        # una sola matrice cambiata: strato 2, matrice 4 (come Argo v1 sull'ultimo strato), e strato 1, matrice 3
        errors = {}
        for layer, j in ((2, 1), (1, 0), (3, 1)):
            k, n = m['layers'][layer]['m'][3 + j][0].shape
            rng = np.random.default_rng(layer * 2 + j)
            D, U, bias = rng.normal(size=(k, 9)) / k**.5, rng.normal(size=(9, n)) * .3, rng.normal(size=9) * .1
            U[:, m['layers'][layer]['m'][3 + j][2] == 0] = 0
            part = zdthin.Part.make(D / lift(*m['layers'][layer]['half'][(2, 8)[j]:][:2]), U, bias)
            one = zdthin.Thin(len(m['layers']), zdthin.read(swift).model, base.name)
            one.parts[layer][j] = part
            file = d / f'one-{layer}-{j}.zdram'
            one.write(file)
            key = f'{layer}:{3 + j}'
            child(lab, base, ids, d / 'h0.npy', d / f'c0-{layer}-{j}.bin', key, True)
            h1 = child(lab, file, ids, d / 'h1.npy', d / f'c1-{layer}-{j}.bin', key, True)
            c0, c1 = capture.load(d / f'c0-{layer}-{j}.bin')[layer, 3 + j], capture.load(d / f'c1-{layer}-{j}.bin')[layer, 3 + j]
            assert np.array_equal(c0['x'], c1['x']) and np.array_equal(c0['pos'], c1['pos']), 'prima della matrice cambiata tutto deve essere uguale'
            want, real = part.padded().apply(c0['x']), c1['out'].astype('d') - c0['out'].astype('d')
            size = np.abs(want).max()
            errors[key] = dict(rows=int(len(want)), inputs=int(k), outputs=int(n), largest_change=float(size),
                               largest_error_relative=float(np.abs(real - want).max() / size))
            # e il motore standard, con lo stesso file, da' gli stessi stati finali del motore di ricerca
            errors[key]['standard_same_bits'] = bool(np.array_equal(child(standard, file, ids, d / 'h2.npy'), h1))
        report['one_matrix'] = errors
    ok = (report['same_bits_base'] and report['same_bits_thin'] and report['same_bits_while_recording']
          and all(e['largest_error_relative'] < 1e-5 and e['standard_same_bits'] for e in errors.values()))
    report['ok'] = bool(ok)
    print(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:3]))
