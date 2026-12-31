"""La catena completa su un modello ibrido sintetico: registra -> stima -> unisce al file "come Swift" -> prova con il motore
standard. Il modello sintetico ha pesi casuali e nessun significato: la prova dice che ogni passaggio fa cio' che la matematica
prevede, non che il metodo migliori un modello vero.

    PYTHONPATH=REPO/python:REPO/tests:KIT python3 tests/check_pipeline.py STANDARD/libzerodram.so LAB/libzerodram.so [RISULTATI.json]
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parent.parent
LAYER = 3  # lo strato che si cambia, matrice 4


def tool(library, *args, capture=False):
    env = dict(os.environ, ZERODRAM_LIBRARY=str(library))
    for k in ('ZD_CAPTURE', 'ZD_CAPTURE_PARTS', 'ZD_CAPTURE_OUT'):
        env.pop(k, None)
    return subprocess.run([sys.executable, str(KIT / ('capture.py' if capture else 'evaluate.py')), *map(str, args)], env=env, check=True,
                          capture_output=True, text=True).stdout


def sequences(seed, count, vocab=1024, length=220):
    """Testi "normali" (token a caso) e "loop": un inizio a caso, poi un segmento breve ripetuto fino alla fine."""
    rng, normal, loops, since = np.random.default_rng(seed), {}, {}, {}
    for i in range(count):
        normal[f'n{i}'] = rng.integers(0, vocab, length)
        start, piece = rng.integers(0, vocab, int(rng.integers(30, 60))), rng.integers(0, vocab, int(rng.integers(5, 12)))
        loops[f'l{i}'] = np.r_[start, np.tile(piece, length)][:length]
        since[f'l{i}'] = len(start) + 3 * len(piece)  # dalla quarta ripetizione in poi e' un loop
    return normal, loops, since


def main(standard, lab, target=None):
    import hybrids
    import capture
    import evaluate
    import fit
    import zdthin
    report = {}
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        base, swift, v2 = d / 'base.zdram', d / 'swift.zdram', d / 'argo-v2.zdram'
        m = hybrids.hybrid(base, seed=21, looks=(0, 1, 0, 0, 1, 0), positions=2048, keys=1, twins=2)
        hybrids.changes(swift, base, m, .3, 32)
        normal, loops, since = sequences(1, 12)       # per stimare
        test_n, test_l, test_since = sequences(2, 6)  # mai usati nella stima
        np.savez(d / 'fit.npz', **normal, **loops), np.savez(d / 'test.npz', **test_n, **test_l)

        # 1. registra ingressi e risultati della matrice 4 dello strato scelto, sul file di partenza
        key = f'{LAYER}:4'
        tool(lab, swift, d / 'fit.npz', d / 'fit', '--parts', key, '--out', capture=True)
        got = capture.load(d / 'fit.bin')[LAYER, 4]
        names, at = list(normal) + list(loops), 0
        XN, ON, XL = [], [], []
        for name in names:  # le righe sono nell'ordine delle sequenze
            n = len(normal[name] if name in normal else loops[name])
            x, o, pos = got['x'][at:at + n], got['out'][at:at + n], got['pos'][at:at + n]
            assert np.array_equal(pos, np.arange(n)), 'le posizioni registrate non sono quelle delle sequenze'
            at += n
            if name in normal:
                XN.append(x), ON.append(o)
            else:
                XN.append(x[:since[name] // 2]), ON.append(o[:since[name] // 2])  # l'inizio di un loop e' testo normale
                XL.append(x[since[name]:])
        XN, ON, XL = np.concatenate(XN), np.concatenate(ON), np.concatenate(XL)
        report['rows'] = dict(normal=int(len(XN)), loop=int(len(XL)), inputs=int(XN.shape[1]), outputs=int(ON.shape[1]))

        # 2. stima: attenuazione del sottospazio da loop
        part, info = fit.attenuation(XN, ON, XL, rank=16, alpha=1., shrink=.02, least=3.)
        report['fit'] = dict(rank=info['rank'], ratios=[round(x, 2) for x in info.get('ratios', [])],
                             predicted_normal_disturbance=info.get('normal_disturbance'), predicted_loop_change=info.get('loop_change'))
        assert part is not None, 'nessuna direzione trovata: il modello sintetico non distingue i loop'

        # 3. unisce: le 32 direzioni del file di partenza restano, le nuove seguono
        old = zdthin.read(swift)
        new = zdthin.merge(old, {(LAYER, 1): part})
        report['sha256'] = new.write(v2)
        report['file'] = dict(bytes=v2.stat().st_size, swift_bytes=swift.stat().st_size, rank=new.rank(LAYER, 1), swift_rank=old.rank(LAYER, 1),
                              old_bits_kept=bool(new.parts[LAYER][1].D16[:, :32].tobytes() == old.parts[LAYER][1].D16.tobytes()))

        # 4. il motore standard apre il file e calcola; il motore di ricerca conferma che allo strato cambiato succede il previsto
        tool(standard, 'states', swift, d / 'test.npz', d / 'a.npz')
        tool(standard, 'states', v2, d / 'test.npz', d / 'b.npz')
        tool(lab, swift, d / 'test.npz', d / 't0', '--parts', key, '--out', capture=True)
        tool(lab, v2, d / 'test.npz', d / 't1', '--parts', key, '--out', capture=True)
        c0, c1 = capture.load(d / 't0.bin')[LAYER, 4], capture.load(d / 't1.bin')[LAYER, 4]
        assert np.array_equal(c0['x'], c1['x'])
        want, real = part.padded().apply(c0['x']), c1['out'].astype('d') - c0['out'].astype('d')
        report['layer_prediction_error'] = float(np.abs(real - want).max() / np.abs(want).max())
        lab_states = dict(np.load(d / 't1.npz'))
        std = dict(np.load(d / 'b.npz'))
        report['standard_equals_lab'] = bool(all(np.array_equal(std[k], lab_states[k + '/hidden']) for k in std))

        # disturbo misurato sui testi nuovi, allo strato cambiato, contro quello previsto
        names, at, dn, dl, en = list(test_n) + list(test_l), 0, [], [], []
        for name in names:
            n = 220
            delta, o = real[at:at + n], c0['out'][at:at + n].astype('d')
            if name in test_n:
                dn.append(delta), en.append(o)
            else:
                dl.append(delta[test_since[name]:])
            at += n
        energy = ((np.concatenate(en) - np.concatenate(en).mean(0))**2).sum(1).mean()
        report['measured_on_new_texts'] = report['measured'] = dict(normal_disturbance=float((np.concatenate(dn)**2).sum(1).mean() / energy), loop_change=float((np.concatenate(dl)**2).sum(1).mean() / energy))

        # 5. effetto sulle probabilita' del prossimo token, con il motore standard
        A, B = dict(np.load(d / 'a.npz')), dict(np.load(d / 'b.npz'))
        os.environ['ZERODRAM_LIBRARY'] = str(standard)
        r = evaluate.compare(swift, A, B)
        report['next_token'] = dict(
            normal=evaluate.summary({k: v for k, v in r.items() if k in test_n}),
            loop=evaluate.summary({k: v for k, v in r.items() if k in test_l}, lambda name: slice(test_since[name], None)),
            before_loop=evaluate.summary({k: v for k, v in r.items() if k in test_l}, lambda name: slice(0, test_since[name] // 2)))
    # Che cosa deve valere sempre: il file si apre, le direzioni vecchie restano, allo strato cambiato succede il previsto, e il
    # disturbo previsto sul testo normale e' quello misurato su testo normale nuovo. Che i loop NUOVI cambino piu' del testo
    # normale non e' richiesto qui: in un modello a pesi casuali ogni loop vive nelle direzioni dei suoi token, e non c'e' ragione
    # che dodici loop dicano qualcosa del tredicesimo. Il numero resta nel rapporto perche' e' il rischio da controllare sul
    # modello vero: senza scenari di loop tenuti da parte, una stima cosi' sembra funzionare e non generalizza.
    ok = (report['layer_prediction_error'] < 1e-5 and report['standard_equals_lab'] and report['file']['old_bits_kept']
          and report['fit']['predicted_loop_change'] > 3 * report['fit']['predicted_normal_disturbance']
          and abs(report['measured']['normal_disturbance'] - report['fit']['predicted_normal_disturbance']) < .5 * report['fit']['predicted_normal_disturbance'])
    report['generalizes_to_new_loops'] = bool(report['measured']['loop_change'] > 3 * report['measured']['normal_disturbance'])
    report['ok'] = bool(ok)
    text = json.dumps(report, indent=1)
    print(text)
    if target:
        Path(target).write_text(text + '\n')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:4]))
