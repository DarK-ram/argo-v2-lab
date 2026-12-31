"""Verso l'insegnante a 16 bit, senza gradienti.

Il file compresso (3 bit per peso) si scosta dal modello a piena precisione. Per ogni strato si confronta, sugli stessi token, cio'
che l'attenzione aggiunge allo stato nello studente (il risultato della matrice 4, registrato dal motore di ricerca) con cio' che
aggiunge nell'insegnante (kit/teacher.py), e si stima la correzione di rango ridotto che dagli ingressi della matrice prevede la
differenza. Gli strati si correggono a blocchi, dal primo all'ultimo: ogni blocco viene registrato con i precedenti gia' corretti.

  sequenze  le sequenze per l'insegnante: sorgenti di calibrazione e, per quelle "eval", i loop indotti
  giro      un blocco di strati: registra, confronta con l'insegnante, stima le parti (in un processo a parte per ogni blocco)
  giri      tutti i blocchi in fila, scegliendo per ogni strato la variante che riduce di piu' l'errore su sorgenti tenute da parte
  righe     un modello contro l'insegnante sulle sorgenti "eval": distanza delle probabilita', stesso primo token, uscita dai loop
  misura    piu' modelli, uno per processo, e l'insegnante stesso nei punti in cui un loop puo' continuare
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'bench'))
import calibrate  # noqa: E402
import fit  # noqa: E402


# ---------------------------------------------------------------------------------------------------- sequenze
def sequences(a):
    reader, seqs, order, scen = calibrate.Reader(a.model, ()), {}, [], []
    for part in ('fit', 'eval'):
        for m, ids in calibrate.sources(a.data, part):
            seqs[calibrate.key(m['id'])] = ids.astype('i4')
            order.append(calibrate.key(m['id']))
    for m, ids in calibrate.sources(a.data, 'eval'):
        for cut, n in calibrate.plan(reader, m, ids, a.copies, a.per_source):
            k = f'scn__{calibrate.key(m["id"])}__{cut}__{n}'
            seqs[k] = np.concatenate([ids[:cut], np.tile(ids[cut - n:cut], a.copies - 1)]).astype('i4')
            order.append(k)
            scen.append(dict(key=k, source=m['id'], cut=int(cut), n=int(n), copies=a.copies, think=bool(m['think']), cont=int(ids[cut - n]), next=int(ids[cut])))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'seqs.npz', **seqs)
    (out / 'order.json').write_text(json.dumps(order))
    (out / 'scenari.json').write_text(json.dumps(scen, indent=1))
    count = lambda p: sum(len(seqs[k]) for k in order if k.startswith(p))
    print(f'{len(order)} sequenze: stima {count("fit__")} token, eval {count("eval__")}, loop indotti {count("scn__")} in {len(scen)} sequenze')


class Teacher:
    """Cio' che l'insegnante ha scritto: per le sequenze tenute i contributi dell'attenzione, per tutte i token piu' probabili."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.index = json.loads((self.folder / 'index.json').read_text())
        self.span = {s['id']: (s['start'], s['length']) for s in self.index['sequences']}
        self.kept, a = {}, 0
        for n in self.index['kept']:
            self.kept[n] = a
            a += self.span[n][1]
        self._top = None

    def gx(self, layer):
        return np.load(self.folder / f'gx-{layer:02d}.npy', mmap_mode='r')

    @property
    def top(self):
        if self._top is None:
            d = np.load(self.folder / 'top.npz')
            self._top = (d['ids'], d['lp'], d['next'])
        return self._top

    def rows(self, name):
        a, n = self.span[name]
        return slice(a, a + n)


def place_of(zerodram, base, teacher):
    """Il posto, nel modello pubblicato, di ogni dimensione dello stato del file: lo trova large/thin.py dai pesi delle norme."""
    sys.path.insert(0, str(Path(zerodram) / 'large'))
    import thin
    norms = np.load(Path(teacher) / 'norms.npz')
    b = thin.Base(str(base))
    return thin.order(b, [norms[f'n{i}'] for i in range(b.layers)])


# ---------------------------------------------------------------------------------------------------- giro
def capture(model, data, teacher, layers, place, every=6, budget_s=0):
    """Somme per la stima, strato per strato, divise tra sorgenti di stima e sorgenti tenute da parte (una ogni `every`)."""
    T, reader, begun = Teacher(teacher), calibrate.Reader(model, layers), time.monotonic()
    gx = {l: T.gx(l) for l in layers}
    zero = lambda: dict(n=0, sx=0., se=0., xx=0., xe=0., ee=0., tt=0., oo=0.)
    acc = {l: dict(fit=zero(), val=zero(), t1=0., o1=0., t2=0., o2=0., to=0.) for l in layers}
    done = 0
    for j, (m, ids) in enumerate(calibrate.sources(data, 'fit')):
        k = calibrate.key(m['id'])
        if k not in T.kept or budget_s and time.monotonic() - begun > budget_s:
            continue
        assert T.span[k][1] == len(ids), f'{k}: lunghezze diverse'
        with reader.m.session(len(ids) + 16) as s:
            _, got = reader.read(s, ids)
        for l in layers:
            x, o = (v.astype('d') for v in got[l])
            t = np.asarray(gx[l][T.kept[k]:T.kept[k] + len(ids)], 'd')[:, place]
            e, A, R = t - o, acc[l]['val' if j % every == every - 1 else 'fit'], acc[l]
            A['n'] += len(x)
            A['sx'], A['se'], A['xx'], A['xe'] = A['sx'] + x.sum(0), A['se'] + e.sum(0), A['xx'] + x.T @ x, A['xe'] + x.T @ e
            A['ee'], A['tt'], A['oo'] = A['ee'] + float((e * e).sum()), A['tt'] + float((t * t).sum()), A['oo'] + float((o * o).sum())
            R['t1'], R['o1'], R['t2'], R['o2'], R['to'] = R['t1'] + t.sum(0), R['o1'] + o.sum(0), R['t2'] + (t * t).sum(0), R['o2'] + (o * o).sum(0), R['to'] + (t * o).sum(0)
        done += 1
        print(f'{done:3d} {m["id"]:44s} {len(ids):5d} token, {time.monotonic() - begun:5.0f} s', flush=True)
    return acc


def moments(A, mean=None, shift=None):
    """Covarianza degli ingressi e covarianza con l'errore attorno a (mean, shift), date o proprie; l'energia dell'errore attorno a shift."""
    n = float(A['n'])
    mx, me = A['sx'] / n, A['se'] / n
    mean, shift = mx if mean is None else mean, me if shift is None else shift
    S = A['xx'] / n - np.outer(mean, mx) - np.outer(mx, mean) + np.outer(mean, mean)
    C = A['xe'] / n - np.outer(mean, me) - np.outer(mx, shift) + np.outer(mean, shift)
    return mean, shift, S, C, A['ee'] / n - 2 * shift @ me + shift @ shift


def estimate(acc, out, ranks=(31, 63), shrinks=(1e-3, 1e-2, 1e-1)):
    """Per ogni strato le varianti (rango, restringimento), con la costante; quanto errore tolgono sulle sorgenti tenute da parte."""
    out, report = Path(out), {}
    out.mkdir(parents=True, exist_ok=True)
    for l, R in acc.items():
        F, V = R['fit'], R['val']
        mean, shift, S, C, left = moments(F)
        n = F['n'] + V['n']
        t1, o1 = R['t1'] / n, R['o1'] / n
        corr = (R['to'] / n - t1 * o1) / np.sqrt(np.maximum(1e-30, (R['t2'] / n - t1 * t1) * (R['o2'] / n - o1 * o1)))
        r = report[l] = dict(rows=int(F['n']), held=int(V['n']), error_share=float((F['ee'] + V['ee']) / max(1e-30, F['tt'] + V['tt'])),
                             student_energy=float((F['oo'] + V['oo']) / n), teacher_energy=float((F['tt'] + V['tt']) / n), shift_share=float(shift @ shift / max(1e-30, F['ee'] / F['n'])),
                             same_dimension=dict(median=float(np.median(corr)), above_09=float((corr > .9).mean()), below_05=float((corr < .5).mean())), variants={})
        parts = {}
        if V['n']:  # sulle sorgenti tenute da parte, attorno alle medie della stima
            _, _, SV, CV, held = moments(V, mean, shift)
            r['held_error'], r['held_after_shift'] = float(V['ee'] / V['n']), float(held)
        for shrink in shrinks:
            for (p, info), rank in zip(fit.regression(S, C, mean, shift, list(ranks), shrink), ranks):
                name = f'q{rank}_s{-int(round(np.log10(shrink)))}'
                parts[name] = p
                W, _ = p.dense()
                v = dict(rank=p.rank, fit_change=info['change'] / max(1e-30, left))
                if V['n']:  # quanto resta dell'errore: 1 = nessun guadagno rispetto al non correggere
                    v['held_left'] = float((held + np.einsum('ij,ij->', SV @ W, W) - 2 * np.einsum('ij,ij->', CV, W)) / max(1e-30, V['ee'] / V['n']))
                r['variants'][name] = v
        k = len(S)  # solo la costante: quanto conta lo spostamento medio da solo
        parts['k'] = fit.Part.make(np.zeros((k, 1)), shift[None], np.ones(1))
        r['variants']['k'] = dict(rank=1, held_left=float(held / max(1e-30, V['ee'] / V['n'])) if V['n'] else None)
        np.savez_compressed(out / f'parts-{l}.npz', **{f'{n}/{key}': v for n, p in parts.items() for key, v in (('D', p.D16), ('U', p.U16), ('unit', p.unit), ('base', p.base))})
        print(f'strato {l:2d}: errore/insegnante {r["error_share"]:.4f}, stessa dimensione (mediana) {r["same_dimension"]["median"]:.3f}, spostamento medio {r["shift_share"]:.3f} dell\'errore; resta '
              + ' '.join(f'{n}:{v["held_left"]:.3f}' for n, v in r['variants'].items() if v.get('held_left') is not None), flush=True)
    return report


def round_(a):
    layers = [int(l) for l in a.layers.split(',')]
    place = np.load(a.place)
    acc = capture(a.model, a.data, a.teacher, layers, place, a.every, a.budget_s)
    report = estimate(acc, a.out, [int(r) for r in a.ranks.split(',')], [float(s) for s in a.shrinks.split(',')])
    Path(a.report).write_text(json.dumps(report, indent=1))


def rounds(a):
    """I blocchi in fila. Dopo ogni blocco, per ogni strato si tiene la variante del rango piu' piccolo che lascia meno errore sulle
    sorgenti tenute da parte, se ne toglie almeno `least`; il blocco seguente viene registrato con queste correzioni in opera."""
    out, parts = Path(a.out), Path(a.out) / 'parts'
    out.mkdir(parents=True, exist_ok=True)
    place = np.load(a.place) if a.place else place_of(a.zerodram, Path(a.model).parent / a.base, a.teacher)
    np.save(out / 'place.npy', place)
    layers = [int(l) for l in a.layers.split(',')]
    blocks = [layers[i:i + a.block] for i in range(0, len(layers), a.block)]
    first = a.ranks.split(',')[0]
    state = json.loads((out / 'rounds.json').read_text()) if (out / 'rounds.json').exists() else dict(chosen={}, report={})
    begun = time.monotonic()
    for b, block in enumerate(blocks):
        if all(str(l) in state['report'] for l in block):
            continue
        if a.budget_s and time.monotonic() - begun > a.budget_s:
            print('tempo finito: restano blocchi da fare', flush=True)
            break
        model = Path(a.model)
        if state['chosen']:
            model = model.parent / 'cand-giro.zdram'
            calibrate.candidate(parts, a.model, ','.join(f'{l}:{v}' for l, v in state['chosen'].items()), model)
        r = subprocess.run([sys.executable, __file__, 'giro', '--model', str(model), '--data', a.data, '--teacher', a.teacher, '--layers', ','.join(map(str, block)), '--place', str(out / 'place.npy'),
                            '--out', str(parts), '--report', str(out / f'giro-{b}.json'), '--ranks', a.ranks, '--shrinks', a.shrinks, '--every', str(a.every)],
                           env=dict(os.environ, ZERODRAM_LIBRARY=a.lab))
        if r.returncode:
            sys.exit(f'il blocco {b} e\' fallito')
        for l, rep in json.loads((out / f'giro-{b}.json').read_text()).items():
            state['report'][l] = rep
            if rep['same_dimension']['median'] < a.aligned:  # studente e insegnante non si corrispondono: meglio fermarsi che correggere a caso
                (out / 'rounds.json').write_text(json.dumps(state, indent=1))
                sys.exit(f'strato {l}: i risultati dello studente e dell\'insegnante non si corrispondono (correlazione mediana {rep["same_dimension"]["median"]:.3f}); nessuna correzione')
            best = min(((v['held_left'], n) for n, v in rep['variants'].items() if n.startswith(f'q{first}_') and v.get('held_left') is not None), default=(1., None))
            if best[1] and best[0] < 1 - a.least:
                state['chosen'][l] = best[1]
        (out / 'rounds.json').write_text(json.dumps(state, indent=1))
        print(f'blocco {b} ({block[0]}-{block[-1]}): scelte {({l: state["chosen"].get(str(l)) for l in block})}, {time.monotonic() - begun:.0f} s', flush=True)
    (Path(a.model).parent / 'cand-giro.zdram').unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------- misura
def against(scores, ids, lp, want=None):
    """Per ogni riga: distanza (KL) dall'insegnante allo studente sui token piu' probabili dell'insegnante piu' il resto, il primo
    token dello studente, e il logaritmo delle sue probabilita' per i token `want` [righe, quanti]. scores [righe, vocabolario]
    dello studente; ids, lp [righe, 64] dell'insegnante."""
    s = scores.astype('d')
    s -= s.max(-1, keepdims=True)
    ls = s - np.log(np.exp(s).sum(-1, keepdims=True))
    mine = np.take_along_axis(ls, ids.astype('i8'), -1)
    lp = lp.astype('d')
    pt = np.exp(lp)
    rest_t, rest_s = np.clip(1 - pt.sum(-1), 1e-12, 1), np.clip(1 - np.exp(mine).sum(-1), 1e-12, 1)
    kl = (pt * (lp - mine)).sum(-1) + rest_t * (np.log(rest_t) - np.log(rest_s))
    return kl, ls.argmax(-1), None if want is None else np.take_along_axis(ls, np.asarray(want, 'i8'), -1)


def rows(a):
    """Un modello sulle sorgenti "eval" e sui loop indotti, contro l'insegnante."""
    T, reader, begun = Teacher(a.teacher), calibrate.Reader(a.model, ()), time.monotonic()
    tid, tlp, tnext = T.top
    scen = {}
    for s in json.loads((Path(a.sequences) / 'scenari.json').read_text()):
        scen.setdefault(s['source'], []).append(s)
    text, loop, exits, checked = [], [], [], False

    def compare(h, sl, want):
        out = [against(reader.m.scores(h[i:i + 64]), tid[sl][i:i + 64], tlp[sl][i:i + 64], want[i:i + 64]) for i in range(0, len(h), 64)]
        return (np.concatenate([o[j] for o in out]) for j in range(3))

    for m, ids in calibrate.sources(a.data, 'eval'):
        k = calibrate.key(m['id'])
        if k not in T.span or a.budget_s and time.monotonic() - begun > a.budget_s:
            continue
        sl = T.rows(k)
        with reader.m.session(len(ids) + 1024) as s:
            h, _ = reader.read(s, ids)
            if not checked:  # i punteggi sono in ordine di token: il migliore e' quello che sceglie il motore
                assert np.array_equal(reader.m.scores(h[-8:]).argmax(-1), reader.m.select(h[-8:], 1)[0][:, 0]), 'punteggi e token non corrispondono'
                checked = True
            kl, first, lp = compare(h, sl, np.r_[ids[1:], ids[-1:]][:, None])  # il logaritmo della probabilita' del token che segue davvero
            a0 = m['n_prompt'] - 1  # dalla posizione che prevede il primo token scritto
            text.append(dict(source=m['id'], wanted=bool(m.get('wanted')), think=bool(m['think']), n=int(len(ids) - a0), kl=kl[a0:].astype('f4').tolist(),
                             same=(first[a0:] == tid[sl][a0:, 0]).tolist(), nll=(-lp[a0:-1, 0]).astype('f4').tolist(), teacher_nll=(-tnext[sl][a0:-1]).astype('f4').tolist()))
            for sc in scen.get(m['id'], []):
                if sc['key'] not in T.span:
                    continue
                cut, n, ssl = sc['cut'], sc['n'], T.rows(sc['key'])
                with s.fork() as f:
                    f.rewind(cut)
                    g, _ = reader.read(f, np.tile(ids[cut - n:cut], sc['copies'] - 1))
                part = slice(ssl.start + cut, ssl.stop)
                kl, first, lp = compare(g, part, np.tile([[sc['cont'], sc['next']]], (len(g), 1)))
                loop.append(dict(source=m['id'], cut=cut, n=n, think=sc['think'], kl=float(kl[n:].mean()), same=float((first[n:] == tid[part][n:, 0]).mean())))
                for c in range(3, sc['copies'] + 1):  # la fine di ogni copia dalla terza
                    j = (c - 1) * n - 1
                    exits.append(dict(source=m['id'], cut=cut, n=n, copy=c, think=sc['think'], first=int(first[j]), cont=sc['cont'], next=sc['next'], lp_cont=float(lp[j, 0]),
                                      lp_next=float(lp[j, 1]), kl=float(kl[j]), teacher_first=int(tid[part][j, 0])))
        print(f'{len(text):3d} {m["id"]:44s} {time.monotonic() - begun:5.0f} s', flush=True)
    Path(a.out).write_text(json.dumps(dict(text=text, loop=loop, exits=exits)))


def summary(r):
    """I numeri di un modello: sul testo, nei loop indotti, e nei punti in cui un loop puo' continuare."""
    out = {}
    for name, sel in (('text', lambda t: not t['wanted']), ('thought', lambda t: not t['wanted'] and t['think']), ('answer', lambda t: not t['wanted'] and not t['think']), ('wanted', lambda t: t['wanted'])):
        rows = [t for t in r['text'] if sel(t)]
        if rows:
            kl, same = np.concatenate([t['kl'] for t in rows]), np.concatenate([t['same'] for t in rows])
            nll, tn = np.concatenate([t['nll'] for t in rows]), np.concatenate([t['teacher_nll'] for t in rows])
            out[name] = dict(sources=len(rows), positions=int(len(kl)), kl_mean=float(kl.mean()), kl_median=float(np.median(kl)), kl_p95=float(np.quantile(kl, .95)), same_first=float(same.mean()),
                             kl_by_source=[float(np.mean(t['kl'])) for t in rows], nll=float(nll.mean()), teacher_nll=float(np.nanmean(tn)))
    if r['loop']:
        out['loop'] = dict(scenarios=len(r['loop']), kl_mean=float(np.mean([x['kl'] for x in r['loop']])), same_first=float(np.mean([x['same'] for x in r['loop']])))
    for name, sel in (('exit_all', lambda e: True), ('exit_thought', lambda e: e['think']), ('exit_answer', lambda e: not e['think'])):
        ex = [e for e in r['exits'] if sel(e)]
        if ex:
            out[name] = dict(points=len(ex), scenarios=len({(e['source'], e['cut']) for e in ex}), continues=float(np.mean([e['first'] == e['cont'] for e in ex])),
                             resumes=float(np.mean([e['first'] == e['next'] for e in ex])), lp_cont=float(np.mean([e['lp_cont'] for e in ex])), lp_next=float(np.mean([e['lp_next'] for e in ex])),
                             kl_mean=float(np.mean([e['kl'] for e in ex])), same_first_as_teacher=float(np.mean([e['first'] == e['teacher_first'] for e in ex])),
                             teacher_continues=float(np.mean([e['teacher_first'] == e['cont'] for e in ex])), teacher_resumes=float(np.mean([e['teacher_first'] == e['next'] for e in ex])))
    return out


def expand(item, rounds):
    """"scelte" sta per le varianti scelte dai giri, strato per strato; "scelte/q63" le stesse con un altro rango, "scelte*0.5" a meta'."""
    if not item.startswith('scelte'):
        return item
    head, _, scale = item.partition('*')
    _, _, rank = head.partition('/')
    chosen = json.loads(Path(rounds).read_text())['chosen']
    name = lambda v: (rank + v[v.index('_'):] if rank else v) + ('*' + scale if scale else '')
    return ','.join(f'{l}:{name(v)}' for l, v in sorted(chosen.items(), key=lambda x: int(x[0])))


def measure(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((out / 'misura.json').read_text()) if (out / 'misura.json').exists() else {}
    begun = time.monotonic()
    for spec in [s for s in a.candidates.split(';') if s]:
        name, _, what = spec.partition('=')
        if name in report or a.budget_s and time.monotonic() - begun > a.budget_s:
            continue
        ready = what.startswith('file:')
        path = Path(a.model).parent / (what[5:] if ready else f'cand-{name}.zdram')
        if not ready:
            what = ','.join(expand(item, a.rounds) for item in what.split(','))
            calibrate.candidate(a.parts, a.model, what, path)
        r = subprocess.run([sys.executable, __file__, 'righe', '--model', str(path), '--data', a.data, '--teacher', a.teacher, '--sequences', a.sequences, '--out', str(out / f'righe-{name}.json')],
                           capture_output=True, text=True)
        report[name] = dict(error=r.stderr[-800:], spec=what) if r.returncode else dict(summary(json.loads((out / f'righe-{name}.json').read_text())), spec=what, bytes=path.stat().st_size)
        if not ready:
            path.unlink(missing_ok=True)
        (out / 'misura.json').write_text(json.dumps(report, indent=1))
        t, e = report[name].get('text', {}), report[name].get('exit_all', {})
        print(f'{name:16s} ' + (f'ERRORE {report[name]["error"][-300:]}' if 'error' in report[name] else
              f'KL {t.get("kl_mean", float("nan")):.4f} (mediana {t.get("kl_median", float("nan")):.4f}), stesso primo token {t.get("same_first", float("nan")):.3f}, '
              f'loop: continua {e.get("continues", float("nan")):.3f} riprende {e.get("resumes", float("nan")):.3f} (insegnante {e.get("teacher_continues", float("nan")):.3f} / {e.get("teacher_resumes", float("nan")):.3f})'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('sequenze', 'giro', 'giri', 'righe', 'misura'))
    p.add_argument('--model'), p.add_argument('--base', default='qwen4-35b.zdram'), p.add_argument('--data'), p.add_argument('--teacher'), p.add_argument('--out'), p.add_argument('--zerodram')
    p.add_argument('--sequences'), p.add_argument('--parts'), p.add_argument('--place'), p.add_argument('--report'), p.add_argument('--lab', default=os.environ.get('LAB_LIB', ''))
    p.add_argument('--layers', default=','.join(map(str, range(40)))), p.add_argument('--block', type=int, default=8), p.add_argument('--ranks', default='31,63'), p.add_argument('--shrinks', default='0.001,0.01,0.1')
    p.add_argument('--every', type=int, default=6), p.add_argument('--least', type=float, default=.01), p.add_argument('--aligned', type=float, default=.5), p.add_argument('--copies', type=int, default=5), p.add_argument('--per-source', type=int, default=4)
    p.add_argument('--candidates', default=''), p.add_argument('--budget-s', type=float, default=0), p.add_argument('--rounds')
    a = p.parse_args()
    dict(sequenze=sequences, giro=round_, giri=rounds, righe=rows, misura=measure)[a.what](a)
