#!/usr/bin/env python3
"""Calibrazione sui giri a vuoto lunghi: blocchi di piu' righe che tornano nei pensieri (una bozza riscritta, un conto rifatto).

  generate  Swift risponde con i pensieri alle domande di data/calibrazione-lunghi.json (motore standard, a lotti);
  replay    con il motore di ricerca: ogni pensiero senza ripetizioni viene riletto; poi, per piu' blocchi di righe, il blocco
            viene ripetuto e si registrano ingressi e risultati della matrice 4
              - alla fine di ogni copia, cioe' nel punto in cui il modello decide se ricominciare (righe "d"), e
              - dentro le copie dalla terza in poi (righe "c"),
            confrontati con la prima volta che il blocco e' stato scritto, quando il modello e' andato avanti;
  fit       somma le statistiche dei pezzi e stima le parti (fit.restoration) per piu' pesi tra punti di decisione e copie;
  evaluate  con il motore standard, su pensieri mai usati nella stima: alla fine della seconda e della terza copia, quanto e'
            probabile che il modello ricominci il blocco e quanto che riprenda come la prima volta; quanto cambia il testo normale.

Le sorgenti si dividono in "fit" e "eval" per domanda: una domanda su quattro e' "eval" e non entra mai nella stima.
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
sys.path.insert(0, str(HERE / 'bench'))
import calibrate  # noqa: E402
import zdthin  # noqa: E402

QUESTIONS = HERE / 'data' / 'calibrazione-lunghi.json'
# Tra una copia e l'altra, a volte, una frase di passaggio come nei giri veri.
BRIDGES = ['', '', 'Let me write the final answer.\n', 'Hmm, wait. Let me reconsider.\n', 'Actually, let me redo this more carefully.\n', 'OK, let me write it.\n']
KINDS = dict(n=('n', 'sx', 'so', 'xx', 'xo', 'oo'), c=('cn', 'cx', 'cd', 'cxx', 'cxd', 'cdd'), d=('dn', 'dx', 'dd', 'dxx', 'dxd', 'ddd'))


def all_sources(seeds):
    qs = json.loads(QUESTIONS.read_text(encoding='utf-8'))['domande']
    part = lambda k: 'eval' if k % 4 == 3 else 'fit'
    return [dict(id=f'{part(k)}/lunga/{k:02d}/{s}', question=q, seed=s, part=part(k)) for k, q in enumerate(qs) for s in seeds]


def shard(items, spec):
    i, n = (int(v) for v in spec.split('/'))
    return items[i::n]


def seed_of(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------------------------------- generate
def generate(a):
    import zerodram as zd
    import chatfmt
    import gen
    m = zd.Model(a.model)
    todo = shard(all_sources([int(s) for s in a.seeds.split(',')]), a.shard)[:a.most or None]
    ask = (lambda q: [int(t) for t in m.chat([dict(role='user', content=q)])]) if a.toy else (lambda q: chatfmt.prompt(m, q, True))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seqs, meta = {}, open(out / 'meta.jsonl', 'w', encoding='utf-8')

    def done(i, r):
        s, ids, n0 = todo[i], r['ids'], r['n_prompt']
        close = None if a.toy else next((j for j in range(n0, len(ids)) if int(ids[j]) == chatfmt.END_THINK), None)
        seqs[calibrate.key(s['id'])] = np.asarray(ids, 'i4')
        meta.write(json.dumps(dict(s, n_prompt=n0, tokens=len(ids) - n0, state=r['state'], close=close, rows=len(ids), text=m.decode([int(t) for t in ids[n0:]])), ensure_ascii=False) + '\n')
        meta.flush()
        np.savez_compressed(out / 'seqs.npz', **seqs)
        print(f'{len(seqs):3d}/{len(todo)} {s["id"]:26s} {r["state"]:6s} {len(ids) - n0:5d} token, pensieri chiusi a {close}', flush=True)

    gen.generate(m, [ask(s['question']) for s in todo], limit=a.limit, seed=[s['seed'] for s in todo], temperature=a.temperature, batch=a.batch, budget_s=a.budget_s,
                 on_done=done, log=lambda x: print(x, flush=True))


# ---------------------------------------------------------------------------------------------------- blocchi
def sources(folder, part):
    seqs = np.load(Path(folder) / 'seqs.npz')
    for line in open(Path(folder) / 'meta.jsonl', encoding='utf-8'):
        m = json.loads(line)
        if m['part'] == part and calibrate.key(m['id']) in seqs.files:
            yield m, seqs[calibrate.key(m['id'])].astype('i8')


def clean(m, ids, decode):
    """Un pensiero senza ripetizioni: ne' frasi ripetute di seguito ne' blocchi di righe che tornano. Solo da questi si impara,
    perche' solo qui la prima volta che un blocco e' stato scritto il modello e' poi andato avanti."""
    import loops
    text = decode([int(t) for t in ids[m['n_prompt']:]])
    return len(ids) - m['n_prompt'] >= 200 and not loops.blocks(text)['covered'] and calibrate.looping(ids).mean() < .02  # una riga di tabella non e' un giro


def blocks_of(ids, pieces, n_prompt, close, rng, most, every=0):
    """Blocchi [a, b) da ripetere: da 3 a 10 righe, da 30 a 250 token, dentro i pensieri o dentro la risposta ma mai a cavallo,
    non nei primi 20 token e con almeno 8 token dopo, cosi' c'e' una continuazione vera. every: nelle prove su modelli finti,
    una "riga" ogni tanti token."""
    regions = [(n_prompt, len(ids) if close is None else close)] + ([] if close is None else [(close + 1, len(ids))])
    cand = []
    for lo, hi in regions:
        ends = [p for p in range(lo + 1, hi - 7) if pieces[p - 1].endswith('\n') or (every and (p - lo) % every == 0)]
        for i in range(len(ends)):
            for j in range(i + 3, min(i + 11, len(ends))):
                if 30 <= ends[j] - ends[i] <= 250 and ends[i] >= lo + 20:
                    cand.append((ends[i], ends[j]))
    found = []
    for k in rng.permutation(len(cand)):
        a, b = cand[k]
        if len(found) >= most:
            break
        if any(abs(a - x) < 12 and abs(b - y) < 12 for x, y in found) or len(set(ids[a:b].tolist())) < 8:
            continue
        found.append((a, b))
    return sorted(found)


# ---------------------------------------------------------------------------------------------------- replay
def replay(a):
    layers = [int(l) for l in a.layers.split(',')]
    reader = calibrate.Reader(a.model, layers, memory=a.memory)
    enc = lambda t: [int(x) for x in reader.m.encode(t)]
    bridges = [enc(b) if b else [] for b in BRIDGES]
    acc = {l: {k: 0. for names in KINDS.values() for k in names} for l in layers}
    counts, begun = dict(sources=0, skipped=0, blocks=0, normal=0, copy=0, decision=0), time.monotonic()
    todo = shard(list(sources(a.data, 'fit')), a.shard)[:a.most or None]

    def add(A, names, x, d, w=1.):
        n, sx, sd, xx, xd, dd = names
        A[n] += w * len(x)
        A[dd] += w * float((d**2).sum())
        A[sx], A[sd], A[xx], A[xd] = A[sx] + w * x.sum(0), A[sd] + w * d.sum(0), A[xx] + w * (x.T @ x), A[xd] + w * (x.T @ d)

    for m, ids in todo:
        if a.budget_s and time.monotonic() - begun > a.budget_s:
            print('tempo finito', flush=True)
            break
        if not clean(m, ids, reader.m.decode):
            counts['skipped'] += 1
            continue
        pieces = [reader.m.decode([int(t)]) for t in ids]
        rng = np.random.default_rng(seed_of(m['id']))
        plan = blocks_of(ids, pieces, m['n_prompt'], m.get('close'), rng, a.per_source, a.every)
        inside = np.zeros(len(ids), bool)
        for x, y in plan:
            inside[x:y] = True
        with reader.m.session(len(ids) + 1024) as s:
            first = {l: {} for l in layers}  # i risultati della prima volta, riga per riga, dentro i blocchi scelti
            for i in range(0, len(ids), 256):
                _, got = reader.read(s, ids[i:i + 256])
                keep = np.arange(i, i + len(got[layers[0]][0])) >= 8  # i primi token del prompt sono sempre gli stessi
                for l in layers:
                    x, o = got[l]
                    add(acc[l], KINDS['n'], x[keep].astype('d'), o[keep].astype('d'))
                    for p in np.flatnonzero(inside[i:i + len(x)]):
                        first[l][i + int(p)] = o[p].astype('d')
                counts['normal'] += int(keep.sum())
            for x0, y0 in plan:
                bridge, n = bridges[int(rng.integers(len(bridges)))], y0 - x0
                unit = bridge + ids[x0:y0].tolist()
                with s.fork() as f:
                    f.rewind(y0)
                    _, got = reader.read(f, np.asarray(unit * (a.copies - 1), 'i8'))
                for l in layers:
                    x, o = got[l]
                    before = np.stack([first[l][p] for p in range(x0, y0)])
                    for c in range(a.copies - 1):  # la copia c e' la (c + 2)-esima volta che il blocco compare
                        at = c * len(unit) + len(bridge)
                        X, D = x[at:at + n].astype('d'), o[at:at + n].astype('d') - before
                        add(acc[l], KINDS['d'], X[-1:], D[-1:])
                        if c >= 1:
                            add(acc[l], KINDS['c'], X[:-1], D[:-1])
                counts['blocks'] += 1
                counts['decision'] += a.copies - 1
                counts['copy'] += (n - 1) * (a.copies - 2)
        counts['sources'] += 1
        print(f'{counts["sources"]:3d} {m["id"]:26s} {len(ids):5d} token, {len(plan)} blocchi, {time.monotonic() - begun:6.0f} s', flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for l, A in acc.items():
        np.savez(out / f'stats-{l}.npz', **{k: np.asarray(v, 'f8' if np.ndim(v) < 2 else 'f4') for k, v in A.items()})
    (out / 'replay.json').write_text(json.dumps(dict(counts, layers=layers, copies=a.copies, shard=a.shard), indent=1))
    print(counts)


# ---------------------------------------------------------------------------------------------------- replay2
KINDS2 = dict(g=('gn', 'gx', 'gxx'), p=('pn', 'px', 'pxx'), q=('qn', 'qx', 'qxx'))
MEANS2 = ('to', 'po', 'qo', 'ko', 'kx')  # somme di vettori; i conteggi sono tn, pn, qn, kn


def repeats(ids, lo, hi, n=16):
    """rep[p]: quante volte la sequenza degli n token che finisce in p era gia' comparsa, guardando solo dentro [lo, hi)."""
    rep, seen = np.zeros(len(ids), 'i4'), {}
    ids = np.asarray(ids, 'i8')
    for p in range(lo + n - 1, hi):
        key = ids[p - n + 1:p + 1].tobytes()
        rep[p] = seen.get(key, 0)
        seen[key] = rep[p] + 1
    return rep


def roles(m, ids, decode):
    """A che cosa serve ogni posizione di una sorgente. Nei pensieri con un giro vero (un blocco di righe tornato almeno tre volte):
    q = dentro il giro, cioe' gli ultimi 16 token erano gia' comparsi almeno due volte; p = prima. Nelle sorgenti pulite: g = ogni
    posizione, t = solo i pensieri. k = l'ultimo token prima della chiusura dei pensieri. Restituisce un dizionario di maschere."""
    import loops
    n0, close = m['n_prompt'], m.get('close')
    end = len(ids) if close is None else close
    text = decode([int(t) for t in ids[n0:end]])
    thought = np.zeros(len(ids), bool)
    thought[n0 + 8:end] = True
    out = dict(q=np.zeros(len(ids), bool), p=np.zeros(len(ids), bool), g=np.zeros(len(ids), bool), t=np.zeros(len(ids), bool), k=np.zeros(len(ids), bool))
    if loops.blocks(text)['found']:
        rep = repeats(ids, n0, end)
        out['q'], out['p'] = thought & (rep >= 2), thought & (rep < 2)
    elif not loops.blocks(text)['covered'] and calibrate.looping(ids).mean() < .02:
        out['g'][n0 + 8:] = True
        out['t'] = thought.copy()
        if close is not None and close - 1 > n0 + 8:
            out['k'][close - 1] = True
    return out


def replay2(a):
    """I giri veri e le chiusure: per ogni strato, ingressi della matrice 4 dentro i giri (q), prima dei giri (p) e nel testo pulito
    (g), con i secondi momenti; e i risultati medi nei pensieri puliti (t), nei giri (q) e nell'ultimo token prima di chiudere (k)."""
    layers = [int(l) for l in a.layers.split(',')]
    reader = calibrate.Reader(a.model, layers, memory=a.memory)
    acc = {l: {k: 0. for names in KINDS2.values() for k in names} | {k: 0. for k in MEANS2} | dict(tn=0., kn=0.) for l in layers}
    counts, begun = dict(sources=0, natural=0, clean=0, closed=0, q=0, p=0, g=0, t=0, k=0), time.monotonic()
    for m, ids in shard(list(sources(a.data, 'fit')), a.shard)[:a.most or None]:
        if a.budget_s and time.monotonic() - begun > a.budget_s:
            print('tempo finito', flush=True)
            break
        role = roles(m, ids, reader.m.decode)
        if not any(v.any() for v in role.values()):
            continue
        last = max(int(np.flatnonzero(v).max()) for v in role.values() if v.any()) + 1  # oltre l'ultima riga utile non si legge
        with reader.m.session(len(ids) + 64) as s:
            for i in range(0, last, 256):
                _, got = reader.read(s, ids[i:min(i + 256, last)])
                n = len(got[layers[0]][0])
                cut = {k: v[i:i + n] for k, v in role.items()}
                for l in layers:
                    x, o = got[l]
                    A = acc[l]
                    for kind, (kn, kx, kxx) in KINDS2.items():
                        if cut[kind].any():
                            X = x[cut[kind]].astype('d')
                            A[kn], A[kx], A[kxx] = A[kn] + len(X), A[kx] + X.sum(0), A[kxx] + X.T @ X
                    for kind in 'tpqk':
                        if cut[kind].any():
                            A[kind + 'o'] = A[kind + 'o'] + o[cut[kind]].astype('d').sum(0)
                    if cut['k'].any():
                        A['kx'], A['kn'] = A['kx'] + x[cut['k']].astype('d').sum(0), A['kn'] + int(cut['k'].sum())
                    A['tn'] += int(cut['t'].sum())
        for k in 'qpgtk':
            counts[k] += int(role[k].sum())
        counts['sources'] += 1
        counts['natural'] += bool(role['q'].any() or role['p'].any())
        counts['clean'] += bool(role['g'].any())
        counts['closed'] += bool(role['k'].any())
        print(f'{counts["sources"]:3d} {m["id"]:26s} letti {last:5d} token: q {int(role["q"].sum()):5d} p {int(role["p"].sum()):5d} g {int(role["g"].sum()):5d} k {int(role["k"].sum())}, '
              f'{time.monotonic() - begun:6.0f} s', flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for l, A in acc.items():
        np.savez(out / f'stats2-{l}.npz', **{k: np.asarray(v, 'f8' if np.ndim(v) < 2 else 'f4') for k, v in A.items()})
    (out / 'replay2.json').write_text(json.dumps(dict(counts, layers=layers, shard=a.shard), indent=1))
    print(counts)


# ---------------------------------------------------------------------------------------------------- fit
def fit_all(a):
    """Somma i pezzi; per ogni strato stima le parti con tre pesi: d (solo punti di decisione), m (meta' e meta'), c (solo copie)."""
    import fit
    out, report = Path(a.out), {}
    out.mkdir(parents=True, exist_ok=True)
    ranks, folders = [int(x) for x in a.ranks.split(',')], [Path(f) for f in a.stats.split(',')]
    layers = sorted(int(f.stem.split('-')[1]) for f in folders[0].glob('stats-*.npz'))
    for l in layers:
        A = {}
        for f in folders:
            for k, v in np.load(f / f'stats-{l}.npz').items():
                A[k] = A.get(k, 0.) + v.astype('d')
        report[l], parts = dict(rows={k: float(A[names[0]]) for k, names in KINDS.items()}, fits={}), {}
        for tag, wd in (('d', 1.), ('m', .5), ('c', 0.)):
            if (wd > 0 and not A['dn']) or (wd < 1 and not A['cn']):
                continue
            mix = lambda kd, kc: (wd * A[kd] / A['dn'] if wd > 0 else 0.) + ((1 - wd) * A[kc] / A['cn'] if wd < 1 else 0.)
            B = dict(n=A['n'], sx=A['sx'], so=A['so'], xx=A['xx'], xo=A['xo'], oo=A['oo'], ln=1., lx=mix('dx', 'cx'), ld=mix('dd', 'cd'), lxx=mix('dxx', 'cxx'),
                     lxd=mix('dxd', 'cxd'), ldd=mix('ddd', 'cdd'))
            mu, SN, SLL, CxD, info = calibrate.moments_of(B)
            report[l][tag] = info
            for lam in (float(x) for x in a.lams.split(',')):
                for rank, (p, d) in zip(ranks, fit.restoration(SLL, SN, CxD, mu, ranks, lam)):
                    name = f'{tag}{rank}_l{lam:g}'
                    parts[name] = p
                    report[l]['fits'][name] = dict(rank=d['rank'], removed=-d['loop_fit'] / max(1e-30, info['shift_energy']),
                                                   normal_share=d['normal_change'] / max(1e-30, info['output_energy']), top_singular=d['singular'][:8])
        np.savez_compressed(out / f'parts-{l}.npz', **{f'{n}/{k}': v for n, p in parts.items() for k, v in (('D', p.D16), ('U', p.U16), ('unit', p.unit), ('base', p.base))})
        print(l, report[l]['rows'], json.dumps({k: (round(v['removed'], 3), round(v['normal_share'], 5)) for k, v in report[l]['fits'].items()}), flush=True)
    (out / 'fit.json').write_text(json.dumps(report, indent=1))


# ---------------------------------------------------------------------------------------------------- fit2
def fit2(a):
    """Rivelatore dei giri veri e spinta verso la chiusura dei pensieri: per ogni strato una direzione sola.

    Il rivelatore e' il discriminante lineare tra "dentro un giro" (q) e il resto (testo pulito g, piu' i pensieri dei giri
    prima che il giro cominci, p, con peso `before`): vale in media 0 sul resto e 1 dentro i giri. La spinta e' un vettore dei
    risultati: k = dove sta in media l'ultimo token prima della chiusura dei pensieri, meno la media dei pensieri puliti;
    r = lo stesso, meno la media dentro i giri. La parte aggiunge rivelatore(x) * forza * vettore."""
    import fit
    out, report = Path(a.out), {}
    out.mkdir(parents=True, exist_ok=True)
    folders = [Path(f) for f in a.stats.split(',')]
    layers = sorted(int(f.stem.split('-')[1]) for f in folders[0].glob('stats2-*.npz'))
    for l in layers:
        A = {}
        for f in folders:
            for k, v in np.load(f / f'stats2-{l}.npz').items():
                A[k] = A.get(k, 0.) + v.astype('d')
        w, parts = a.before, {}
        N = float(A['gn'] + w * A['pn'])
        mu_n = (A['gx'] + w * A['px']) / N
        S_n = (A['gxx'] + w * A['pxx']) / N - np.outer(mu_n, mu_n)
        mu_q = A['qx'] / A['qn']
        S_q = A['qxx'] / A['qn'] - np.outer(mu_q, mu_q)
        diff = mu_q - mu_n
        d = np.linalg.solve(fit.shrunk((S_n + S_q) / 2, a.shrink), diff)
        d /= diff @ d
        sd = lambda S: float(np.sqrt(max(0., d @ S @ d)))
        mu_p = A['px'] / max(1., float(A['pn']))
        S_p = A['pxx'] / max(1., float(A['pn'])) - np.outer(mu_p, mu_p)
        mu_g = A['gx'] / A['gn']
        S_g = A['gxx'] / A['gn'] - np.outer(mu_g, mu_g)
        close, think, loop = A['ko'] / A['kn'], A['to'] / A['tn'], A['qo'] / A['qn']
        vectors = dict(k=close - think, r=close - loop)
        cos = float(vectors['k'] @ vectors['r'] / (np.linalg.norm(vectors['k']) * np.linalg.norm(vectors['r'])))
        report[l] = dict(rows=dict(q=float(A['qn']), p=float(A['pn']), g=float(A['gn']), t=float(A['tn']), k=float(A['kn'])),
                         gate=dict(loop_sd=sd(S_q), clean_mean=float((mu_g - mu_n) @ d), clean_sd=sd(S_g), before_mean=float((mu_p - mu_n) @ d), before_sd=sd(S_p),
                                   closing=float((A['kx'] / A['kn'] - mu_n) @ d)),
                         vectors=dict(k=float(np.linalg.norm(vectors['k'])), r=float(np.linalg.norm(vectors['r'])), cos=cos, loop_shift=float(np.linalg.norm(loop - think))))
        for tag, v in vectors.items():
            for force in (float(x) for x in a.forces.split(',')):
                parts[f'{tag}{force:g}'] = zdthin.Part.make(d[:, None], (force * v)[None], np.array([-mu_n @ d]))
        np.savez_compressed(out / f'parts-{l}.npz', **{f'{n}/{k}': v for n, p in parts.items() for k, v in (('D', p.D16), ('U', p.U16), ('unit', p.unit), ('base', p.base))})
        print(l, json.dumps(report[l]), flush=True)
    (out / 'fit2.json').write_text(json.dumps(report, indent=1))


def collect(spec, roots):
    """Le parti nominate da una spec: gruppi uniti da "+", ognuno "cartella@39:nome,38:nome*0.5"; senza cartella vale la prima
    di roots. roots: {nome: cartella con parts-N.npz}. Piu' parti per la stessa matrice si mettono una dopo l'altra."""
    more = {}
    for group in spec.split('+'):
        name, _, part = group.rpartition('@')
        for k, p in calibrate.spec_parts(roots[name or next(iter(roots))], part).items():
            more[k] = more[k].join(p) if k in more else p
    return more


def build(spec, roots, model, path):
    """Un file sottile: Swift piu' le parti nominate."""
    return zdthin.merge(zdthin.read(model), collect(spec, roots)).write(path, overwrite=True)


# ---------------------------------------------------------------------------------------------------- evaluate
def log_softmax(s):
    s = np.asarray(s, 'd')
    s = s - s.max(-1, keepdims=True)
    return s - np.log(np.exp(s).sum(-1, keepdims=True))


def measure(path, data, per_source, every=0, budget_s=0, ref=None, most=0, top=128):
    """Per ogni pensiero "eval" senza ripetizioni: sul testo normale, le probabilita' in 40 punti; per ogni blocco, alla fine della
    seconda e della terza copia, la probabilita' di ricominciare (primo token della copia successiva) e di riprendere (il token
    che la prima volta veniva dopo il blocco). ref: le righe del modello di partenza, per guardare i suoi token piu' probabili."""
    import zerodram as zd
    m = zd.Model(path)
    enc = lambda t: [int(x) for x in m.encode(t)]
    bridges = [enc(b) if b else [] for b in BRIDGES]
    tops = {(r['source'], r['pos']): r['top'] for r in ref or [] if r['kind'] == 'normal'}
    rows, begun = [], time.monotonic()

    def read(s, ids):
        return np.concatenate([zd.run([(s, np.asarray(ids[i:i + 256], 'i8'))])[0] for i in range(0, len(ids), 256)])

    for meta, ids in list(sources(data, 'eval'))[:most or None]:
        if budget_s and time.monotonic() - begun > budget_s:
            break
        if not clean(meta, ids, m.decode):
            continue
        pieces = [m.decode([int(t)]) for t in ids]
        rng = np.random.default_rng(seed_of(meta['id']))
        plan = blocks_of(ids, pieces, meta['n_prompt'], meta.get('close'), rng, per_source, every)
        with m.session(len(ids) + 1024) as s:
            h = read(s, ids)
            n0 = meta['n_prompt']
            for p in np.arange(n0, len(ids) - 1, max(1, (len(ids) - n0) // 40))[:40]:
                lp = log_softmax(m.scores(h[p:p + 1]))[0]
                top_ids = tops.get((meta['id'], int(p))) or np.argsort(lp)[::-1][:top].tolist()
                rows.append(dict(kind='normal', source=meta['id'], pos=int(p), top=top_ids, lp=lp[top_ids].astype('f4').tolist(), first=int(lp.argmax()), next=int(ids[p + 1])))
            for x0, y0 in plan:
                bridge = bridges[int(rng.integers(len(bridges)))]
                unit = bridge + ids[x0:y0].tolist()
                again, onward = unit[0], int(ids[y0])  # ricominciare, o andare avanti come la prima volta
                with s.fork() as f:
                    f.rewind(y0)
                    for c in range(2):  # dopo la seconda e dopo la terza volta che il blocco compare
                        hh = read(f, unit)[-1]
                        lp = log_softmax(m.scores(hh[None]))[0]
                        rows.append(dict(kind='decision', source=meta['id'], block=[int(x0), int(y0)], seen=c + 2, where='pensiero' if meta.get('close') is None or y0 <= meta['close'] else 'risposta',
                                         bridge=bool(bridge), lp_again=float(lp[again]), lp_onward=float(lp[onward]), first=int(lp.argmax()), again=int(again), onward=onward))
        print(f'{meta["id"]:26s} {len(plan)} blocchi, {time.monotonic() - begun:6.0f} s', flush=True)
    return rows


def summary(rows, ref):
    """I numeri di un candidato. Sui punti di decisione: probabilita' media di ricominciare e di riprendere, e quante volte il
    token piu' probabile e' l'uno o l'altro. Sul testo normale: KL dal modello di partenza sui suoi token piu' probabili."""
    out = {}
    for seen in (2, 3):
        d = [r for r in rows if r['kind'] == 'decision' and r['seen'] == seen]
        if d:
            out[f'dopo_{seen}'] = dict(n=len(d), p_again=float(np.mean([np.exp(r['lp_again']) for r in d])), p_onward=float(np.mean([np.exp(r['lp_onward']) for r in d])),
                                       first_again=float(np.mean([r['first'] == r['again'] for r in d])), first_onward=float(np.mean([r['first'] == r['onward'] for r in d])))
    if normal_part(rows, ref):
        out['normale'] = normal_part(rows, ref)
    return out


def normal_part(rows, ref):
    """Testo normale: KL dal modello di partenza sui suoi token piu' probabili, e quante volte il primo token e' lo stesso."""
    mine = {(r['source'], r['pos']): r for r in rows if r['kind'] == 'normal'}
    kls, same = [], []
    for r in ref:
        if r['kind'] != 'normal' or (r['source'], r['pos']) not in mine:
            continue
        q = mine[r['source'], r['pos']]
        if q['top'] != r['top']:
            continue
        p, lq, lp = np.exp(np.asarray(r['lp'], 'd')), np.asarray(q['lp'], 'd'), np.asarray(r['lp'], 'd')
        rest_p, rest_q = max(1e-12, 1 - p.sum()), max(1e-12, 1 - np.exp(lq).sum())
        kls.append(float((p * (lp - lq)).sum() + rest_p * np.log(rest_p / rest_q)))
        same.append(q['first'] == r['first'])
    return dict(n=len(kls), kl_mean=float(np.mean(kls)), kl_p95=float(np.percentile(kls, 95)), same_first=float(np.mean(same))) if kls else None


def evaluate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    begun, results = time.monotonic(), {}
    ref = measure(a.model, a.data, a.per_source, a.every, most=a.most)
    (out / 'rows-ref.json').write_text(json.dumps(ref))
    results['swift'] = summary(ref, ref)
    for item in [c for c in a.candidates.split(';') if c.strip()]:
        name, spec = item.split('=', 1)
        left = a.budget_s - (time.monotonic() - begun) if a.budget_s else 0
        if a.budget_s and left < 600:
            results[name] = dict(error='tempo finito')
            continue
        try:
            if spec.startswith('file:'):
                path = str(Path(a.model).parent / spec[5:])
            else:
                path = str(Path(a.model).parent / f'cand-{name}.zdram')  # un file sottile vuole il file base nella stessa cartella
                more = {}
                for part in spec.split('+'):  # "corte:39:r16_l10" prende le parti dei loop corti (--short-parts), il resto quelle lunghe
                    folder, part = (a.short_parts, part[6:]) if part.startswith('corte:') else (a.parts, part)
                    for k, p in calibrate.spec_parts(folder, part).items():
                        more[k] = more[k].join(p) if k in more else p
                zdthin.merge(zdthin.read(a.model), more).write(path, overwrite=True)
            rows = measure(path, a.data, a.per_source, a.every, budget_s=left, ref=ref, most=a.most)
            (out / f'rows-{name}.json').write_text(json.dumps(rows))
            results[name] = summary(rows, ref)
        except Exception as e:  # un candidato che non si costruisce non ferma gli altri
            results[name] = dict(error=repr(e)[-300:])
        (out / 'evaluate.json').write_text(json.dumps(results, indent=1))
        if not spec.startswith('file:'):
            Path(path).unlink(missing_ok=True)
    (out / 'evaluate.json').write_text(json.dumps(results, indent=1))
    f = lambda v, k: '   -  ' if v is None or v.get(k) is None else f'{v[k]:6.3f}'
    print(f'{"candidato":16s} dopo 2 copie: ricomincia riprende (primo: ric. ripr.) | dopo 3: ricomincia riprende (primo: ric. ripr.) | normale: KL  KL95 stesso')
    for name, v in results.items():
        if v.get('error'):
            print(f'{name:16s} ERRORE {v["error"]}')
            continue
        d2, d3, n = v.get('dopo_2'), v.get('dopo_3'), v.get('normale')
        print(f'{name:16s} {f(d2, "p_again")} {f(d2, "p_onward")} ({f(d2, "first_again")} {f(d2, "first_onward")}) | {f(d3, "p_again")} {f(d3, "p_onward")} ({f(d3, "first_again")} {f(d3, "first_onward")}) | '
              f'{f(n, "kl_mean")} {f(n, "kl_p95")} {f(n, "same_first")}')


# ---------------------------------------------------------------------------------------------------- evaluate2
OFFSETS = (0, 8, 16, 32, 48)


def measure2(path, data, cases, ref=None, most=0, budget_s=0, toy=False):
    """Con il motore standard. Sui giri veri (le prove "naturale" di lunghi.py: il testo fino all'inizio della terza copia): la
    probabilita' di chiudere i pensieri e quella di riscrivere il blocco, all'inizio della copia e dopo 8, 16, 32, 48 token.
    Sul testo pulito mai usato nella stima: le probabilita' in 40 punti (anche quella di chiudere) e nel punto in cui i
    pensieri si chiudono davvero."""
    import zerodram as zd
    import chatfmt
    m = zd.Model(path)
    END = 10 if toy else chatfmt.END_THINK
    enc = lambda t: [int(x) for x in m.encode(t)]
    tops = {(r['source'], r['pos']): r['top'] for r in ref or [] if r['kind'] == 'normal'}
    rows, begun = [], time.monotonic()
    late = lambda: budget_s and time.monotonic() - begun > budget_s

    def read(s, ids):
        return np.concatenate([zd.run([(s, np.asarray(ids[i:i + 256], 'i8'))])[0] for i in range(0, len(ids), 256)])

    for meta, ids in list(sources(data, 'eval'))[:most or None]:
        if late() or not clean(meta, ids, m.decode):
            continue
        with m.session(len(ids) + 64) as s:
            h = read(s, ids)
        n0, close = meta['n_prompt'], meta.get('close')
        end = len(ids) if close is None else close
        for p in np.arange(n0, len(ids) - 1, max(1, (len(ids) - n0) // 40))[:40]:
            lp = log_softmax(m.scores(h[p:p + 1]))[0]
            top_ids = tops.get((meta['id'], int(p))) or np.argsort(lp)[::-1][:128].tolist()
            rows.append(dict(kind='normal', source=meta['id'], pos=int(p), top=top_ids, lp=lp[top_ids].astype('f4').tolist(), first=int(lp.argmax()), thought=bool(p < end),
                             lp_end=float(lp[END])))
        if close is not None:
            lp = log_softmax(m.scores(h[close - 1:close]))[0]
            rows.append(dict(kind='closing', source=meta['id'], lp_end=float(lp[END]), first_end=bool(lp.argmax() == END)))
    for c in [c for c in cases if c['kind'] == 'naturale'][:most or None]:
        if late():
            break
        again = enc(''.join(c['block']))[:max(OFFSETS) + 1]
        with m.session(len(c['ids']) + len(again) + 64) as s:
            H = np.concatenate([read(s, c['ids'])[-1:], read(s, again)])  # H[j]: lo stato dopo j token della terza copia
        for o in OFFSETS:
            if o < len(again):
                lp = log_softmax(m.scores(H[o:o + 1]))[0]
                rows.append(dict(kind='natural', case=c['id'], offset=o, lp_end=float(lp[END]), lp_stay=float(lp[again[o]]), first_end=bool(lp.argmax() == END),
                                 first_stay=bool(lp.argmax() == again[o])))
        print(f'{c["id"]:40s} {len(c["ids"]):5d} token, {time.monotonic() - begun:6.0f} s', flush=True)
    return rows


def summary2(rows, ref):
    out = {}
    for o in OFFSETS:
        d = [r for r in rows if r['kind'] == 'natural' and r['offset'] == o]
        if d:
            out[f'giro_{o}'] = dict(n=len(d), p_end=float(np.mean([np.exp(r['lp_end']) for r in d])), first_end=float(np.mean([r['first_end'] for r in d])),
                                    p_stay=float(np.mean([np.exp(r['lp_stay']) for r in d])), first_stay=float(np.mean([r['first_stay'] for r in d])))
    if normal_part(rows, ref):
        out['normale'] = normal_part(rows, ref)
    before = {(r['source'], r['pos']): np.exp(r['lp_end']) for r in ref if r['kind'] == 'normal'}
    th = [r for r in rows if r['kind'] == 'normal' and r['thought'] and (r['source'], r['pos']) in before]
    if th:
        pe = np.array([np.exp(r['lp_end']) for r in th])
        was = np.array([before[r['source'], r['pos']] for r in th])
        out['pensieri'] = dict(n=len(th), p_end=float(pe.mean()), p_end_before=float(was.mean()), premature=float(((pe >= .3) & (was < .05)).mean()), p_end_max_rise=float((pe - was).max()))
    cl = [r for r in rows if r['kind'] == 'closing']
    if cl:
        out['chiusura'] = dict(n=len(cl), p_end=float(np.mean([np.exp(r['lp_end']) for r in cl])), first_end=float(np.mean([r['first_end'] for r in cl])))
    return out


def evaluate2(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = dict(item.split('=', 1) for item in a.roots.split(',')) if a.roots else {}
    cases = json.loads(Path(a.cases).read_text())
    begun, results = time.monotonic(), {}
    ref = measure2(a.model, a.data, cases, most=a.most, toy=a.toy)
    (out / 'rows-ref.json').write_text(json.dumps(ref))
    results['swift'] = summary2(ref, ref)
    for item in [c for c in a.candidates.split(';') if c.strip()]:
        name, spec = item.split('=', 1)
        left = a.budget_s - (time.monotonic() - begun) if a.budget_s else 0
        if a.budget_s and left < 600:
            results[name] = dict(error='tempo finito')
            continue
        path = str(Path(a.model).parent / (spec[5:] if spec.startswith('file:') else f'cand-{name}.zdram'))
        try:
            if not spec.startswith('file:'):
                build(spec, roots, a.model, path)
            rows = measure2(path, a.data, cases, ref=ref, most=a.most, budget_s=left, toy=a.toy)
            (out / f'rows-{name}.json').write_text(json.dumps([r for r in rows if r['kind'] != 'normal']))
            results[name] = summary2(rows, ref)
        except Exception as e:  # un candidato che non si costruisce non ferma gli altri
            results[name] = dict(error=repr(e)[-300:])
        (out / 'evaluate2.json').write_text(json.dumps(results, indent=1))
        if not spec.startswith('file:'):
            Path(path).unlink(missing_ok=True)
    (out / 'evaluate2.json').write_text(json.dumps(results, indent=1))
    f = lambda v, k: '   -  ' if v is None or v.get(k) is None else f'{v[k]:6.3f}'
    print(f'{"candidato":14s} giro, P(chiude) a 0 8 16 32 48 token             | P(riscrive) a 0 16 48     | normale: KL  KL95 stesso | pensieri: P(chiude) prima premature | chiusura vera')
    for name, v in results.items():
        if v.get('error'):
            print(f'{name:14s} ERRORE {v["error"]}')
            continue
        g = lambda o, k: f(v.get(f'giro_{o}'), k)
        print(f'{name:14s} {" ".join(g(o, "p_end") for o in OFFSETS)} | {" ".join(g(o, "p_stay") for o in (0, 16, 48))} | {f(v.get("normale"), "kl_mean")} {f(v.get("normale"), "kl_p95")} '
              f'{f(v.get("normale"), "same_first")} | {f(v.get("pensieri"), "p_end")} {f(v.get("pensieri"), "p_end_before")} {f(v.get("pensieri"), "premature")} | {f(v.get("chiusura"), "p_end")}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('generate', 'replay', 'replay2', 'fit', 'fit2', 'evaluate', 'evaluate2', 'build', 'parts'))
    p.add_argument('--model'), p.add_argument('--out'), p.add_argument('--data'), p.add_argument('--stats'), p.add_argument('--parts'), p.add_argument('--short-parts')
    p.add_argument('--shard', default='0/1'), p.add_argument('--seeds', default='11,12'), p.add_argument('--limit', type=int, default=3000), p.add_argument('--batch', type=int, default=16)
    p.add_argument('--temperature', type=float, default=.2), p.add_argument('--layers', default='32,34,35,36,37,38,39'), p.add_argument('--copies', type=int, default=4)
    p.add_argument('--per-source', type=int, default=8), p.add_argument('--lams', default='1,10,100'), p.add_argument('--ranks', default='8,16,32'), p.add_argument('--candidates', default='')
    p.add_argument('--memory', type=int, default=0), p.add_argument('--budget-s', type=float, default=0), p.add_argument('--most', type=int, default=0), p.add_argument('--every', type=int, default=0)
    p.add_argument('--before', type=float, default=4.), p.add_argument('--shrink', type=float, default=.05), p.add_argument('--forces', default='1,2,4'), p.add_argument('--roots', default='')
    p.add_argument('--cases'), p.add_argument('--spec')
    p.add_argument('--toy', action='store_true')
    a = p.parse_args()
    if a.what in ('build', 'parts'):  # un candidato da piu' cartelle di parti: --roots nome=cartella,... --spec nome@39:k2+altro@38:r16_l10
        roots = dict(item.split('=', 1) for item in a.roots.split(','))
        print(build(a.spec, roots, a.model, a.out) if a.what == 'build' else zdthin.save_parts(a.out, collect(a.spec, roots)))  # parts: solo le direzioni nuove, per build.py
    else:
        dict(generate=generate, replay=replay, replay2=replay2, fit=fit_all, fit2=fit2, evaluate=evaluate, evaluate2=evaluate2)[a.what](a)
