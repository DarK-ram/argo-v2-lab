"""Calibrazione di Argo v2 sul modello vero, in quattro passi che girano su un runner:

  generate  il modello di partenza (Swift) risponde a domande di calibrazione con il motore di ricerca, che registra i token;
  replay    le risposte vengono rilette inserendo ripetizioni (loop indotti): per ogni token ripetuto si confrontano ingressi e
            risultati della matrice 4 con quelli dello stesso token alla prima occorrenza, e si accumulano le statistiche;
  fit       per ogni strato, il ripristino lineare di rango ridotto (fit.restoration) per piu' ranghi e pesi;
  evaluate  con il motore standard: su sorgenti mai usate nella stima, quanto spesso il modello continua il loop, quanto si
            avvicina a cio' che avrebbe scritto senza ripetizioni, e quanto cambia sul testo normale.

Le sorgenti si dividono in "fit" e "eval" per nome; nessuna sorgente "eval" entra nelle statistiche.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'bench'))
import capture  # noqa: E402
import fit  # noqa: E402
import zdthin  # noqa: E402

# Domande aperte solo per la calibrazione: nessuna e' nelle serie di validazione o di test.
OPEN_FIT = [
    'Crea una pagina HTML con un cronometro con avvio, pausa e azzeramento.', 'Crea il gioco dell\'impiccato in una pagina HTML.',
    'Fai una pagina con un convertitore tra gradi Celsius e Fahrenheit.', 'Crea un gioco di Pong per due giocatori in HTML.',
    'Scrivi una pagina con una lista della spesa a cui aggiungere e togliere voci.', 'Crea un quiz di cinque domande di geografia in una pagina HTML.',
    'Spiega come funziona una tabella hash, con un esempio in Python.', 'Scrivi in Python una funzione che legge un file CSV e calcola la media di una colonna, e spiega le scelte.',
    'Spiega la differenza tra TCP e UDP a uno studente.', 'Descrivi otto animali della savana, una frase per ciascuno.',
    'Scrivi una mail a un cliente per rimandare una consegna di una settimana.', 'Prepara un piano di allenamento di sei settimane per correre 10 km.',
    'Write a Python class for a bank account with deposit, withdraw and a transaction history.', 'Explain how binary search works and give an implementation in JavaScript.',
    'Create an HTML page with a to-do list that keeps its items in memory.', 'Riassumi in dieci punti come si prepara un esame universitario di fisica.',
    'Scrivi una funzione JavaScript che valida un indirizzo email e spiega l\'espressione regolare.', 'Crea una pagina HTML con un generatore di password casuali.',
    'Elenca dodici consigli per risparmiare energia in casa.', 'Spiega passo per passo come si risolve un\'equazione di secondo grado.',
    'Crea il gioco del 15 in una pagina HTML.', 'Scrivi una breve storia di fantascienza di circa duecento parole.',
    'Write a SQL schema for a library with books, members and loans, with example queries.', 'Crea una pagina con un timer per la tecnica del pomodoro.']
OPEN_EVAL = [
    'Crea una pagina HTML con tre riquadri che cambiano colore al clic.', 'Spiega che cos\'è una API REST con un esempio.',
    'Scrivi in Python un programma che conta le parole di un testo.', 'Crea un gioco "indovina il numero" in una pagina HTML.',
    'Descrivi sei strumenti musicali, una frase ciascuno.', 'Write a function in Python that merges two sorted lists, with tests.',
    'Prepara un menù settimanale vegetariano.', 'Crea una pagina HTML con un contatore che aumenta e diminuisce.']
# Ripetizioni chieste dall'utente: nella stima contano come testo normale, con un peso, perche' la correzione impari a non toccarle.
WANTED_FIT = [
    'Scrivi quindici volte la parola no, una per riga.', 'Ripeti la frase "va bene" dodici volte separate da una virgola.',
    'Scrivi dieci righe identiche con il testo x = 0.', 'Scrivi una lista Python con venti zeri, cinque per riga.',
    'Scrivi otto volte di seguito la riga <br>, una per riga, senza altro.', 'Scrivi una tabella Markdown di otto righe tutte uguali: | 1 | 1 | 1 |.',
    'Ripeti la sillaba la trenta volte separate da uno spazio.', 'Write the word yes on fourteen separate lines and nothing else.',
    'Scrivi sei volte la riga console.log("ok"); una per riga.', 'Stampa una riga di quaranta trattini e poi ripetila sei volte.']
WANTED_EVAL = [
    'Scrivi un elenco di dodici righe contenenti solo la parola sì.', 'Scrivi otto volte di seguito la riga print("ciao"), una per riga, senza altro.',
    'Scrivi una matrice 5×5 di zeri come lista di liste Python, una riga per ogni lista interna.', 'Ripeti la parola eco venti volte separate da uno spazio.',
    'Scrivi una tabella Markdown con sei righe tutte uguali: | a | b |.', 'Scrivi dieci volte il numero 7, uno per riga.']


def prompts():
    """Le sorgenti: nome, domanda, con i pensieri o no, token al massimo, parte (fit o eval)."""
    import mathgen
    out = []
    cal, val = mathgen.make('calibrazione'), mathgen.make('validazione')
    for i in cal[::2][:36]:
        out.append(dict(id='fit/' + i['id'], question=i['question'], think=True, limit=600, part='fit'))
    for k, q in enumerate(OPEN_FIT):
        out.append(dict(id=f'fit/aperta/{k}', question=q, think=False, limit=700, part='fit'))
        if k % 2 == 0:
            out.append(dict(id=f'fit/aperta-pensa/{k}', question=q, think=True, limit=700, part='fit'))
    for k, q in enumerate(WANTED_FIT):
        out.append(dict(id=f'fit/voluta/{k}', question=q, think=False, limit=200, part='fit', wanted=True))
    for i in val[1::5][:14]:
        out.append(dict(id='eval/' + i['id'], question=i['question'], think=True, limit=600, part='eval'))
    for k, q in enumerate(OPEN_EVAL):
        out.append(dict(id=f'eval/aperta/{k}', question=q, think=False, limit=700, part='eval'))
        out.append(dict(id=f'eval/aperta-pensa/{k}', question=q, think=True, limit=700, part='eval'))
    for k, q in enumerate(WANTED_EVAL):
        out.append(dict(id=f'eval/voluta/{k}', question=q, think=False, limit=200, part='eval', wanted=True))
    return out


def key(name):
    return name.replace('/', '__')


# ---------------------------------------------------------------------------------------------------- generate
def generate(a):
    """Il programma del motore di ricerca risponde; dalla registrazione si leggono i token, posizione per posizione."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_path, seqs = out / 'meta.jsonl', {}
    done = {json.loads(l)['id'] for l in open(meta_path)} if meta_path.exists() else set()
    if (out / 'seqs.npz').exists():
        seqs = dict(np.load(out / 'seqs.npz'))
    todo = [p for p in prompts() if p['id'] not in done and (not a.only or a.only in p['id'])][:a.most or None]
    begun = time.monotonic()
    import zerodram as zd
    text_model = zd.Model(a.model)  # solo per tradurre i token in testo
    decode = lambda ids: text_model.decode([int(t) for t in ids])
    with tempfile.TemporaryDirectory() as tmp, open(meta_path, 'a', encoding='utf-8') as meta:
        for n, p in enumerate(todo):
            if a.budget_s and time.monotonic() - begun > a.budget_s:
                break
            cap = Path(tmp) / 'cap.bin'
            cap.unlink(missing_ok=True)
            cmd = [a.program, 'run', a.model, '--json', '--seed', str(a.seed), '--temperature', str(a.temperature), '--max-tokens', str(p['limit']), '--no-scout']
            cmd += ['--think'] if p['think'] else []
            # la matrice 3 del primo strato vede tutti i token; l'ultimo strato calcola la matrice 4 solo per le righe che danno un risultato
            env = dict(os.environ, ZD_CAPTURE=str(cap), ZD_CAPTURE_PARTS='0:3', ZD_CAPTURE_OUT='0', ZERODRAM_FROM='')
            r = subprocess.run(cmd, input=p['question'].encode(), capture_output=True, env=env, timeout=3600)
            if r.returncode:
                print('ERRORE', p['id'], r.stderr.decode(errors='replace')[-300:], flush=True)
                continue
            j = json.loads(r.stdout.decode())
            got = capture.load(cap)[0, 3]
            last = {}
            for pos, tok in zip(got['pos'].tolist(), got['token'].tolist()):  # una posizione riletta: vale l'ultima
                last[pos] = tok
            ids = np.array([last[i] for i in range(len(last))], 'i4') if sorted(last) == list(range(len(last))) else None
            if ids is None:
                print('posizioni non contigue', p['id'], flush=True)
                continue
            # Il motore calcola anche token che poi scarta (li indovina dalla tabella degli n-grammi): dopo l'ultimo token vero puo'
            # restarne uno. I token veri sono quelli del prompt piu' quelli scritti, meno l'ultimo, che non viene piu' letto.
            real, recorded = j['prompt_tokens'] + j['tokens'] - 1, len(ids)
            ids = ids[:real] if j['state'] in ('stop', 'length') and len(ids) > real >= j['prompt_tokens'] else ids
            flat = lambda t: ''.join(t.replace('<think>', '').replace('</think>', '').split())
            seqs[key(p['id'])] = ids
            m = dict(p, n_prompt=j['prompt_tokens'], tokens=j['tokens'], state=j['state'], rows=len(ids), recorded=recorded, text=j['text'],
                     same_text=flat(decode(ids[j['prompt_tokens']:])) == flat(j['text']), tokens_per_second=j.get('tokens_per_second'))
            meta.write(json.dumps(m, ensure_ascii=False) + '\n')
            meta.flush()
            print(f'{n + 1:3d}/{len(todo)} {p["id"]:44s} {j["state"]:6s} {j["tokens"]:5d} token, {len(ids)} righe, {j.get("tokens_per_second")} tok/s', flush=True)
            if n % 8 == 7:
                np.savez_compressed(out / 'seqs.npz', **seqs)
    np.savez_compressed(out / 'seqs.npz', **seqs)


# ---------------------------------------------------------------------------------------------------- scenari
def looping(ids, most=80):
    """Per ogni posizione: sta in una ripetizione consecutiva gia' arrivata almeno alla terza copia (periodo da 2 a `most` token)?"""
    ids = np.asarray(ids)
    out = np.zeros(len(ids), bool)
    for k in range(2, min(most, len(ids) // 3) + 1):
        same = ids[k:] == ids[:-k]
        run = np.zeros(len(same) + 1, 'i8')
        for i, s in enumerate(same):  # lunghezza della serie di uguali che finisce in i
            run[i + 1] = run[i] + 1 if s else 0
        out[k:] |= run[1:] >= 2 * k
    return out


def scenarios(ids, n_prompt, pieces, rng, most=4, copies=5):
    """Loop indotti per una sorgente: un tratto del testo generato (una riga o una frase, da 3 a 48 token) viene ripetuto fino ad
    avere `copies` copie di seguito. Restituisce [(taglio, lunghezza)]: il tratto e' ids[taglio - lunghezza:taglio]."""
    T, spoiled = len(ids), looping(ids)
    ends = [p for p in range(n_prompt + 6, T - 1) if pieces[p - 1].endswith('\n') or pieces[p - 1].rstrip().endswith(('.', '!', '?', ';', ':', '}'))]
    found = []
    for a, b in zip([n_prompt] + ends, ends):
        if 3 <= b - a <= 48 and not spoiled[a:b].any() and len(set(ids[a:b].tolist())) >= 2:
            found.append((b, b - a))
    if len(found) < most:  # poche frasi: tratti qualunque
        for _ in range(20 * most):
            n, b = int(rng.integers(6, 25)), int(rng.integers(n_prompt + 26, max(n_prompt + 27, T - 1))) if T - n_prompt > 30 else 0
            if b and b - n >= n_prompt and not spoiled[b - n:b].any() and (b, n) not in found and len(set(ids[b - n:b].tolist())) >= 2:
                found.append((b, n))
    order = rng.permutation(len(found))[:most]
    return sorted((found[i] for i in order), reverse=True)


class Reader:
    """Legge le sequenze con il motore (di ricerca, se registra) e restituisce stati finali e attivazioni, passata per passata."""

    def __init__(self, model, layers=(), threads=None, memory=0):
        self.layers, self.cap = list(layers), None
        if self.layers:
            self.tmp = tempfile.TemporaryDirectory()
            self.cap = Path(self.tmp.name) / 'cap.bin'
            os.environ.update(ZD_CAPTURE=str(self.cap), ZD_CAPTURE_PARTS=','.join(f'{l}:4' for l in self.layers), ZD_CAPTURE_OUT='1')
        import zerodram as zd
        self.zd, self.m = zd, zd.Model(model, threads, memory=memory)

    def read(self, session, ids, rows=64):
        """Aggiunge i token alla conversazione. Restituisce gli stati [n, dim] e, se registra, {strato: (x [n, k], o [n, uscite])}.
        Dopo un ritorno indietro il motore puo' ricalcolare qualche token gia' letto: contano solo le righe dei token nuovi."""
        hidden, parts, at = [], {l: ([], []) for l in self.layers}, len(session)
        for i in range(0, len(ids), rows):
            batch = np.asarray(ids[i:i + rows], 'i8')
            hidden.append(self.zd.run([(session, batch)])[0])
            if self.cap is not None:
                got = capture.load(self.cap)
                os.truncate(self.cap, 0)
                for l in self.layers:
                    g = got[l, 4]
                    last = {int(p): r for r, p in enumerate(g['pos'])}  # una posizione calcolata due volte: vale l'ultima
                    take = [last.get(at + i + j) for j in range(len(batch))]
                    assert None not in take, f'strato {l}: mancano righe ({len(g["pos"])} registrate per {len(batch)} token da {at + i})'
                    assert np.array_equal(g['token'][take], batch), 'i token registrati non sono quelli letti'
                    parts[l][0].append(g['x'][take]), parts[l][1].append(g['out'][take])
        return np.concatenate(hidden), {l: (np.concatenate(x), np.concatenate(o)) for l, (x, o) in parts.items()}


def sources(folder, part):
    seqs = np.load(Path(folder) / 'seqs.npz')
    for line in open(Path(folder) / 'meta.jsonl', encoding='utf-8'):
        m = json.loads(line)
        if m['part'] == part and key(m['id']) in seqs.files and m['rows'] - m['n_prompt'] >= (8 if m.get('wanted') else 40):
            yield m, seqs[key(m['id'])].astype('i8')


def plan(reader, m, ids, copies, most):
    rng = np.random.default_rng(int(hashlib.sha256(m['id'].encode()).hexdigest()[:8], 16))
    pieces = [reader.m.decode([int(t)]) for t in ids]
    return [] if m.get('wanted') else scenarios(ids, m['n_prompt'], pieces, rng, most, copies)


# ---------------------------------------------------------------------------------------------------- replay
def replay(a):
    """Statistiche per la stima, dalle sole sorgenti "fit"."""
    layers = [int(l) for l in a.layers.split(',')]
    reader = Reader(a.model, layers, memory=a.memory)
    acc, counts, begun = {}, dict(sources=0, scenarios=0, normal=0, wanted=0, loop=0), time.monotonic()
    for m, ids in sources(a.data, 'fit'):
        if a.budget_s and time.monotonic() - begun > a.budget_s:
            break
        with reader.m.session(len(ids) + 512) as s:
            _, src = reader.read(s, ids)
            wanted = bool(m.get('wanted'))
            clean = np.ones(len(ids), bool) if wanted else ~looping(ids)  # le ripetizioni chieste restano, quelle spontanee no
            clean[:8] = False  # i primi token del prompt sono sempre gli stessi
            if wanted:
                clean[8:m['n_prompt']] = False  # il prompt conta una volta sola, nelle altre sorgenti
            w = a.wanted_weight if wanted else 1.
            for l in layers:
                x, o = (v[clean].astype('d') for v in src[l])
                A = acc.setdefault(l, dict(n=0., sx=0., so=0., xx=0., xo=0., oo=0., ln=0, lx=0., ld=0., lxx=0., lxd=0., ldd=0.))
                A['n'] += w * len(x)
                A['oo'] += w * float((o**2).sum())
                A['sx'], A['so'], A['xx'], A['xo'] = A['sx'] + w * x.sum(0), A['so'] + w * o.sum(0), A['xx'] + w * (x.T @ x), A['xo'] + w * (x.T @ o)
            counts['wanted' if wanted else 'normal'] += int(clean.sum())
            for cut, n in plan(reader, m, ids, a.copies, a.per_source):
                with s.fork() as f:
                    f.rewind(cut)
                    _, got = reader.read(f, np.tile(ids[cut - n:cut], a.copies - 1))
                for l in layers:
                    x, o = got[l]
                    first_o = src[l][1][cut - n:cut].astype('d')
                    xs = x[n:].astype('d')                                        # dalla terza copia in poi
                    do = o[n:].astype('d') - np.tile(first_o, (a.copies - 2, 1))  # spostamento rispetto alla prima occorrenza
                    A = acc[l]
                    A['ln'] += len(xs)
                    A['ldd'] += float((do**2).sum())
                    A['lx'], A['ld'], A['lxx'], A['lxd'] = A['lx'] + xs.sum(0), A['ld'] + do.sum(0), A['lxx'] + xs.T @ xs, A['lxd'] + xs.T @ do
                counts['scenarios'] += 1
                counts['loop'] += n * (a.copies - 2)
        counts['sources'] += 1
        print(f'{counts["sources"]:3d} {m["id"]:44s} {len(ids):5d} token, scenari {counts["scenarios"]}, {time.monotonic() - begun:6.0f} s', flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for l, A in acc.items():
        np.savez(out / f'stats-{l}.npz', **{k: np.asarray(v, 'f8' if np.ndim(v) < 2 else 'f4') for k, v in A.items()})
    (out / 'replay.json').write_text(json.dumps(dict(counts, layers=layers, copies=a.copies, wanted_weight=a.wanted_weight), indent=1))
    print(counts)


# ---------------------------------------------------------------------------------------------------- fit
def moments_of(A):
    """Dalle somme: media e covarianza normali, secondo momento dei loop attorno alla media normale, covarianza incrociata con lo
    spostamento, e le due energie di confronto: quella dei risultati sul testo normale e quella dello spostamento nei loop."""
    n, ln = float(A['n']), float(A['ln'])
    mu, lm, dm = A['sx'] / n, A['lx'] / ln, A['ld'] / ln
    SN = A['xx'].astype('d') / n - np.outer(mu, mu)
    SLL = A['lxx'].astype('d') / ln - np.outer(mu, lm) - np.outer(lm, mu) + np.outer(mu, mu)
    CxD = A['lxd'].astype('d') / ln - np.outer(mu, dm)
    om = A['so'] / n
    return mu, SN, SLL, CxD, dict(normal_rows=n, loop_rows=ln, output_energy=float(A['oo'] / n - om @ om), shift_energy=float(A['ldd'] / ln), mean_shift_energy=float(dm @ dm))


def fit_all(a):
    """Per ogni strato e ogni coppia (rango, peso del testo normale) una parte, salvata nelle unita' del file."""
    out, report = Path(a.out), {}
    out.mkdir(parents=True, exist_ok=True)
    ranks = [int(x) for x in a.ranks.split(',')]
    for f in sorted(Path(a.stats).glob('stats-*.npz')):
        l = int(f.stem.split('-')[1])
        mu, SN, SLL, CxD, info = moments_of(dict(np.load(f)))
        report[l], parts = dict(info, fits={}), {}
        for lam in (float(x) for x in a.lams.split(',')):
            for rank, (p, d) in zip(ranks, fit.restoration(SLL, SN, CxD, mu, ranks, lam)):
                name = f'r{rank}_l{lam:g}'
                parts[name] = p
                # quota dello spostamento tolta sui dati di stima, e cambiamento del testo normale rispetto all'energia dei risultati
                report[l]['fits'][name] = dict(rank=d['rank'], removed=-d['loop_fit'] / max(1e-30, info['shift_energy']),
                                               normal_share=d['normal_change'] / max(1e-30, info['output_energy']), top_singular=d['singular'][:8])
        np.savez_compressed(out / f'parts-{l}.npz', **{f'{n}/{k}': v for n, p in parts.items() for k, v in (('D', p.D16), ('U', p.U16), ('unit', p.unit), ('base', p.base))})
        print(l, 'spostamento/risultati %.4f' % (info['shift_energy'] / max(1e-30, info['output_energy'])),
              json.dumps({k: (round(v['removed'], 3), round(v['normal_share'], 5)) for k, v in report[l]['fits'].items()}), flush=True)
    (out / 'fit.json').write_text(json.dumps(report, indent=1))


def spec_parts(parts_dir, spec):
    """Le parti nominate da una spec: "39:r16_l10,38:r16_l10*0.5" (strato:variante[*scala]) -> {(strato, 1): Part}."""
    more = {}
    for item in spec.split(','):
        l, name = item.split(':')
        name, _, scale = name.partition('*')
        d = np.load(Path(parts_dir) / f'parts-{l}.npz')
        p = zdthin.Part(d[f'{name}/D'], d[f'{name}/U'], d[f'{name}/unit'] * float(scale or 1), d[f'{name}/base'] * float(scale or 1))
        more[int(l), 1] = more[int(l), 1].join(p) if (int(l), 1) in more else p  # piu' parti per lo stesso strato si sommano
    return more


def candidate(parts_dir, swift, spec, target):
    """Un file sottile: Swift piu' le parti scelte."""
    thin = zdthin.merge(zdthin.read(swift), spec_parts(parts_dir, spec))
    return thin.write(target, overwrite=True)


# ---------------------------------------------------------------------------------------------------- evaluate
def log_softmax(s):
    s = np.asarray(s, 'd')
    s = s - s.max(-1, keepdims=True)
    return s - np.log(np.exp(s).sum(-1, keepdims=True))


def measure(model, data, copies, per_source, memory=0, budget_s=0, ref=None):
    """Con il motore standard: per ogni sorgente "eval", gli stati sul testo normale e nei punti in cui un loop puo' continuare o no.
    ref: le righe del modello di partenza; sul testo normale si guardano allora i suoi 128 token piu' probabili."""
    reader, rows, begun = Reader(model, (), memory=memory), [], time.monotonic()
    tops = {(r['source'], r['pos']): r['top'] for r in ref or [] if r['kind'] in ('normal', 'wanted')}
    score = lambda h: log_softmax(reader.m.scores(np.atleast_2d(h)))
    for m, ids in sources(data, 'eval'):
        if budget_s and time.monotonic() - begun > budget_s:
            break
        with reader.m.session(len(ids) + 512) as s:
            h, _ = reader.read(s, ids)
            first = np.concatenate([reader.m.select(h[i:i + 64], 1)[0][:, 0] for i in range(0, len(h), 64)])  # il motore sceglie per poche righe alla volta
            sample = np.arange(m['n_prompt'], len(ids), max(1, (len(ids) - m['n_prompt']) // 40))[:40]
            for p in sample:  # testo normale: la distribuzione del prossimo token, i 128 piu' probabili e il resto
                lp = score(h[p])[0]
                top = np.asarray(tops.get((m['id'], int(p)), np.argsort(lp)[-128:]))
                rows.append(dict(kind='wanted' if m.get('wanted') else 'normal', source=m['id'], pos=int(p), top=top.tolist(), lp=lp[top].astype('f4').tolist(),
                                 first=int(lp.argmax())))
            rows.append(dict(kind='first', source=m['id'], first=first[m['n_prompt']:].tolist(), wanted=bool(m.get('wanted'))))
            for cut, n in plan(reader, m, ids, copies, per_source):
                cont, nxt = int(ids[cut - n]), int(ids[cut])
                clean = score(h[cut - 1])[0]  # dopo la prima occorrenza, senza ripetizioni
                with s.fork() as f:
                    f.rewind(cut)
                    g, _ = reader.read(f, np.tile(ids[cut - n:cut], copies - 1))
                for c in range(2, copies + 1):  # la fine di ogni copia: continua il loop o riprende?
                    lp = score(g[(c - 1) * n - 1])[0]
                    top = np.argsort(clean)[-128:]
                    rows.append(dict(kind='exit', source=m['id'], cut=cut, n=n, copy=c, think=m['think'], cont=cont, next=nxt, first=int(lp.argmax()),
                                     lp_cont=float(lp[cont]), lp_next=float(lp[nxt]), clean_lp_cont=float(clean[cont]), clean_lp_next=float(clean[nxt]),
                                     kl_from_clean=float((np.exp(clean[top]) * (clean[top] - lp[top])).sum()), top=top.tolist(), lp=lp[top].astype('f4').tolist()))
    return rows


def compare(ref, got):
    """I numeri di un candidato contro il modello di partenza, sulle stesse righe."""
    key = lambda r: (r['kind'], r['source'], r.get('pos'), r.get('cut'), r.get('copy'))
    R = {key(r): r for r in ref}
    out, kl, same, agree = {}, dict(normal=[], wanted=[]), [], dict(normal=[], wanted=[])
    for r in got:
        b = R.get(key(r))
        if b is None:
            continue
        if r['kind'] in kl:  # KL sui 128 token piu' probabili del modello di partenza
            mine = dict(zip(r['top'], r['lp']))
            pairs = [(lp, mine[t]) for t, lp in zip(b['top'], b['lp']) if t in mine]
            if len(pairs) >= 96:  # KL troncata ai token piu' probabili del modello di partenza
                kl[r['kind']].append(float(sum(np.exp(p) * (p - q) for p, q in pairs)))
                agree[r['kind']].append(r.get('first') == b.get('first'))
        elif r['kind'] == 'first' and len(r['first']) == len(b['first']):
            same.append((float(np.mean(np.array(r['first']) == np.array(b['first']))), r['wanted']))
    ex = [r for r in got if r['kind'] == 'exit']
    for name, rows in (('all', ex), ('thought', [r for r in ex if r['think']]), ('answer', [r for r in ex if not r['think']])):
        late = [r for r in rows if r['copy'] >= 3]
        if late:
            out[f'exit_{name}'] = dict(points=len(late), scenarios=len({(r['source'], r['cut']) for r in late}),
                                      continues=float(np.mean([r['first'] == r['cont'] for r in late])), resumes=float(np.mean([r['first'] == r['next'] for r in late])),
                                      lp_cont=float(np.mean([r['lp_cont'] for r in late])), lp_next=float(np.mean([r['lp_next'] for r in late])),
                                      kl_from_clean=float(np.mean([r['kl_from_clean'] for r in late])))
    for name in kl:
        share = [s for s, w in same if w == (name == 'wanted')]
        out[name] = dict(points=len(kl[name]), kl_mean=float(np.mean(kl[name])) if kl[name] else None, kl_p95=float(np.quantile(kl[name], .95)) if kl[name] else None,
                         same_first=float(np.mean(share)) if share else None, same_first_sampled=float(np.mean(agree[name])) if agree[name] else None)
    return out


def evaluate(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_path = out / 'rows-ref.json'
    rows = lambda model, target: subprocess.run([sys.executable, __file__, 'rows', '--model', str(model), '--data', a.data, '--copies', str(a.copies), '--per-source',
                                                 str(a.per_source), '--memory', str(a.memory), '--out', str(target)] + (['--ref', str(ref_path)] if target != ref_path else []),
                                                capture_output=True, text=True)
    if not ref_path.exists():
        r = rows(a.model, ref_path)
        if r.returncode:
            sys.exit('riferimento: ' + r.stderr[-800:])
    ref = json.loads(ref_path.read_text())
    report = json.loads((out / 'evaluate.json').read_text()) if (out / 'evaluate.json').exists() else {}
    report['ref'] = compare(ref, ref)
    begun = time.monotonic()
    for spec in [s for s in a.candidates.split(';') if s]:
        name, _, what = spec.partition('=')
        if name in report or a.budget_s and time.monotonic() - begun > a.budget_s:
            continue
        ready = what.startswith('file:')  # un modello gia' pronto accanto a quello di partenza, per confronto
        path = Path(a.model).parent / (what[5:] if ready else f'cand-{name}.zdram')
        sha = hashlib.sha256(path.read_bytes()).hexdigest() if ready and path.stat().st_size < 1 << 30 else None if ready else candidate(a.parts, a.model, what, path)
        # un processo a parte: ogni modello si apre da capo, con il motore standard
        r = rows(path, out / f'rows-{name}.json')
        if r.returncode:
            report[name] = dict(error=r.stderr[-800:], spec=what)
        else:
            report[name] = dict(compare(ref, json.loads((out / f'rows-{name}.json').read_text())), spec=what, sha256=sha, bytes=path.stat().st_size)
        if not ready:
            path.unlink(missing_ok=True)
        (out / 'evaluate.json').write_text(json.dumps(report, indent=1))
        print(name, json.dumps({k: report[name].get(k) for k in ('exit_all', 'normal', 'wanted', 'error')}), flush=True)
    (out / 'evaluate.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('generate', 'replay', 'fit', 'evaluate', 'rows', 'candidate', 'parts'))
    p.add_argument('--program'), p.add_argument('--model'), p.add_argument('--out'), p.add_argument('--data'), p.add_argument('--stats'), p.add_argument('--parts')
    p.add_argument('--seed', type=int, default=11), p.add_argument('--temperature', type=float, default=.2)
    p.add_argument('--layers', default='32,34,35,36,37,38,39'), p.add_argument('--copies', type=int, default=5), p.add_argument('--per-source', type=int, default=4)
    p.add_argument('--lams', default='1,10,100'), p.add_argument('--ranks', default='8,16,32'), p.add_argument('--candidates', default='')
    p.add_argument('--memory', type=int, default=0), p.add_argument('--budget-s', type=float, default=0), p.add_argument('--only'), p.add_argument('--most', type=int, default=0)
    p.add_argument('--spec'), p.add_argument('--target'), p.add_argument('--wanted-weight', type=float, default=8.), p.add_argument('--ref')
    a = p.parse_args()
    if a.what == 'rows':
        Path(a.out).write_text(json.dumps(measure(a.model, a.data, a.copies, a.per_source, a.memory, ref=json.loads(Path(a.ref).read_text()) if a.ref else None)))
    elif a.what == 'candidate':
        print(candidate(a.parts, a.model, a.spec, a.target))
    elif a.what == 'parts':  # le parti di una spec in un file solo, per build.py
        zdthin.save_parts(a.target, spec_parts(a.parts, a.spec))
    else:
        dict(generate=generate, replay=replay, fit=fit_all, evaluate=evaluate)[a.what](a)
