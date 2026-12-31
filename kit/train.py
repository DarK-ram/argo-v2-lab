#!/usr/bin/env python3
"""Addestramento delle direzioni nuove di Argo v2 sul modello a 16 bit (GPU; sulla CPU solo per le prove con un modello finto).

Si muovono solo due prodotti a basso rango per strato, sulle due matrici dell'attenzione che un file sottile puo' correggere:
    matrice 3 (stato -> query, chiavi, valori, porte):   x A   diventa   x A + (x A3) B3
    matrice 4 (risultati delle teste -> stato):          o O   diventa   o O + (o A4) B4
Tutti gli altri pesi restano fermi. Il calcolo e' quello di riferimento di ZeroDRAM (large/qwen4.py), usato cosi' com'e': le
direzioni entrano dai punti in cui quel codice lascia guardare i valori intermedi (`seen`), senza cambiarne una riga.

La retropropagazione va uno strato alla volta, come fa large/qwen4.py::statistics: all'andata si tiene l'ingresso di ogni strato,
al ritorno ogni strato viene ricalcolato con il gradiente che arriva da sopra. Cosi' sulla scheda sta uno strato solo.

Per ogni posizione di una sequenza si puo' chiedere:
    ce   il token seguente deve essere quello della sequenza (tracce buone, chiusure dei pensieri dopo un giro);
    kl   la distribuzione deve restare quella del modello senza direzioni nuove (testo normale: e' l'ancora);
    un   un certo token deve diventare improbabile (il primo token di un giro che ricomincia).

    train.py run   --zerodram SORGENTI --model CARTELLA_16_BIT --data DATI.json --out CARTELLA [--rank 16] [--device cuda]
    train.py thin  --zerodram SORGENTI --npz CARTELLA/direzioni.npz --base qwen4-35b.zdram --swift swift-qwen4-35b.zdram --out FILE
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import teacher  # noqa: E402

P, B = teacher.P, teacher.B


def reference(zerodram, device):
    """Il codice di riferimento sul dispositivo scelto."""
    for p in (Path(zerodram) / 'large', Path(zerodram) / 'python'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import compress
    compress.dev = device  # prima degli altri due: lo leggono mentre vengono caricati
    import deepseek
    import qwen4
    deepseek.dev = qwen4.dev = compress.dev = device
    compress.log = qwen4.log = lambda *a: None
    torch.set_grad_enabled(True)  # compress.py lo spegne per tutti quando viene caricato
    return qwen4


class Model:
    """Il modello di riferimento con le direzioni nuove. keep: tenere gli strati sul dispositivo dopo il primo uso (se c'e' posto)."""

    def __init__(self, q, files, device, rank, keep=False, seed=0, layers=None):
        self.q, self.files, self.c, self.device, self.rank, self.keep = q, files, files.config, device, rank, keep
        self.count, self.D = self.c['num_hidden_layers'], self.c['hidden_size']
        self.trained = list(range(self.count)) if layers is None else list(layers)
        self.nets, self.cache, self.params, self.norms = {}, {}, {}, {}
        self.g = torch.Generator().manual_seed(seed)
        self.grams = q.Grams(files)
        self.table = files(P + 'embed_tokens.weight')
        self.end = q.Gate(files, P + 'hyper_connection_mixer.', False).cuda()
        self.head = files('lm_head.weight').to(device).float()
        pad = self.c['eos_token_id']
        self.pad = pad[0] if isinstance(pad, list) else pad

    def net(self, T):
        return self.nets.setdefault(T, self.q.Net(self.c, T))

    def layer(self, i):
        if i in self.cache:
            return self.cache[i]
        net = self.net(64)
        L = self.q.Layer(self.files, net, i).cuda(net)
        if i not in self.norms:
            self.norms[i] = (L.first.n.float().cpu().numpy(), L.norm.float().cpu().numpy() if L.linear else None)
        if i in self.trained and i not in self.params:  # A a caso e piccola, B a zero: all'inizio il modello e' quello di partenza
            new = lambda rows: (torch.randn(rows, self.rank, generator=self.g) / rows**.5).to(self.device).requires_grad_()
            zero = lambda cols: torch.zeros(self.rank, cols, device=self.device, requires_grad=True)
            self.params[i] = dict(A3=new(L.A.shape[0]), B3=zero(L.A.shape[1]), A4=new(L.O.shape[0]), B4=zero(L.O.shape[1]))
        if self.keep:
            self.cache[i] = L
        return L

    def seen(self, i, on=True):
        """Il punto d'ingresso delle direzioni nuove nello strato i: large/qwen4.py::Net.before passa di qui i valori intermedi."""
        p, got = self.params.get(i) if on else None, {}

        def seen(k, x):
            if p is None:
                return x
            if k in ('x1', 'x4'):
                got[k] = x
            elif k == 'ga':
                return x + (got['x1'] @ p['A3']) @ p['B3']
            elif k == 'gx':
                return x + (got['x4'] @ p['A4']) @ p['B4']
            return x
        return seen

    def embed(self, ids):
        """ids [S, T] -> stati iniziali [S T, B, D] a mezza precisione e righe della tabella degli n-grammi."""
        ids = np.asarray(ids, 'i8')
        with torch.no_grad():
            e = self.grams.fetch(self.grams.rows(ids)).flatten(2).flatten(0, 1).float().to(self.device)
            h = self.table[torch.from_numpy(ids).flatten()][:, None].repeat(1, B, 1).to(self.device, torch.bfloat16)
        return h, e

    def forward(self, i, L, h, e, T, on=True):
        net = self.net(T)
        h, z, w = net.before(L, h, e if L.K is not None else None, self.seen(i, on))
        return h + net.mixture(z, L, *net.route(z @ L.R))[:, None] * w[..., None]

    def states(self, ids, on=True):
        """Solo l'andata, senza gradiente: gli stati finali [S T, B, D]."""
        h, e = self.embed(ids)
        with torch.no_grad():
            for i in range(self.count):
                h = self.forward(i, self.layer(i), h.float(), e, ids.shape[1], on).to(torch.bfloat16)
        return h

    def log_probs(self, h):
        return (self.end(h.float())[0] @ self.head.T).log_softmax(-1)

    def step(self, ids, loss_of, chunk=256):
        """Un passo: andata tenendo l'ingresso di ogni strato, perdita sugli stati finali, ritorno strato per strato. loss_of(lp,
        righe) -> perdita (gia' pesata) per un pezzo di righe. Restituisce la perdita e lascia i gradienti nei .grad dei parametri."""
        T = ids.shape[1]
        h, e = self.embed(ids)
        before = []
        with torch.no_grad():
            for i in range(self.count):
                before.append(h)
                h = self.forward(i, self.layer(i), h.float(), e, T).to(torch.bfloat16)
        g, total = torch.zeros(h.shape, device=self.device), 0.
        for a in range(0, len(h), chunk):
            rows = torch.arange(a, min(a + chunk, len(h)), device=self.device)
            x = h[rows].float().requires_grad_()
            loss = loss_of(self.log_probs(x), rows)
            if loss is not None and loss.requires_grad:
                g[rows] = torch.autograd.grad(loss, x)[0]
                total += float(loss.detach())
        for i in reversed(range(self.count)):
            L, x = self.layer(i), before.pop().float().requires_grad_()
            p = list(self.params[i].values()) if i in self.params else []
            out = self.forward(i, L, x, e, T)
            got = torch.autograd.grad((out * g).sum(), [x] + p, allow_unused=True)
            g = got[0]
            for v, d in zip(p, got[1:]):
                if d is not None:
                    v.grad = d if v.grad is None else v.grad + d
            del L, out, x
        return total

    def save(self, path):
        """Le direzioni nel formato che large/thin.py chiama THIN.npz: unita' e ordine del modello pubblicato."""
        out, r = {}, self.rank
        for i, p in self.params.items():
            for name, key in (('da', 'A3'), ('ua', 'B3'), ('do', 'A4'), ('uo', 'B4')):
                out[f'{name}-{r}-{i}'] = p[key].detach().float().cpu().numpy()
        for i, (n, norm) in self.norms.items():
            out[f'n{i}'] = n
            if norm is not None:
                out[f'norm{i}'] = norm
        np.savez(path, **out)


def batches(seqs, pad, most_tokens, longest):
    """Sequenze di lunghezza simile insieme, allungate a un multiplo di 64 (lo chiede il calcolo della ricorrenza)."""
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k]['ids']))
    group, out = [], []
    for k in order:
        n = min(longest, len(seqs[k]['ids']))
        T = -(-n // 64) * 64
        if group and T * (len(group) + 1) > most_tokens:
            out.append(group)
            group = []
        group.append(k)
    if group:
        out.append(group)
    made = []
    for group in out:
        T = -(-min(longest, max(len(seqs[k]['ids']) for k in group)) // 64) * 64
        ids = np.full((len(group), T), pad, 'i8')
        for j, k in enumerate(group):
            s = np.asarray(seqs[k]['ids'][:T], 'i8')
            ids[j, :len(s)] = s
        made.append((group, ids))
    return made


class Targets:
    """Che cosa si chiede in ogni riga di un lotto (riga = sequenza * T + posizione)."""

    def __init__(self, seqs, group, T, device, weights, base=None, top=64):
        ce_row, ce_tok, ce_w, un_row, un_tok, kl_row = [], [], [], [], [], []
        for j, k in enumerate(group):
            s = seqs[k]
            n = min(T, len(s['ids']))
            for p, w in s.get('ce', []):
                if p + 1 < n:
                    ce_row.append(j * T + p), ce_tok.append(int(s['ids'][p + 1])), ce_w.append(float(w))
            for p, t in s.get('un', []):
                if p < n:
                    un_row.append(j * T + p), un_tok.append(int(t))
            if s.get('kl'):
                kl_row += [j * T + p for p in range(s.get('kl_from', 0), n - 1)]
        t = lambda v, kind=torch.long: torch.tensor(v, dtype=kind, device=device)
        self.ce = (t(ce_row), t(ce_tok), t(ce_w, torch.float))
        self.un = (t(un_row), t(un_tok))
        self.kl_rows, self.base, self.top, self.w = t(kl_row), base, top, weights
        self.n = dict(ce=max(1., float(sum(ce_w))), un=max(1, len(un_row)), kl=max(1, len(kl_row)))

    def anchor(self, model, h):
        """Le distribuzioni di partenza nelle righe dell'ancora: i primi `top` token e le loro log-probabilita'."""
        ids, lps = [], []
        with torch.no_grad():
            for a in range(0, len(self.kl_rows), 256):
                v, i = model.log_probs(h[self.kl_rows[a:a + 256]]).topk(self.top, -1)
                ids.append(i), lps.append(v)
        self.base = (torch.cat(ids), torch.cat(lps)) if ids else None

    def loss(self, lp, rows, parts=None):
        """La perdita delle righe `rows` (consecutive), divisa per i totali del lotto cosi' che i pezzi si sommino."""
        lo, hi, total = int(rows[0]), int(rows[-1]) + 1, None
        add = lambda x, key: (parts.__setitem__(key, parts.get(key, 0.) + float(x)) if parts is not None else None, x)[1]
        r, tok, w = self.ce
        m = (r >= lo) & (r < hi)
        if m.any():
            total = add(self.w['ce'] * -(lp[r[m] - lo, tok[m]] * w[m]).sum() / self.n['ce'], 'ce')
        r, tok = self.un
        m = (r >= lo) & (r < hi)
        if m.any():
            x = add(self.w['un'] * -torch.log1p(-lp[r[m] - lo, tok[m]].exp().clamp(max=1 - 1e-6)).sum() / self.n['un'], 'un')
            total = x if total is None else total + x
        if self.base is not None and len(self.kl_rows):
            m = (self.kl_rows >= lo) & (self.kl_rows < hi)
            if m.any():
                ids, p_lp = self.base[0][m], self.base[1][m]
                q_lp, p = lp[self.kl_rows[m] - lo].gather(1, ids), p_lp.exp()
                rest_p, rest_q = (1 - p.sum(1)).clamp(min=1e-8), (1 - q_lp.exp().sum(1)).clamp(min=1e-8)
                x = add(self.w['kl'] * ((p * (p_lp - q_lp)).sum(1) + rest_p * (rest_p.log() - rest_q.log())).sum() / self.n['kl'], 'kl')
                total = x if total is None else total + x
        return total


def run(a):
    q = reference(a.zerodram, a.device)
    files = teacher.Lazy(a.model)
    data = json.loads(Path(a.data).read_text())
    seqs, out = data['sequences'][:a.most or None], Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = Model(q, files, a.device, a.rank, keep=a.keep, seed=a.seed)
    weights, begun, log = dict(ce=a.ce, kl=a.kl, un=a.un), time.monotonic(), []
    made = batches(seqs, model.pad, a.tokens, a.longest)
    print(f'{len(seqs)} sequenze, {sum(i.size for _, i in made)} token in {len(made)} lotti; rango {a.rank}; dispositivo {a.device}', flush=True)
    # Prima di tutto le distribuzioni di partenza per l'ancora: le direzioni nuove sono ancora a zero.
    targets = []
    for group, ids in made:
        t = Targets(seqs, group, ids.shape[1], a.device, weights)
        if len(t.kl_rows):
            t.anchor(model, model.states(ids, on=False))
        targets.append(t)
    print(f'distribuzioni di partenza: {time.monotonic() - begun:.0f} s', flush=True)
    opt, rng, n = None, np.random.default_rng(a.seed), 0
    for epoch in range(a.epochs):
        for b in rng.permutation(len(made)):
            if a.budget_s and time.monotonic() - begun > a.budget_s:
                break
            (group, ids), t, parts, t0 = made[b], targets[b], {}, time.monotonic()
            loss = model.step(ids, lambda lp, rows: t.loss(lp, rows, parts))
            if opt is None:  # i parametri nascono al primo passaggio da ogni strato
                opt = torch.optim.Adam([v for p in model.params.values() for v in p.values()], lr=a.lr)
            opt.step()
            opt.zero_grad(set_to_none=True)
            n += 1
            log.append(dict(step=n, epoch=epoch, loss=loss, tokens=int(ids.size), seconds=round(time.monotonic() - t0, 2), **{k: round(v, 5) for k, v in parts.items()}))
            print(json.dumps(log[-1]), flush=True)
            if n % a.save_every == 0:
                model.save(out / 'direzioni.npz')
    model.save(out / 'direzioni.npz')
    (out / 'train.json').write_text(json.dumps(dict(steps=log, rank=a.rank, weights=weights, lr=a.lr, seconds=round(time.monotonic() - begun)), indent=1))
    print(f'fatto: {n} passi, {time.monotonic() - begun:.0f} s', flush=True)


def thin(a):
    """Dalle direzioni addestrate al file sottile: la conversione nelle unita' e nell'ordine del file e' quella di ZeroDRAM
    (large/thin.py::changes); le direzioni di Swift restano al loro posto e le nuove si aggiungono in coda."""
    for p in (Path(a.zerodram) / 'large', Path(a.zerodram) / 'python'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import thin as zthin
    import zdthin
    d = dict(np.load(a.npz))
    rank = min(int(k.split('-')[1]) for k in d if k.startswith('da-'))
    base = zthin.Base(a.base)
    for i in range(base.layers):  # gli strati non addestrati: direzioni nulle
        for name, shape in (('da', (base.dim, rank)), ('ua', (rank, 1)), ('do', (1, rank)), ('uo', (rank, base.dim))):
            if f'{name}-{rank}-{i}' not in d:
                raise SystemExit(f'mancano le direzioni dello strato {i}: addestrare tutti gli strati o scriverle a zero')
    more = {}
    for i, ((d3, u3, b3), (d4, u4, b4)) in enumerate(zthin.changes(base, d, rank)):
        if scale := a.scale:
            u3, u4 = u3 * scale, u4 * scale
        for j, (D, U, bias) in enumerate(((d3, u3, b3), (d4, u4, b4))):
            if np.abs(U).max() > 0 and np.abs(D).max() > 0:
                more[i, j] = zdthin.Part.make(D, U, bias)
    out = zdthin.merge(zdthin.read(a.swift), more)
    print(out.write(a.out, overwrite=True), {k: p.rank for k, p in list(more.items())[:4]}, f'{len(more)} matrici')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('run', 'thin'))
    p.add_argument('--zerodram', required=True), p.add_argument('--model'), p.add_argument('--data'), p.add_argument('--out'), p.add_argument('--device', default='cuda')
    p.add_argument('--rank', type=int, default=16), p.add_argument('--epochs', type=int, default=2), p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--tokens', type=int, default=16384), p.add_argument('--longest', type=int, default=4096), p.add_argument('--ce', type=float, default=1.)
    p.add_argument('--kl', type=float, default=1.), p.add_argument('--un', type=float, default=.3), p.add_argument('--seed', type=int, default=0)
    p.add_argument('--keep', action='store_true'), p.add_argument('--most', type=int, default=0), p.add_argument('--budget-s', type=float, default=0)
    p.add_argument('--save-every', type=int, default=10), p.add_argument('--npz'), p.add_argument('--base'), p.add_argument('--swift'), p.add_argument('--scale', type=float, default=0)
    a = p.parse_args()
    dict(run=run, thin=thin)[a.what](a)
