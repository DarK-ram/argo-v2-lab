"""L'insegnante: il modello a piena precisione (16 bit) calcolato sulla CPU, uno strato alla volta.

Il calcolo e' quello di riferimento di ZeroDRAM, large/qwen4.py, usato cosi' com'e' (Net, Layer, Gate, Grams): qui c'e' solo cio'
che serve a farlo girare senza GPU e senza 114 GB di disco: i pesi si leggono dal disco dove servono, i file si scaricano da
Hugging Face man mano e si tolgono appena non servono piu', e tutte le sequenze attraversano uno strato prima di passare al
successivo.

Per ogni sequenza di token e ogni strato scrive il contributo dell'attenzione allo stato (cio' che nel file compresso e' il
risultato della matrice 4), e alla fine i 64 token piu' probabili in ogni posizione con le loro probabilita'.

    teacher.py run --zerodram SORGENTI --repo ukisai/Swift-Qwen4-35B-A3B --work CARTELLA --seqs FILE.npz --out CARTELLA
    teacher.py run --zerodram SORGENTI --local CARTELLA_DEL_MODELLO --seqs FILE.npz --out CARTELLA        (pesi gia' sul disco)
"""
import argparse
import concurrent.futures
import json
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

P, B = 'model.language_model.', 4
KINDS = dict(BF16=('<i2', torch.bfloat16), F16=('<f2', None), F32=('<f4', None), F64=('<f8', None), I64=('<i8', None), I32=('<i4', None))


class Lazy:
    """I pesi come li chiede large/qwen4.py, files(nome, dove): tensori appoggiati al file, letti solo dove servono."""

    def __init__(self, folder, wait=None):
        self.path, self.wait, self.heads = str(folder), wait, {}
        c = json.load(open(Path(folder) / 'config.json'))
        self.config = c.get('text_config', c)
        self.where = json.load(open(Path(folder) / 'model.safetensors.index.json'))['weight_map']

    def __contains__(self, name):
        return name in self.where

    def head(self, f):
        if f not in self.heads:
            if self.wait:
                self.wait(f)
            with open(Path(self.path) / f, 'rb') as h:
                n = struct.unpack('<Q', h.read(8))[0]
                self.heads[f] = (json.loads(h.read(n)), 8 + n)
        return self.heads[f]

    def __call__(self, name, where='cpu'):
        f = self.where[name]
        head, base = self.head(f)
        v = head[name]
        kind, view = KINDS[v['dtype']]
        x = np.memmap(Path(self.path) / f, kind, 'c', base + v['data_offsets'][0], tuple(v['shape'])) if v['shape'] else \
            np.fromfile(Path(self.path) / f, kind, 1, offset=base + v['data_offsets'][0]).reshape(())
        x = torch.from_numpy(x)
        x = x.view(view) if view else x
        return where.copy_(x) if torch.is_tensor(where) else x.to(where)

    def forget(self, f):
        self.heads.pop(f, None)


class Store:
    """Scarica i file del modello quando servono e li toglie quando non servono piu'."""

    def __init__(self, repo, folder, revision='main', parallel=3, log=print):
        self.url, self.folder, self.log = f'https://huggingface.co/{repo}/resolve/{revision}/', Path(folder), log
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pool, self.jobs, self.lock, self.bytes = concurrent.futures.ThreadPoolExecutor(parallel), {}, threading.Lock(), 0

    def get(self, name):
        target, t0 = self.folder / name, time.monotonic()
        if not target.exists():
            r = subprocess.run(['curl', '-sSfL', '--retry', '8', '--retry-delay', '5', '--retry-all-errors', '-C', '-', '-o', str(target) + '.part', self.url + name], capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f'non ho scaricato {name}: {r.stderr[-300:]}')
            Path(str(target) + '.part').rename(target)
            size = target.stat().st_size
            self.bytes += size
            if size > 1 << 20:
                self.log(f'scaricato {name}: {size / 1e9:.2f} GB in {time.monotonic() - t0:.0f} s')
        return target

    def ask(self, names):
        with self.lock:
            for n in names:
                if n not in self.jobs:
                    self.jobs[n] = self.pool.submit(self.get, n)

    def need(self, name):
        self.ask([name])
        return self.jobs[name].result()

    def drop(self, name):
        with self.lock:
            job = self.jobs.pop(name, None)
        if job:
            job.result()
        (self.folder / name).unlink(missing_ok=True)


def reference(zerodram):
    """Il codice di riferimento, sulla CPU."""
    for p in (Path(zerodram) / 'large', Path(zerodram) / 'python'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import compress
    compress.dev = 'cpu'  # prima degli altri due: lo leggono mentre vengono caricati
    import deepseek
    import qwen4
    deepseek.dev = qwen4.dev = 'cpu'
    compress.log = qwen4.log = lambda *a: None
    return qwen4


def plan(where, layers):
    """Per ogni file: il primo e l'ultimo strato che ne ha bisogno (-1: la tabella degli n-grammi, `layers`: la fine)."""
    use = {}
    for name, f in where.items():
        if not name.startswith(P) and name != 'lm_head.weight':
            continue  # la parte che vede e quella che indovina piu' token non servono
        rest = name[len(P):]
        if 'ngram_embedding' in rest:
            at = [-1]
        elif rest.startswith('layers.'):
            at = [int(rest.split('.')[1])]
        elif rest.startswith('embed_tokens'):
            at = [0]
        else:
            at = [layers]
        a, b = use.get(f, (10**9, -10**9))
        use[f] = (min(a, *at), max(b, *at))
    return use


def groups(ids, at_most):
    """Le sequenze a gruppi di al massimo tanti token, nell'ordine dato."""
    out, n = [[]], 0
    for k, s in enumerate(ids):
        if out[-1] and n + len(s) > at_most:
            out.append([])
            n = 0
        out[-1].append(k)
        n += len(s)
    return out


def run(q, files, seqs, out, keep=None, store=None, log=print, budget_s=0, top=64, threads=0, at_most=24000):
    """seqs: lista di (nome, token). keep(nome): per quali sequenze scrivere i contributi dell'attenzione. Le sequenze sono in ordine
    di importanza: se il tempo non basta, dopo il primo strato le ultime vengono lasciate."""
    if threads:
        torch.set_num_threads(threads)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c, begun, half = files.config, time.monotonic(), torch.bfloat16
    count, D = c['num_hidden_layers'], c['hidden_size']
    use = plan(files.where, count)
    after = lambda i: sorted(f for f, (a, b) in use.items() if a <= i <= b)
    if store:  # la tabella e i file che servono a tutti gli strati
        store.ask([f for f, (a, b) in use.items() if a <= 0 or b - a > 8])
    # Il calcolo di riferimento della ricorrenza procede a blocchi di 64 token: ogni sequenza viene allungata fino a un multiplo
    # di 64. I token aggiunti stanno in fondo e il modello guarda solo all'indietro, quindi non cambiano nulla di cio' che conta.
    pad = c['eos_token_id'][0] if isinstance(c['eos_token_id'], list) else c['eos_token_id']
    names, true = [n for n, _ in seqs], [len(s) for _, s in seqs]
    ids = [np.concatenate([np.asarray(s, 'i8'), np.full(-len(s) % 64, pad, 'i8')]) for _, s in seqs]
    nets = {}
    net_of = lambda T: nets.setdefault(T, q.Net(c, T))
    with torch.no_grad():
        grams = q.Grams(files)
        E = [grams.fetch(grams.rows(s[None])).flatten(2)[0] for s in ids]
        del grams
        if store:
            for f, (a, b) in use.items():
                if b < 0:
                    files.forget(f), store.drop(f)
        log(f'n-grammi letti per {sum(map(len, ids))} token, {time.monotonic() - begun:.0f} s')
        table = files(P + 'embed_tokens.weight')
        H = [table[torch.from_numpy(s)][:, None].repeat(1, B, 1).to(half) for s in ids]
        del table
        norms = {}
        for i in range(count):
            t0 = time.monotonic()
            if store:
                store.ask([f for f, (a, b) in use.items() if 0 <= a <= i + 3 and b >= i])
            L = q.Layer(files, net_of(len(ids[0])), i).cuda(net_of(len(ids[0])))
            norms[f'n{i}'] = L.first.n.numpy().astype('f4')
            if L.linear:
                norms[f'norm{i}'] = L.norm.numpy().astype('f4')
            starts = np.cumsum([0] + [len(s) for s in ids])
            kept = [k for k, n in enumerate(names) if keep is None or keep(n)]
            rows = np.cumsum([0] + [true[k] for k in kept])
            gx = np.lib.format.open_memmap(out / f'gx-{i:02d}.npy', 'w+', '<f2', (int(rows[-1]), D)) if kept else None
            net, place = net_of(len(ids[0])), {k: j for j, k in enumerate(kept)}
            for group in groups(ids, at_most):  # gli esperti lavorano su piu' sequenze insieme, ma non su tutte: la memoria e' poca
                hs, Z, W = [], [], []
                for k in group:
                    got = {}

                    def seen(key, x, got=got):
                        if key == 'gx':
                            got[key] = x
                        return x
                    h, z, w = net_of(len(ids[k])).before(L, H[k].float(), E[k].float() if L.K is not None else None, seen)
                    if k in place:
                        gx[rows[place[k]]:rows[place[k] + 1]] = got['gx'][:true[k]].numpy().astype('f2')
                    hs.append(h), Z.append(z), W.append(w)
                Z = torch.cat(Z)
                mix, a = net.mixture(Z, L, *net.route(Z @ L.R)), 0
                for k, h, w in zip(group, hs, W):
                    H[k] = (h + mix[a:a + len(h)][:, None] * w[..., None]).to(half)
                    a += len(h)
                del hs, Z, W, mix
            del L, gx
            took = time.monotonic() - t0
            log(f'strato {i:2d}: {took:5.0f} s, {starts[-1] / took:6.1f} token/s, in tutto {time.monotonic() - begun:5.0f} s, stato {float(torch.cat([h.float().square().mean()[None] for h in H[:8]]).mean().sqrt()):.3f}')
            if i == 0 and budget_s and took * count > budget_s - (time.monotonic() - begun):  # il tempo non basta per tutte
                n = len(ids)
                while n > 1 and took * count * starts[n] / starts[-1] > budget_s - (time.monotonic() - begun):
                    n -= 1
                gone = [k for k in kept if k >= n]
                assert not gone, 'il tempo non basta nemmeno per le sequenze di cui si scrivono i contributi'
                log(f'il tempo non basta: restano {n} sequenze su {len(ids)} ({starts[n]} token su {starts[-1]})')
                names, ids, true, H, E = names[:n], ids[:n], true[:n], H[:n], E[:n]
            if store:
                for f, (a, b) in use.items():
                    if 0 <= b <= i:
                        files.forget(f), store.drop(f)
        end, head = q.Gate(files, P + 'hyper_connection_mixer.', False).cuda(), files('lm_head.weight').float()
        H, ids = torch.cat([h[:n] for h, n in zip(H, true)]), [s[:n] for s, n in zip(ids, true)]  # senza i token aggiunti
        starts = np.cumsum([0] + true)
        flat = torch.from_numpy(np.concatenate(ids))
        best, lps, nxt = np.empty((len(H), top), 'i4'), np.empty((len(H), top), 'f4'), np.full(len(H), np.nan, 'f4')
        for a in range(0, len(H), 256):
            lp = (end(H[a:a + 256].float())[0] @ head.T).log_softmax(-1)
            v, t = lp.topk(top, -1)
            best[a:a + 256], lps[a:a + 256] = t.numpy(), v.numpy()
            want = flat[a + 1:a + 257]
            nxt[a:a + len(want)] = lp[torch.arange(len(want)), want].numpy()
        nxt[starts[1:] - 1] = np.nan  # l'ultimo token di una sequenza non ha un seguito
    np.savez_compressed(out / 'top.npz', ids=best, lp=lps, next=nxt)
    np.savez(out / 'norms.npz', **norms)
    index = [dict(id=n, start=int(a), length=len(s)) for n, s, a in zip(names, ids, starts)]
    kept = [n for n in names if keep is None or keep(n)]
    (out / 'index.json').write_text(json.dumps(dict(sequences=index, kept=kept, tokens=int(starts[-1]), seconds=round(time.monotonic() - begun), loss=float(np.nanmean(-nxt)),
                                                    downloaded_gb=round(store.bytes / 1e9, 1) if store else 0), indent=1))
    log(f'fatto: {starts[-1]} token, perdita media {np.nanmean(-nxt):.4f}, {time.monotonic() - begun:.0f} s')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('run',))
    p.add_argument('--zerodram', required=True), p.add_argument('--repo'), p.add_argument('--revision', default='main'), p.add_argument('--local'), p.add_argument('--work')
    p.add_argument('--seqs', required=True), p.add_argument('--order'), p.add_argument('--out', required=True), p.add_argument('--keep', default='', help='prefisso dei nomi di cui scrivere i contributi')
    p.add_argument('--budget-s', type=float, default=0), p.add_argument('--parallel', type=int, default=3), p.add_argument('--threads', type=int, default=0)
    a = p.parse_args()
    log = lambda *x: print(*x, flush=True)
    q = reference(a.zerodram)
    data = np.load(a.seqs)
    order = json.loads(Path(a.order).read_text()) if a.order else sorted(data.files)
    seqs = [(n, data[n]) for n in order]
    if a.local:
        files, store = Lazy(a.local), None
    else:
        store = Store(a.repo, a.work, a.revision, a.parallel, log)
        store.get('config.json'), store.get('model.safetensors.index.json')
        files = Lazy(a.work, store.need)
    run(q, files, seqs, a.out, (lambda n: n.startswith(a.keep)) if a.keep else None, store, log, a.budget_s)


if __name__ == '__main__':
    main()
