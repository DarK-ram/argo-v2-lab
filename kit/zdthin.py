"""ZDTHIN01: lettura, scrittura e unione dei file "sottili" di ZeroDRAM (src/thin.hpp). Serve solo numpy.

Un file sottile contiene, per ogni strato, le modifiche di due matrici: la n. 3 (stato -> ingressi di ricorrenza/attenzione) e la n. 4
(risultati delle teste -> stato). Dove il modello base calcola x M, quello modificato calcola

    x M + ((x D) * unit + base) U

con D [ingressi, rango], U [rango, uscite], rango multiplo di 32 e al massimo 128. D e U sono in mezza precisione; unit e base in
singola. Qui ogni direzione resta nelle unita' del file, cosi' le direzioni di un altro file (Swift) si copiano bit per bit.

    python3 zdthin.py info FILE.zdram
    python3 zdthin.py merge BASE_THIN.zdram NUOVE.npz USCITA.zdram     # NUOVE.npz: vedi `save_parts`
"""
import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC, HEAD, PART, MOST, R = b'ZDTHIN01', 256, '<4i3q', 128, 32
PART_BYTES = struct.calcsize(PART)  # 40


class Part:
    """Le direzioni aggiunte a una matrice: D16 [k, r] e U16 [r, n] come nel file (float16), unit e base [r] (float32)."""

    def __init__(self, D16, U16, unit, base):
        self.D16, self.U16 = np.ascontiguousarray(D16, '<f2'), np.ascontiguousarray(U16, '<f2')
        self.unit, self.base = np.ascontiguousarray(unit, '<f4'), np.ascontiguousarray(base, '<f4')
        k, r = self.D16.shape
        assert self.U16.shape[0] == r == len(self.unit) == len(self.base), 'forme incoerenti'
        assert k % 4 == 0 and self.U16.shape[1] % R == 0, 'ingressi multipli di 4 e uscite multiple di 32'

    inputs = property(lambda s: s.D16.shape[0])
    rank = property(lambda s: s.D16.shape[1])
    outputs = property(lambda s: s.U16.shape[1])

    def active(self):
        """Quali direzioni fanno qualcosa."""
        return (np.abs(self.D16).max(0) > 0) | (self.base != 0) if self.rank else np.zeros(0, bool)

    def apply(self, x):
        """Cio' che il motore aggiunge alle uscite per gli ingressi x [righe, k], in doppia precisione."""
        inner = np.clip(x.astype('d') @ self.D16.astype('d') * self.unit.astype('d') + self.base.astype('d'), -1e6, 1e6)
        return inner @ self.U16.astype('d')

    def dense(self):
        """La matrice equivalente [k, n] e lo spostamento costante delle uscite [n]."""
        U = self.U16.astype('d')
        return (self.D16.astype('d') * self.unit.astype('d')) @ U, self.base.astype('d') @ U

    @staticmethod
    def make(D, U, base=None):
        """Da matrici in doppia precisione nelle unita' del file: ogni direzione viene portata vicino al massimo della mezza
        precisione, come fa write_thin di ZeroDRAM, e il fattore finisce in unit."""
        D, U = np.asarray(D, 'd'), np.asarray(U, 'd')
        r = D.shape[1]
        base = np.zeros(r) if base is None else np.asarray(base, 'd')
        d, u = np.array([lift(D[:, j]) for j in range(r)]), np.array([lift(U[j]) for j in range(r)])
        return Part(D * d, U * u[:, None], 1 / (d * u), base / u)

    def join(self, other):
        """Queste direzioni, poi quelle dell'altra parte."""
        assert (self.inputs, self.outputs) == (other.inputs, other.outputs), 'matrici diverse'
        return Part(np.c_[self.D16, other.D16], np.r_[self.U16, other.U16], np.r_[self.unit, other.unit], np.r_[self.base, other.base])

    def padded(self):
        """Con direzioni nulle fino a un multiplo di 32."""
        more = -self.rank % R
        if not more:
            return self
        zero = Part(np.zeros((self.inputs, more)), np.zeros((more, self.outputs)), np.ones(more), np.zeros(more))
        return self.join(zero)

    def trimmed(self):
        """Senza le direzioni nulle."""
        a = self.active() & (np.abs(self.U16).max(1) > 0)
        return Part(self.D16[:, a], self.U16[a], self.unit[a], self.base[a])


def lift(x):
    """La potenza di due che porta il numero piu' grande vicino alla fine della mezza precisione (zerodram.convert.lift)."""
    most = float(np.abs(x).max()) if np.size(x) else 0.
    return 2.**(14 - np.floor(np.log2(most))) if most else 1.


class Thin:
    """Un file ZDTHIN01 in memoria. parts[strato][0 o 1]: la Part della matrice 3 o 4, oppure None."""

    def __init__(self, layers, model, base, parts=None, tail=b''):
        self.layers, self.model, self.base, self.tail = layers, bytes(model), base, tail
        self.parts = parts if parts is not None else [[None, None] for _ in range(layers)]
        assert len(self.model) == 32 and len(self.parts) == layers

    def rank(self, layer, j):
        p = self.parts[layer][j]
        return p.rank if p is not None else 0

    def to_bytes(self):
        """Il file. L'ordine e' quello di write_thin: per ogni parte unit, D, U, ognuno a un multiplo di 64 byte."""
        name = self.base.encode()
        assert 0 < len(name) < 64 and not self.base.startswith('.') and '/' not in self.base and '\\' not in self.base
        at = start = -(-(HEAD + 2 * self.layers * PART_BYTES) // 64) * 64
        entry, data = [], []

        def put(x, kind):
            nonlocal at
            b, here = np.ascontiguousarray(x).astype(kind).tobytes(), at
            data.append(b.ljust(-(-len(b) // 64) * 64, b'\0'))
            at += len(data[-1])
            return here

        for layer in self.parts:
            for p in layer:
                if p is None or p.rank == 0:
                    entry.append(struct.pack(PART, *[0] * 7))
                    continue
                p = p.padded()
                k, r, n = p.inputs, p.rank, p.outputs
                assert r <= MOST, f'al massimo {MOST} direzioni, qui {r}'
                for v in (p.D16, p.U16, p.unit, p.base):
                    assert np.isfinite(v.astype('d')).all(), 'numeri non finiti'
                entry.append(struct.pack(PART, k, r, n, 0, put(np.array([p.unit, p.base]), '<f4'),
                                         put(p.D16.T.reshape(-1, R, k).swapaxes(1, 2), '<f2'), put(p.U16.reshape(r, -1, R).swapaxes(0, 1), '<f2')))
        tail = self.tail and self.tail.ljust(-(-len(self.tail) // 64) * 64, b'\0')
        rest = (name.ljust(64, b'\0').ljust(HEAD - 88, b'\0') + b''.join(entry)).ljust(start - 88, b'\0') + b''.join(data) + tail
        front = struct.pack('<8s2q32s', MAGIC, 88 + len(rest), self.layers, self.model)
        assert 88 + len(rest) < 1 << 32, 'il motore accetta file sottili sotto i 4 GB'
        return front + hashlib.sha256(front + bytes(32) + rest).digest() + rest

    def write(self, path, overwrite=False):
        raw = self.to_bytes()
        with open(path, 'wb' if overwrite else 'xb') as f:
            f.write(raw)
        return hashlib.sha256(raw).hexdigest()

    def total_rank(self):
        return sum(p.rank for l in self.parts for p in l if p is not None)


def parse(raw):
    """Un file ZDTHIN01 dai suoi byte, con gli stessi controlli del motore (src/thin.cpp)."""
    need = lambda ok, why: (_ for _ in ()).throw(ValueError(why)) if not ok else None
    need(len(raw) >= HEAD and raw[:8] == MAGIC, 'non e\' un file ZDTHIN01')
    size, layers = struct.unpack_from('<2q', raw, 8)
    front = HEAD + layers * 2 * PART_BYTES
    need(size == len(raw) and 0 < layers < 4096 and size >= front, 'dimensioni errate')
    need(raw[56:88] == hashlib.sha256(raw[:56] + bytes(32) + raw[88:]).digest(), 'il digest non corrisponde: file danneggiato')
    base = raw[88:152].rstrip(b'\0').decode()
    parts, end = [], front
    inside = lambda at, n: at >= front and at % 64 == 0 and at + n <= size
    for i in range(layers * 2):
        k, r, n, _, unit, down, up = struct.unpack_from(PART, raw, HEAD + PART_BYTES * i)
        if i % 2 == 0:
            parts.append([None, None])
        if not r:
            continue
        need(r > 0 and r % R == 0 and r <= MOST and n % R == 0 and k > 0, f'parte {i}: rango o forma non validi')
        need(inside(unit, 8 * r) and inside(down, 2 * k * r) and inside(up, 2 * n * r), f'parte {i}: fuori dal file')
        u = np.frombuffer(raw, '<f4', 2 * r, unit).reshape(2, r)
        D = np.frombuffer(raw, '<f2', k * r, down).reshape(r // R, k, R).swapaxes(1, 2).reshape(r, k).T
        U = np.frombuffer(raw, '<f2', n * r, up).reshape(n // R, r, R).swapaxes(0, 1).reshape(r, n)
        need(all(np.isfinite(v.astype('d')).all() for v in (u, D, U)), f'parte {i}: numeri non finiti')
        parts[-1][i % 2] = Part(D.copy(), U.copy(), u[0].copy(), u[1].copy())
        end = max(end, unit + 8 * r, down + 2 * k * r, up + 2 * n * r)
    end = -(-end // 64) * 64
    return Thin(layers, raw[24:56], base, parts, tail=bytes(raw[end:]).rstrip(b'\0') if end < size else b'')


def read(path):
    return parse(Path(path).read_bytes())


def merge(thin, more, tail=None, compact=False):
    """Un nuovo file con le direzioni di `thin` seguite da quelle di `more`: {(strato, 0 o 1): Part}. Le direzioni di `thin`
    restano bit per bit al loro posto; con compact le sue direzioni nulle vengono tolte prima, per lasciare spazio."""
    out = Thin(thin.layers, thin.model, thin.base, [list(l) for l in thin.parts], thin.tail if tail is None else tail)
    for (layer, j), p in more.items():
        old = out.parts[layer][j]
        if old is not None and compact:
            old = old.trimmed()
        new = p.trimmed()
        if new.rank == 0:
            continue
        both = (new if old is None or old.rank == 0 else old.join(new)).padded()
        assert both.rank <= MOST, f'strato {layer}, matrice {3 + j}: {both.rank} direzioni, il formato ne ammette {MOST}'
        out.parts[layer][j] = both
    return out


def save_parts(path, parts):
    """{(strato, j): Part} in un file npz: chiavi D-l-j, U-l-j, unit-l-j, base-l-j, nelle unita' del file."""
    arrays = {}
    for (l, j), p in parts.items():
        arrays[f'D-{l}-{j}'], arrays[f'U-{l}-{j}'], arrays[f'unit-{l}-{j}'], arrays[f'base-{l}-{j}'] = p.D16, p.U16, p.unit, p.base
    np.savez_compressed(path, **arrays)


def load_parts(path):
    d = np.load(path)
    keys = sorted({tuple(int(v) for v in k.split('-')[1:]) for k in d.files if k.startswith('D-')})
    return {(l, j): Part(d[f'D-{l}-{j}'], d[f'U-{l}-{j}'], d[f'unit-{l}-{j}'], d[f'base-{l}-{j}']) for l, j in keys}


def info(path):
    raw = Path(path).read_bytes()
    t = parse(raw)
    print(f'{path}: {len(raw)} byte, {t.layers} strati, base "{t.base}", digest del modello base {t.model.hex()}')
    print(f'SHA-256 del file {hashlib.sha256(raw).hexdigest()}; in coda {len(t.tail)} byte di testo')
    for l, both in enumerate(t.parts):
        for j, p in enumerate(both):
            if p is None:
                continue
            w, c = p.dense()
            print(f'  strato {l:2d} matrice {3 + j}: {p.inputs:5d} -> {p.outputs:5d}, rango {p.rank:3d} ({int(p.active().sum())} attive), '
                  f'|DU| = {np.linalg.norm(w):.4g}, |base U| = {np.linalg.norm(c):.4g}')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'info':
        info(sys.argv[2])
    elif len(sys.argv) == 5 and sys.argv[1] == 'merge':
        out = merge(read(sys.argv[2]), load_parts(sys.argv[3]))
        print(sys.argv[4], out.write(sys.argv[4]))
    else:
        sys.exit(__doc__)
