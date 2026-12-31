"""Prove di zdthin.py: file reale di Argo v1 riletto e riscritto bit per bit, e file uniti aperti dal motore standard di ZeroDRAM
su modelli ibridi sintetici, confrontati con il calcolo indipendente in NumPy dei test di ZeroDRAM (tests/hybrids.py).

    PYTHONPATH=REPO/python:REPO/tests:KIT python3 -m unittest tests/test_zdthin.py     # ARGO_V1=.../correzione.bin facoltativo
"""
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import zdthin

try:
    import hybrids
    import zerodram as zd
    from test_engine import largest_error, tokens
    from test_thin import ThinReference
    from zerodram.convert import lift
    from zerodram.large import write_thin
    ENGINE = True
except Exception as e:  # senza il repository restano le prove sul formato
    ENGINE, WHY = False, str(e)

V1 = os.environ.get('ARGO_V1')


class Format(unittest.TestCase):
    def test_round_trip(self):
        rng = np.random.default_rng(0)
        t = zdthin.Thin(3, bytes(range(32)), 'base.zdram')
        t.parts[1][1] = zdthin.Part.make(rng.normal(size=(64, 16)), rng.normal(size=(16, 96)), rng.normal(size=16))
        t.parts[2][0] = zdthin.Part.make(rng.normal(size=(32, 32)) * 1e-3, rng.normal(size=(32, 64)) * 50)
        raw = t.to_bytes()
        u = zdthin.parse(raw)
        self.assertEqual(u.to_bytes(), raw)
        self.assertEqual(u.rank(1, 1), 32)  # 16 direzioni piu' 16 nulle
        self.assertEqual(int(u.parts[1][1].active().sum()), 16)
        x = rng.normal(size=(5, 64))
        np.testing.assert_allclose(u.parts[1][1].apply(x), t.parts[1][1].apply(x), rtol=0, atol=0)

    def test_half_precision_keeps_the_product(self):
        """Ogni direzione ha unita' proprie: numeri piccoli accanto a grandi non perdono cifre."""
        rng = np.random.default_rng(1)
        D, U, b = rng.normal(size=(128, 32)) * 10.**rng.integers(-9, 3, 32), rng.normal(size=(32, 64)) * 10.**rng.integers(-3, 9, 32)[:, None], rng.normal(size=32)
        p, x = zdthin.Part.make(D, U, b), rng.normal(size=(7, 128))
        want = (x @ D + b) @ U
        self.assertLess(np.abs(p.apply(x) - want).max() / np.abs(want).max(), 2e-3)

    def test_damage_is_seen(self):
        t = zdthin.Thin(2, bytes(32), 'b.zdram')
        t.parts[0][0] = zdthin.Part.make(np.ones((8, 32)), np.ones((32, 32)))
        raw = bytearray(t.to_bytes())
        raw[-5] ^= 1
        with self.assertRaises(ValueError):
            zdthin.parse(bytes(raw))

    def test_merge_keeps_old_bits(self):
        rng = np.random.default_rng(2)
        a = zdthin.Thin(2, bytes(32), 'b.zdram')
        a.parts[1][1] = zdthin.Part.make(rng.normal(size=(64, 32)), rng.normal(size=(32, 96)), rng.normal(size=32))
        new = zdthin.Part.make(rng.normal(size=(64, 5)), rng.normal(size=(5, 96)))
        b = zdthin.merge(a, {(1, 1): new, (0, 0): zdthin.Part.make(rng.normal(size=(16, 3)), rng.normal(size=(3, 32)))})
        p = b.parts[1][1]
        self.assertEqual(p.rank, 64)
        self.assertEqual(p.D16[:, :32].tobytes(), a.parts[1][1].D16.tobytes())
        self.assertEqual(p.U16[:32].tobytes(), a.parts[1][1].U16.tobytes())
        self.assertEqual(int(p.active().sum()), 37)
        self.assertEqual(b.parts[0][0].rank, 32)
        x = rng.normal(size=(4, 64))
        np.testing.assert_allclose(p.apply(x), a.parts[1][1].apply(x) + new.apply(x), rtol=1e-12)
        with self.assertRaises(AssertionError):  # oltre 128 direzioni
            zdthin.merge(b, {(1, 1): zdthin.Part.make(rng.normal(size=(64, 70)), rng.normal(size=(70, 96)))})

    @unittest.skipUnless(V1, 'ARGO_V1 non indicato')
    def test_argo_v1_bit_for_bit(self):
        raw = Path(V1).read_bytes()
        t = zdthin.parse(raw)
        self.assertEqual(t.to_bytes(), raw)
        p = t.parts[39][1]
        self.assertEqual((t.layers, t.base, p.inputs, p.rank, p.outputs, int(p.active().sum())), (40, 'qwen4-35b.zdram', 4096, 32, 2048, 16))


@unittest.skipUnless(ENGINE, 'manca il repository di ZeroDRAM compilato')
class Engine(unittest.TestCase):
    """Il motore standard apre i file scritti qui e calcola cio' che dice la formula."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def merged(self, name, seed, **shape):
        """Un modello, un file come quello di Swift (32 direzioni per matrice) e lo stesso con direzioni nuove in alcune matrici.
        Restituisce anche le parti nelle unita' del riferimento NumPy, e quelle nelle unita' del file per write_thin."""
        base = self.path / f'{name}.zdram'
        m = hybrids.hybrid(base, seed=seed, **shape)
        first = self.path / f'{name}-first.zdram'
        old = hybrids.changes(first, base, m, .3, 32)
        rng, more, both, file = np.random.default_rng(seed + 10), {}, [], []
        for l, y in enumerate(m['layers']):
            both.append([])
            file.append([])
            for j in range(2):
                w, _, scale, _ = y['m'][3 + j]
                (k, n), unit = w.shape, lift(*y['half'][(2, 8)[j]:][:2])
                D, U, b = old[l][j]
                Df, Uf, bf = D / unit, U, b
                if (l + j) % 2 == 0:  # nuove direzioni solo in alcune matrici
                    r = 7 + 5 * l
                    Dn, Un, bn = rng.normal(size=(k, r)) / k**.5, rng.normal(size=(r, n)) * .3 / r**.5, (rng.normal(size=r) * .125).astype('f').astype('d')
                    Un[:, scale == 0] = 0
                    more[l, j] = p = zdthin.Part.make(Dn / unit, Un, bn)
                    zero = -r % 32
                    Df, Uf, bf = np.c_[Df, Dn / unit, np.zeros((k, zero))], np.r_[Uf, Un, np.zeros((zero, n))], np.r_[bf, bn, np.zeros(zero)]
                    # il riferimento vede cio' che il file contiene: mezza precisione
                    D, U, b = np.c_[D, p.D16.astype('d') * p.unit.astype('d') * unit], np.r_[U, p.U16.astype('d')], np.r_[b, p.base.astype('d')]
                both[-1].append((D, U, b))
                file[-1].append((Df, Uf, bf))
        merged = self.path / f'{name}-merged.zdram'
        zdthin.merge(zdthin.read(first), more).write(merged)
        return base, first, merged, m, old, both, file

    def test_merged_file_against_numpy(self):
        """Uno strato solo, come nei test di ZeroDRAM: li' il calcolo in NumPy segue il motore fino a 1e-5."""
        for seed, shape in enumerate((dict(looks=(0,), grams=0, twins=3), dict(looks=(1,), grams=0, heads=4, kv=2, head=64), dict(looks=(0,), place=0, dim=160))):
            base, first, merged, m, old, both, _ = self.merged(f'one{seed}', seed, share=.2, calm=True, **shape)
            ids = tokens(seed, 200)
            want, before = ThinReference(m, both).run(ids), ThinReference(m, old).run(ids)
            with self.subTest(shape=shape), zd.Model(merged, 2) as t, t.session(300) as s:
                h = np.concatenate([zd.run([(s, x)])[0] for x in (ids[:110], ids[110:])])
                error = largest_error(h, want)
                self.assertLess(np.median(error), 2e-5)
                self.assertGreater(np.mean(error < 1e-4), .5)
                self.assertGreater(np.median(largest_error(h, before)), .01)  # le nuove direzioni contano

    def test_merged_file_is_what_zerodram_writes(self):
        """Piu' strati: il file unito e' identico, byte per byte, a quello che write_thin di ZeroDRAM scrive dalle matrici
        complete, e il motore lo apre e da' altri risultati rispetto al file di partenza."""
        base, first, merged, m, old, both, file = self.merged('many', 3, looks=(0, 1, 0, 0, 1), positions=2048)
        official = self.path / 'many-official.zdram'
        write_thin(official, base, file)
        self.assertEqual(merged.read_bytes(), official.read_bytes())
        ids = tokens(3, 150)
        with zd.Model(merged, 2) as a, a.session(200) as s, zd.Model(first, 2) as b, b.session(200) as u:
            h, g = zd.run([(s, ids)])[0], zd.run([(u, ids)])[0]
        self.assertTrue(np.isfinite(h).all())
        self.assertGreater(np.median(largest_error(h, g)), .01)

    def test_rewritten_file_gives_the_same_bits(self):
        """Un file riletto e riscritto da zdthin da' al motore gli stessi risultati, bit per bit."""
        base = self.path / 'same.zdram'
        m = hybrids.hybrid(base, seed=5, positions=2048)
        first = self.path / 'same-first.zdram'
        hybrids.changes(first, base, m, .3, 64)
        again = self.path / 'same-again.zdram'
        zdthin.read(first).write(again)
        self.assertEqual(first.read_bytes(), again.read_bytes())
        ids = tokens(4, 120)
        with zd.Model(first, 2) as a, a.session(200) as s, zd.Model(again, 2) as b, b.session(200) as u:
            self.assertTrue(np.array_equal(zd.run([(s, ids)])[0], zd.run([(u, ids)])[0]))

    def test_empty_merge_changes_nothing(self):
        base = self.path / 'none.zdram'
        m = hybrids.hybrid(base, seed=6, positions=2048)
        first = self.path / 'none-first.zdram'
        hybrids.changes(first, base, m, .3, 32)
        out = self.path / 'none-out.zdram'
        zdthin.merge(zdthin.read(first), {}).write(out)
        self.assertEqual(hashlib.sha256(out.read_bytes()).digest(), hashlib.sha256(first.read_bytes()).digest())


if __name__ == '__main__':
    unittest.main()
