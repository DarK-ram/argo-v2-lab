"""kit/train.py su un modello finto con la struttura di Qwen4: il gradiente calcolato uno strato alla volta e' quello della
retropropagazione ordinaria, le direzioni a zero non cambiano il modello, e l'addestramento fa scendere la perdita.

    python3 tests/test_train.py SORGENTI_ZERODRAM
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import fake_qwen4  # noqa: E402
import teacher  # noqa: E402
import train  # noqa: E402

ZERODRAM = sys.argv.pop(1) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else None


@unittest.skipUnless(ZERODRAM, 'servono i sorgenti di ZeroDRAM')
class Train(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = fake_qwen4.write(Path(cls.tmp.name) / 'model')
        cls.q = train.reference(ZERODRAM, 'cpu')
        rng = np.random.default_rng(0)
        cls.seqs = [dict(ids=rng.integers(6, 500, n).tolist()) for n in (100, 128, 70, 190)]
        for k, s in enumerate(cls.seqs):
            n = len(s['ids'])
            s['ce'] = [[p, 1.] for p in range(n // 2, n - 1)] if k % 2 == 0 else []
            s['un'] = [[n // 3, 7]] if k == 1 else []
            s['kl'] = k % 2 == 1

    def model(self, rank=4):
        return train.Model(self.q, teacher.Lazy(self.folder), 'cpu', rank, keep=True, seed=1)

    def test_gradient_and_zero(self):
        m = self.model()
        (group, ids), = train.batches(self.seqs[:2], m.pad, 10**6, 4096)
        t = train.Targets(self.seqs[:2], group, ids.shape[1], 'cpu', dict(ce=1., kl=1., un=.5))
        plain = m.states(ids, on=False)
        self.assertTrue(torch.equal(plain, m.states(ids)))  # B = 0: con le direzioni appena nate il modello e' quello di partenza
        t.anchor(m, plain)
        for p in m.params.values():  # direzioni non nulle, altrimenti meta' dei gradienti e' zero
            for k in ('B3', 'B4'):
                p[k].data = torch.randn(p[k].shape, generator=m.g) * .05
        loss = m.step(ids, t.loss)
        mine = {(i, k): v.grad.clone() for i, p in m.params.items() for k, v in p.items()}
        for p in m.params.values():
            for v in p.values():
                v.grad = None
        # la strada ordinaria: tutto il modello in un grafo solo (qui senza l'arrotondamento a mezza precisione tra gli strati)
        h, e = m.embed(ids)
        h = h.float()
        for i in range(m.count):
            h = m.forward(i, m.layer(i), h, e, ids.shape[1])
        direct = t.loss(m.log_probs(h), torch.arange(len(h)))
        self.assertAlmostEqual(float(direct), loss, delta=.01 * abs(loss))
        direct.backward()
        for (i, k), g in mine.items():
            want = m.params[i][k].grad
            self.assertGreater(float(g.abs().max()), 0)
            self.assertGreater(float((g * want).sum() / (g.norm() * want.norm())), .99, (i, k))
            self.assertAlmostEqual(float(g.norm() / want.norm()), 1., delta=.05, msg=str((i, k)))

    def test_training(self):
        with tempfile.TemporaryDirectory() as out:
            import json
            data = Path(out) / 'dati.json'
            data.write_text(json.dumps(dict(sequences=self.seqs)))
            a = train.argparse.Namespace(zerodram=ZERODRAM, device='cpu', model=str(self.folder), data=str(data), out=out, rank=4, keep=True, seed=0, ce=1., kl=1., un=.3,
                                         tokens=10**6, longest=4096, most=0, epochs=12, lr=3e-3, budget_s=0, save_every=100)
            train.run(a)
            steps = json.loads((Path(out) / 'train.json').read_text())['steps']
            self.assertLess(steps[-1]['ce'], .8 * steps[0]['ce'])            # impara le sequenze chieste
            self.assertLess(steps[-1].get('kl', 0), .2)                       # senza allontanarsi dove deve restare uguale
            d = np.load(Path(out) / 'direzioni.npz')
            self.assertEqual(d['da-4-0'].shape, (64, 4))
            self.assertEqual(d['uo-4-3'].shape, (4, 64))
            self.assertEqual(d['do-4-1'].shape[1], 4)
            self.assertIn('n0', d.files)
            self.assertIn('norm0', d.files)       # strato di ricorrenza
            self.assertNotIn('norm3', d.files)    # strato di attenzione


if __name__ == '__main__':
    unittest.main()
