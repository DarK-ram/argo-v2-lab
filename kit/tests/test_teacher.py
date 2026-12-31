"""kit/teacher.py contro il codice di riferimento di ZeroDRAM usato direttamente, su un modello finto con la struttura di Qwen4.

    python3 tests/test_teacher.py SORGENTI_ZERODRAM
"""
import json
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

ZERODRAM = sys.argv.pop(1) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else None


def straight(q, files, ids):
    """Come large/qwen4.py::check: tutte le sequenze, lunghe uguali, in un colpo solo. Restituisce stati finali e contributi 'gx'."""
    c, T = files.config, ids.shape[1]
    net, gx = q.Net(c, T), []
    with torch.no_grad():
        g = q.Grams(files)
        e = g.fetch(g.rows(ids)).flatten(2).flatten(0, 1)
        flat = torch.from_numpy(ids).long().flatten()
        H = files(teacher.P + 'embed_tokens.weight')[flat][:, None].repeat(1, teacher.B, 1).to(torch.bfloat16)
        for i in range(c['num_hidden_layers']):
            L = q.Layer(files, net, i).cuda(net)
            got = {}
            h, z, w = net.before(L, H.float(), e.float() if L.K is not None else None, lambda k, x: got.__setitem__(k, x) or x)
            gx.append(got['gx'].numpy())
            again = net.layer(L, H.float(), e.float() if L.K is not None else None)  # la strada del riferimento, per intero
            mine = h + net.mixture(z, L, *net.route(z @ L.R))[:, None] * w[..., None]
            assert torch.equal(again, mine), 'la scomposizione dello strato non e\' quella del riferimento'
            H = again.to(torch.bfloat16)
        end, head = q.Gate(files, teacher.P + 'hyper_connection_mixer.', False).cuda(), files('lm_head.weight').float()
        return (end(H.float())[0] @ head.T).log_softmax(-1).numpy(), gx


@unittest.skipUnless(ZERODRAM, 'servono i sorgenti di ZeroDRAM')
class Teacher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model = fake_qwen4.write(Path(cls.tmp.name) / 'model')
        cls.q = teacher.reference(ZERODRAM)
        cls.files = teacher.Lazy(cls.model)
        cls.rng = np.random.default_rng(3)

    def test_lazy_reads_what_safetensors_reads(self):
        from safetensors import safe_open
        for name in list(self.files.where)[::37]:
            with safe_open(str(self.model / self.files.where[name]), 'pt') as f:
                self.assertTrue(torch.equal(f.get_tensor(name), self.files(name)), name)

    def test_same_as_reference_in_one_go(self):
        ids = self.rng.integers(6, 512, (3, 128))
        want, gx = straight(self.q, self.files, ids)
        out = Path(self.tmp.name) / 'a'
        teacher.run(self.q, self.files, [(f's{k}', row) for k, row in enumerate(ids)], out, log=lambda *a: None)
        top = np.load(out / 'top.npz')
        flat = want.reshape(-1, want.shape[-1])
        self.assertGreater((top['ids'][:, 0] == flat.argmax(-1)).mean(), .98)
        self.assertLess(np.abs(top['lp'][:, :8] - np.sort(flat, -1)[:, ::-1][:, :8]).max(), 5e-3)  # gli stati passano da 16 bit tra uno strato e l'altro, come nel riferimento
        for i in (0, 1, 3):
            mine = np.load(out / f'gx-{i:02d}.npy').astype('f4')
            self.assertLess(np.abs(mine - gx[i]).max(), 1e-3 * max(1., np.abs(gx[i]).max()), f'strato {i}')
        nxt = top['next'].reshape(3, 128)
        self.assertTrue(np.isnan(nxt[:, -1]).all())
        self.assertLess(np.abs(nxt[:, :-1] - np.take_along_axis(want.reshape(3, 128, -1)[:, :-1], ids[:, 1:, None], -1)[..., 0]).max(), 5e-3)

    def test_lengths_may_differ_and_only_some_are_kept(self):
        ids = [self.rng.integers(6, 512, n) for n in (70, 130, 64, 33)]
        out = Path(self.tmp.name) / 'b'
        teacher.run(self.q, self.files, [(('tieni/' if k % 2 == 0 else 'altro/') + str(k), s) for k, s in enumerate(ids)], out, keep=lambda n: n.startswith('tieni/'), log=lambda *a: None)
        index, top = json.loads((out / 'index.json').read_text()), np.load(out / 'top.npz')
        self.assertEqual(index['kept'], ['tieni/0', 'tieni/2'])
        gx = np.load(out / 'gx-02.npy')
        self.assertEqual(gx.shape, (70 + 64, 64))
        for k, s in enumerate(ids):  # ogni sequenza da sola, con il riferimento, allungata allo stesso modo
            want, g = straight(self.q, self.files, np.concatenate([s, np.full(-len(s) % 64, 5)])[None])
            want, g = want[:len(s)], [x[:len(s)] for x in g]  # una sola sequenza: le righe sono le posizioni
            a = index['sequences'][k]['start']
            mine = top['ids'][a:a + len(s)].astype('i8')
            self.assertLess(np.abs(top['lp'][a:a + len(s)] - np.take_along_axis(want, mine, -1)).max(), 1e-3, k)
            self.assertGreater((mine[:, 0] == want.argmax(-1)).mean(), .98, k)  # insieme ad altre sequenze i conti cambiano nelle ultime cifre
            if k == 2:
                self.assertLess(np.abs(gx[70:].astype('f4') - g[2]).max(), 1e-3 * max(1., np.abs(g[2]).max()))

    def test_plan_of_files(self):
        use = teacher.plan(self.files.where, 4)
        table = [f for f, (a, b) in use.items() if b < 0]
        self.assertEqual(len(table), 1)
        self.assertTrue(all(b == 4 or b < 0 or 0 <= a <= b <= 3 for a, b in use.values()))


if __name__ == '__main__':
    unittest.main(verbosity=1)
