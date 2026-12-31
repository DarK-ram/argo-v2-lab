"""Il file finale e l'archivio delle differenze (build.py): le direzioni vecchie restano, quelle nuove ci sono, e lo script
dell'archivio rifa' lo stesso file byte per byte."""
import argparse
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build  # noqa: E402
import zdthin  # noqa: E402


class Build(unittest.TestCase):
    def test_make_and_rebuild(self):
        rng = np.random.default_rng(5)
        part = lambda k, n, r: zdthin.Part.make(rng.normal(size=(k, r)), rng.normal(size=(r, n)), rng.normal(size=r) * (rng.random(r) < .2))
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            old = zdthin.Thin(4, hashlib.sha256(b'modello').digest(), 'base.zdram', tail=b'NOTICE di chi ha fatto il file di partenza\n')
            for l in range(4):
                old.parts[l] = [part(64, 96, 32), part(128, 64, 32)]
            old.write(t / 'swift.zdram')
            zdthin.save_parts(t / 'a.npz', {(3, 1): part(128, 64, 5), (2, 1): part(128, 64, 16)})
            zdthin.save_parts(t / 'b.npz', {(3, 1): part(128, 64, 7), (1, 0): part(64, 96, 3)})
            a = argparse.Namespace(swift=str(t / 'swift.zdram'), add=[str(t / 'a.npz'), str(t / 'b.npz')], out=str(t / 'argo.zdram'), delta=str(t / 'delta'), any_base=True)
            final = build.make(a)
            new = zdthin.read(t / 'argo.zdram')
            self.assertEqual(final, hashlib.sha256((t / 'argo.zdram').read_bytes()).hexdigest())
            self.assertEqual((new.rank(3, 1), new.rank(2, 1), new.rank(1, 0), new.rank(0, 0)), (64, 64, 64, 32))
            for l in range(4):
                for j in range(2):
                    p, q = old.parts[l][j], new.parts[l][j]
                    self.assertEqual(q.D16[:, :32].tobytes(), p.D16.tobytes())  # le direzioni di partenza, bit per bit
                    self.assertEqual(q.U16[:32].tobytes(), p.U16.tobytes())
            self.assertEqual(int(new.parts[3][1].active().sum()), 32 + 12)  # due aggiunte allo stesso strato si sommano
            self.assertTrue(new.tail.startswith(old.tail) and b'Argo v2' in new.tail)
            # lo script dell'archivio, con un file di partenza diverso, si rifiuta
            other = t / 'altro.zdram'
            old.parts[0][0] = part(64, 96, 32)
            old.write(other)
            r = subprocess.run([sys.executable, str(t / 'delta' / 'ricostruisci.py'), str(other), str(t / 'delta' / 'correzione-v2.npz'), str(t / 'x.zdram')], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((t / 'x.zdram').exists())
            sums = (t / 'delta' / 'SHA256SUMS').read_text()
            self.assertIn(final + '  argo.zdram', sums)


if __name__ == '__main__':
    unittest.main()
