"""La scelta dei blocchi da ripetere nella calibrazione lunga, e la divisione delle sorgenti tra stima e controllo."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import longcal  # noqa: E402


class LongCal(unittest.TestCase):
    def test_blocks(self):
        rng = np.random.default_rng(7)
        pieces, ids = [], []
        for line in range(60):  # 60 righe di 12 token; l'ultimo token di ogni riga finisce con un a capo
            for k in range(12):
                pieces.append('x\n' if k == 11 else 'x ')
                ids.append(int(rng.integers(1000)))
        ids, n_prompt, close = np.asarray(ids), 24, 480
        found = longcal.blocks_of(ids, pieces, n_prompt, close, np.random.default_rng(1), 10)
        self.assertEqual(len(found), 10)
        for a, b in found:
            self.assertTrue(30 <= b - a <= 250 and a >= n_prompt + 20)
            self.assertTrue(pieces[a - 1].endswith('\n') and pieces[b - 1].endswith('\n'))  # da inizio riga a fine riga
            self.assertTrue(3 <= (b - a) // 12 <= 10)
            self.assertTrue(b <= close - 8 or a >= close + 1)                               # mai a cavallo della fine dei pensieri
            self.assertTrue(b + 8 <= (close if b <= close else len(ids)))                   # dopo il blocco il testo continua
        self.assertEqual(found, longcal.blocks_of(ids, pieces, n_prompt, close, np.random.default_rng(1), 10))  # stessa scelta a ogni giro
        self.assertEqual(longcal.blocks_of(ids[:40], pieces[:40], n_prompt, None, np.random.default_rng(1), 5), [])

    def test_split(self):
        src = longcal.all_sources([11, 12])
        self.assertEqual(len(src), 128)
        self.assertEqual(sum(s['part'] == 'eval' for s in src), 32)
        fit_q, eval_q = {s['question'] for s in src if s['part'] == 'fit'}, {s['question'] for s in src if s['part'] == 'eval'}
        self.assertFalse(fit_q & eval_q)  # una domanda sta da una parte sola, con tutti i suoi semi
        parts = [{s['part'] for s in longcal.shard(src, f'{i}/8')} for i in range(8)]
        self.assertEqual(parts, [{'fit'}] * 6 + [{'eval'}] * 2)


if __name__ == '__main__':
    unittest.main()
