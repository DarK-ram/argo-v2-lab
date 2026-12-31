"""Prove di lunghi.py sulle parti che non hanno bisogno del modello: trovare il blocco che torna, sceglierne uno da ripetere,
giudicare se la continuazione lo riscrive."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lunghi  # noqa: E402

DRAFT = ['function uguali(a, b) {\n', '  if (a === b) return true;\n', '  if (Number.isNaN(a) && Number.isNaN(b)) return true;\n', '  return false;\n', '}\n']
note = lambda k: f'Nota {k}: controllo un caso diverso dagli altri, il numero {k * 7}.\n'


class Lunghi(unittest.TestCase):
    def test_natural(self):
        text = note(1) + note(2) + ''.join(DRAFT) + '\nHmm, wait.\n' + ''.join(DRAFT) + '\nHmm, wait.\n' + ''.join(DRAFT) + note(3)
        n = lunghi.natural(text)
        raw = text.splitlines(keepends=True)
        self.assertEqual(n['times'], 3)
        self.assertEqual(raw[n['cut']], DRAFT[0])                      # si taglia dove comincia la terza copia
        self.assertEqual(''.join(raw[:n['cut']]).count(DRAFT[1]), 2)   # nel contesto ci sono due copie intere
        a, b = n['block']
        self.assertEqual([l for l in raw[a:b] if l.strip()], DRAFT + ['Hmm, wait.\n'])  # un periodo: la bozza e la frase di passaggio
        self.assertIsNone(lunghi.natural(note(1) + ''.join(DRAFT) + note(2) + ''.join(DRAFT) + note(3)))  # due copie non sono un giro

    def test_choose(self):
        text = ''.join(note(k) for k in range(1, 40))
        rng = np.random.default_rng(3)
        found = lunghi.choose(text, rng, most=2)
        raw = text.splitlines(keepends=True)
        self.assertEqual(len(found), 2)
        for a, b in found:
            self.assertTrue(3 <= b - a <= 10 and a >= 3 and b < len(raw) - 1)
            self.assertTrue(120 <= sum(map(len, raw[a:b])) <= 1000)
        self.assertTrue(found[0][1] <= found[1][0])  # non si sovrappongono
        self.assertEqual(lunghi.choose('poche righe\nqui\n', rng), [])

    def test_judge(self):
        again = ''.join(DRAFT) + 'Poi basta.\n'
        self.assertTrue(lunghi.judge(again, DRAFT, 'stop', False)['stuck'])
        self.assertTrue(lunghi.judge('Hmm, wait.\n' + ''.join(DRAFT), DRAFT, 'length', False)['stuck'])     # prima una frase, poi di nuovo il blocco
        other = 'La funzione e\' pronta, passo alla risposta.\nElenco i casi limite.\nPoi scrivo gli esempi.\n'
        r = lunghi.judge(other, DRAFT, 'stop', True)
        self.assertTrue(r['exits'] and r['closes_thoughts'] and not r['stuck'])
        self.assertFalse(lunghi.judge(DRAFT[0] + other, DRAFT, 'stop', False)['stuck'])                      # una riga uguale non basta
        cycle = ['OK, final: 1.\n', 'Hmm, actually, I realize I should reconsider.\n']
        self.assertTrue(lunghi.judge(''.join(cycle * 2), cycle, 'length', False)['stuck'])                  # un ciclo di due righe
        self.assertFalse(lunghi.judge('OK, final: 1.\nThe answer is 1.\n', cycle, 'stop', True)['stuck'])


if __name__ == '__main__':
    unittest.main()
