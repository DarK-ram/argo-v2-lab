"""Prove dei rilevatori di loop: ogni tipo scatta sul suo caso e tace sui testi legittimi che gli somigliano."""
import os
import unittest
from pathlib import Path

import loops

SNAKE = os.environ.get('ARGO_V1_SNAKE')  # risposta-serpente.txt di Argo v1

GOOD = """Ecco come funziona il gioco: il serpente si muove sulla griglia e ogni mela vale un punto.

```html
<!DOCTYPE html>
<html lang="it">
<head>
<style>
.a { color: red; }
.b { color: red; }
.c { color: red; }
.d { color: blue; }
</style>
</head>
<body>
<table>
<tr><td>0</td><td>0</td><td>0</td></tr>
<tr><td>0</td><td>1</td><td>0</td></tr>
<tr><td>0</td><td>0</td><td>2</td></tr>
</table>
<script>
const grid = [
  [0, 0, 0, 0],
  [0, 0, 0, 0],
  [0, 0, 0, 0],
];
function a() { return 1; }
function b() { return 2; }
</script>
</body>
</html>
```

Usa le frecce per muoverti. Buon divertimento!"""


class Kinds(unittest.TestCase):
    def test_single_word(self):
        self.assertTrue(loops.runs('Il risultato e ' + 'molto ' * 12 + 'grande.')['found'])
        self.assertFalse(loops.runs('molto molto bene, davvero molto bene.\n==========\n----------\n')['found'])

    def test_consecutive_phrases(self):
        r = loops.consecutive('Inizio. ' + 'Now I can write the full code.\n\n' * 5 + 'fine')
        self.assertTrue(r['found'])
        self.assertIn('now i can write the full code', r['phrase'])
        self.assertFalse(loops.consecutive('Prima frase diversa. Seconda frase diversa ancora. Terza frase che non ripete nulla di cio che precede.')['found'])
        self.assertFalse(loops.consecutive('a b c ' * 3)['found'])  # tre volte non bastano

    def test_paragraphs(self):
        p = 'Questo paragrafo spiega con calma che cosa fa il programma e perche funziona.'
        self.assertTrue(loops.paragraphs(f'{p}\n\nAltro testo qualunque, lungo abbastanza da contare come paragrafo.\n\n{p}')['found'])
        self.assertFalse(loops.paragraphs(f'{p}\n\nAltro testo qualunque, lungo abbastanza da contare come paragrafo.')['found'])

    def test_code_lines(self):
        bad = '```js\nlet x = 1;\n' + 'snake.push(head);\n' * 6 + '```'
        self.assertTrue(loops.code_lines(bad)['found'])
        group = '```js\n' + 'ctx.fillRect(a, b, c, d);\nctx.stroke();\nupdateScore(score);\n' * 4 + '```'
        self.assertEqual(loops.code_lines(group)['group'], 3)
        self.assertFalse(loops.code_lines(GOOD)['found'])  # regole simili, tabelle e righe di zeri non sono loop
        self.assertTrue(loops.code_lines('```js\n' + 'console.log("ciao");\n' * 9)['found'])  # anche in un blocco rimasto aperto

    def test_circling_uses_the_engine_rule(self):
        thought = 'Let me write the code now. I will write the full file. ' * 40
        self.assertTrue(loops.circling(thought, 200, 3)['found'])
        varied = ' '.join(f'Passo {i}: considero il caso numero {i * 7} e ne ricavo il valore {i * i + 3}.' for i in range(80))
        self.assertFalse(loops.circling(varied, 200, 3)['found'])
        # la regola sui token: 400 token di cui al massimo un gruppo di 12 su 8 e' nuovo
        self.assertTrue(loops.circles(list(range(10)) * 60, least=400, share=8))
        self.assertFalse(loops.circles(list(range(600)), least=400, share=8))
        self.assertFalse(loops.circles(list(range(10)) * 30, least=400, share=8))  # 300 token: troppo pochi per dirlo

    def test_restart(self):
        self.assertTrue(loops.restart(GOOD + '\n\n' + GOOD)['found'])
        self.assertFalse(loops.restart(GOOD)['found'])

    def test_premature(self):
        self.assertTrue(loops.premature('Ecco il codice:\n```html\n<html><body>')['found'])
        self.assertTrue(loops.premature('```html\n<!DOCTYPE html><html><body></body>\n```')['html_unclosed'])
        self.assertTrue(loops.premature('Certo, ecco il gioco.', needs_code=True)['found'])
        self.assertTrue(loops.premature('Il serpente si muove e quando mangia la mela allora il punteggio')['mid_sentence'])
        self.assertFalse(loops.premature(GOOD, needs_code=True)['found'])
        self.assertFalse(loops.premature('```html\n<html>', state='length')['found'])  # fermata dal limite: non e' colpa sua

    def test_analyse(self):
        ok = loops.analyse(GOOD, needs_code=True)
        self.assertFalse(ok['loop'])
        self.assertFalse(ok['premature']['found'])
        wanted = loops.analyse('ok\n' * 10, repetition_wanted=True)
        self.assertFalse(wanted['loop'])
        self.assertIn('runs', wanted['loop_kinds'])
        cut = loops.analyse('testo', state='length', limit=4096, tokens=900)
        self.assertTrue(cut['engine_stopped_loop'] and cut['loop'])
        self.assertFalse(loops.analyse('testo', state='length', limit=900, tokens=900)['engine_stopped_loop'])
        think = loops.analyse('La risposta e 4.', thinking='Wait. Let me check again whether it is right. ' * 30)
        self.assertIn('thinking_consecutive', think['loop_kinds'])

    @unittest.skipUnless(SNAKE, 'ARGO_V1_SNAKE non indicato')
    def test_argo_v1_snake_answer(self):
        r = loops.analyse(Path(SNAKE).read_text(encoding='utf-8'), needs_code=True)
        self.assertFalse(r['loop'], r['loop_kinds'])
        self.assertFalse(r['premature']['found'])
        self.assertGreater(r['compression'], .2)


if __name__ == '__main__':
    unittest.main()
