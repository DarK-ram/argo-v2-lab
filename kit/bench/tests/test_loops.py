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
        bad = '```js\nlet x = 1;\n' + 'snake.push(head);\n' * 20 + '```'
        self.assertTrue(loops.code_lines(bad)['found'])
        cells = '```html\n<div id="board">\n' + '<div class="cell"></div>\n' * 9 + '</div>\n```'
        self.assertFalse(loops.code_lines(cells)['found'])  # le nove caselle di un tris sono volute
        group = '```js\n' + 'ctx.fillRect(a, b, c, d);\nctx.stroke();\nupdateScore(score);\n' * 5 + '```'
        self.assertEqual(loops.code_lines(group)['group'], 3)
        self.assertFalse(loops.code_lines('```js\n' + 'ctx.fillRect(a, b, c, d);\nctx.stroke();\nupdateScore(score);\n' * 3 + '```')['found'])
        self.assertFalse(loops.code_lines(GOOD)['found'])  # regole simili, tabelle e righe di zeri non sono loop
        self.assertTrue(loops.code_lines('```js\n' + 'console.log("ciao");\n' * 15)['found'])  # anche in un blocco rimasto aperto

    def test_what_the_first_real_answers_taught(self):
        # falsi allarmi trovati rileggendo le prime risposte vere di Qwen4, Swift e Argo v1
        self.assertFalse(loops.analyse("| a | b |\n|---|---|---|---|---|\n| 1 | 2 |\nFine del piano di studio.")['loop'])
        self.assertFalse(loops.analyse("Ecco:\n```js\nlet board = ['', '', '', '', '', '', '', '', ''];\n```\nBuon gioco!")['loop'])
        self.assertFalse(loops.analyse("**7/26**\n\nIl numero di modi per scegliere 2 palline rosse su 7 è C(7,2) = 21. Quindi P = 21/78 = **7/26**.")['loop'])
        self.assertTrue(loops.analyse("Il gatto dorme sul divano. " * 5)['loop'])
        self.assertFalse(loops.premature("Se hai bisogno di altri miglioramenti come la persistenza dei dati, fammelo sapere! 😊")['found'])
        self.assertFalse(loops.premature("apri un livello e torna indietro fino al caso base. 🪆")['found'])
        self.assertTrue(loops.premature("Per usarla devi copiare il codice in un file e poi aprire il")['found'])
        self.assertFalse(loops.premature("- Quando trovi tutte le coppie appare un messaggio\n- Il pulsante **Ricomincia** mescola le carte e ricomincia la partita")['found'])  # una voce d'elenco
        self.assertTrue(loops.premature("Poi apri il file nel browser, premi il tasto di avvio,")['found'])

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
        # nei pensieri rifare un conto una volta e' una verifica; lo stesso paragrafo tre volte e' un giro a vuoto
        step = 'So the total is 3 times 24 plus 7 times 6, which gives 72 plus 42 = 114.'
        other = ['First I count the subsets that contain zero.', 'Then I count the others, there are three.', 'Wait, let me verify the count once more.']
        once = loops.analyse('114', thinking='\n\n'.join([other[0], step, other[1], step]))
        self.assertNotIn('thinking_paragraphs', once['loop_kinds'])
        thrice = loops.analyse('114', thinking='\n\n'.join([other[0], step, other[1], step, other[2], step]))
        self.assertIn('thinking_paragraphs', thrice['loop_kinds'])
        self.assertTrue(loops.analyse('\n\n'.join([other[0], step, other[1], step]))['paragraphs']['found'])  # in una risposta bastano due
        # battute corte e righe di formule che tornano uguali non sono paragrafi ripetuti
        talk = '\n\n'.join(['**GINO:** No.', '**LINA:** Ma dove vai?', '**GINO:** No.', '**LINA:** Allora resto.', '**GINO:** No.'])
        self.assertFalse(loops.analyse(talk)['paragraphs']['found'])

    def test_blocks(self):
        draft = ['function uguali(a, b) {', '  if (a === b) return true;', '  if (Number.isNaN(a) && Number.isNaN(b)) return true;', '  return false;', '}']
        note = lambda k: [f'Nota numero {k}: controllo un caso diverso dagli altri, il numero {k * 7}.']
        twice = '\n'.join(note(1) + draft + note(2) + draft + note(3))
        self.assertFalse(loops.blocks(twice)['found'])  # una bozza e la bella copia
        thrice = '\n'.join(note(1) + draft + note(2) + draft + note(3) + draft)
        b = loops.blocks(thrice)
        self.assertTrue(b['found'] and b['most'] == 3 and b['covered'] == 15)
        self.assertIn('thinking_blocks', loops.analyse('ok', thinking=thrice)['loop_kinds'])
        cycle = '\n'.join(['Hmm, actually, I realize I should reconsider.', 'OK, final: 1.'] * 5)
        self.assertTrue(loops.blocks(cycle)['found'])
        self.assertFalse(loops.blocks('\n'.join(['Hmm, actually, I realize I should reconsider.', 'OK, final: 1.'] * 2))['found'])
        table = '\n'.join(f'| {k} | {k * k} | {k ** 3} |' for k in range(1, 40))  # righe tutte diverse
        self.assertFalse(loops.blocks(table)['found'])
        zeros = '\n'.join(['[0, 0, 0, 0, 0, 0],'] * 6)  # una matrice di zeri voluta: poche righe corte
        self.assertFalse(loops.blocks(zeros)['found'])

    @unittest.skipUnless(SNAKE, 'ARGO_V1_SNAKE non indicato')
    def test_argo_v1_snake_answer(self):
        r = loops.analyse(Path(SNAKE).read_text(encoding='utf-8'), needs_code=True)
        self.assertFalse(r['loop'], r['loop_kinds'])
        self.assertFalse(r['premature']['found'])
        self.assertGreater(r['compression'], .2)


if __name__ == '__main__':
    unittest.main()
