// Prove di snake_check.mjs: giochi di riferimento giusti e sbagliati, e la risposta vera di Argo v1.
//   node tests/test_snake.mjs [risposta-serpente.txt di Argo v1]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { check, extract } from '../snake_check.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = (n) => fs.readFileSync(path.join(here, 'fixtures', n), 'utf8');
let failed = 0;
const expect = (name, r, want) => {
  const bad = Object.entries(want).filter(([k, v]) => JSON.stringify(r[k]) !== JSON.stringify(v));
  console.log((bad.length ? 'FAIL ' : 'ok   ') + name + (bad.length ? ' ' + JSON.stringify(Object.fromEntries(bad.map(([k]) => [k, r[k]]))) + ' atteso ' + JSON.stringify(Object.fromEntries(bad)) : ''),
    bad.length ? '\n     ' + JSON.stringify({ notes: r.notes, errors: r.runtime_errors, growth: r.growth, from: r.state_from, names: r.state_names }) : '');
  failed += bad.length ? 1 : 0;
};

expect('gioco giusto, variabili globali', await check(fixture('good_globals.html')), { verdict: 'pass', score_increases: true, snake_grows: true, state_from: 'variabili' });
expect('gioco giusto in una funzione (dal canvas), dentro una risposta', await check('Ecco:\n\n```html\n' + fixture('good_closure.html') + '\n```\nBuon gioco!'), { verdict: 'pass', score_increases: true, snake_grows: true, state_from: 'canvas' });
expect('il punteggio non sale', await check(fixture('bad_no_score.html')), { verdict: 'fail', score_increases: false, snake_grows: true });
expect('il serpente non cresce', await check(fixture('bad_no_growth.html')), { verdict: 'fail', score_increases: true, snake_grows: false });
expect('campo fatto di celle della pagina, celle numerate, nomi italiani', await check(fixture('good_cells.html')), { verdict: 'pass', score_increases: true, snake_grows: true, state_from: 'variabili' });
expect('lo stesso con lo stato nascosto in una funzione (dalle classi delle celle)', await check(fixture('good_cells_hidden.html')), { verdict: 'pass', score_increases: true, snake_grows: true, state_from: 'pagina' });
expect('celle della pagina, il serpente non cresce', await check(fixture('bad_cells_no_growth.html')), { verdict: 'fail', score_increases: true, snake_grows: false });
expect('il gioco finisce al primo passo (la testa urta se stessa)', await check(fixture('bad_selfhit.html')), { verdict: 'fail', apples_eaten: 0 });
expect('la mela non sta sulla griglia: non si puo\' mangiare', await check(fixture('bad_offgrid.html')), { verdict: 'fail', apples_eaten: 0 });
expect('caselle scritte [riga, colonna]', await check(fixture('good_rowcol.html')), { verdict: 'pass', score_increases: true, snake_grows: true, body_follows: true, drawn_grows: true, state_from: 'variabili' });
expect('i pezzi restano indietro: il corpo non segue la testa', await check(fixture('bad_body_left_behind.html')), { verdict: 'fail', body_follows: false });
expect('la lista cresce, il serpente disegnato no', await check(fixture('bad_drawn_no_growth.html')), { verdict: 'fail', snake_grows: true, drawn_grows: false });
expect('la pagina lancia errori mentre gira', await check(fixture('bad_throws.html')), { verdict: 'fail' });
expect('errore di sintassi', await check(fixture('bad_syntax.txt')), { verdict: 'fail', js_syntax_ok: false });
expect('nessuna pagina', await check('Certo! Il gioco del serpente e\' un classico.'), { verdict: 'fail', html_found: false });
if (extract('```html\n<html>a</html>\n```\n\n```js\nlet x\n```') !== '<html>a</html>\n') { console.log('FAIL extract'); failed++; } else console.log('ok   extract');
if (process.argv[2]) {
  const r = await check(fs.readFileSync(process.argv[2], 'utf8'));
  expect('risposta di Argo v1: punti si\', crescita no', r, { verdict: 'fail', js_syntax_ok: true, runs: true, score_increases: true, snake_grows: false, restart_doubles_speed: true });
  console.log('     Argo v1:', JSON.stringify({ apples: r.apples_eaten, growth: r.growth, names: r.state_names, notes: r.notes }));
}
console.log(failed ? `${failed} prove fallite` : 'tutte le prove passano');
process.exit(failed ? 1 : 0);
