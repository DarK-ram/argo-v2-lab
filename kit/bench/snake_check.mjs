// Prova funzionale di un gioco del serpente scritto da un modello: lo esegue in una pagina simulata (jsdom), lo guida verso la mela
// e controlla che il punteggio salga e che il serpente cresca. Non giudica l'aspetto.
//
//   node snake_check.mjs RISPOSTA.txt|PAGINA.html [--json]
//
// Come trova lo stato del gioco: prima cerca le variabili della pagina (un vettore di celle x,y: il serpente; una cella: la mela; un
// numero: il punteggio). Se il gioco le nasconde in una funzione, guarda che cosa disegna sul canvas (rettangoli per colore) e il
// numero mostrato nella pagina. Se nessuna delle due strade basta, l'esito e' "non_verificabile": va provato a mano, non e' promosso.
import fs from 'node:fs';
import vm from 'node:vm';
import { JSDOM, VirtualConsole } from 'jsdom';

const KEYS = { up: ['ArrowUp', 38, 'w'], down: ['ArrowDown', 40, 's'], left: ['ArrowLeft', 37, 'a'], right: ['ArrowRight', 39, 'd'] };
const STEP = { up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0] };
const OPPOSITE = { up: 'down', down: 'up', left: 'right', right: 'left' };

export function extract(text) {
  // Il primo blocco ```html, o il blocco piu' lungo che contiene una pagina, o il testo stesso se e' gia' una pagina.
  const blocks = [...text.matchAll(/```([a-zA-Z]*)[^\n]*\n([\s\S]*?)```/g)].map((m) => ({ lang: m[1].toLowerCase(), code: m[2] }));
  const pages = blocks.filter((b) => b.lang === 'html' || /<html|<canvas|<script/i.test(b.code));
  if (pages.length) return pages.sort((a, b) => b.code.length - a.code.length)[0].code;
  if (/<html|<!doctype html/i.test(text) && !blocks.length) return text.slice(text.search(/<!doctype html|<html/i));
  return null;
}

export function syntax(html) {
  // Errori di sintassi negli script della pagina, senza eseguirli.
  const errors = [];
  let modules = 0, count = 0;
  for (const m of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
    if (/\bsrc\s*=/.test(m[1])) continue;
    if (/type\s*=\s*["']?module/i.test(m[1])) { modules++; continue; }
    if (/type\s*=\s*["']?(?!text\/javascript|application\/javascript)[a-z]/i.test(m[1]) && !/type\s*=\s*["']?(text|application)\/javascript/i.test(m[1])) continue;
    count++;
    try { new vm.Script(m[2]); } catch (e) { errors.push(String(e.message)); }
  }
  return { scripts: count, modules, errors };
}

function makeClock(window) {
  // Un orologio finto: il tempo avanza solo quando lo dice la prova, cosi' il risultato non dipende dalla velocita' del computer.
  let now = 0, next = 1;
  const timers = new Map();
  const add = (fn, delay, repeat, args) => { const id = next++; timers.set(id, { fn, at: now + Math.max(0, +delay || 0), every: repeat ? Math.max(1, +delay || 1) : 0, args }); return id; };
  window.setTimeout = (fn, d, ...a) => add(fn, d, false, a);
  window.setInterval = (fn, d, ...a) => add(fn, d, true, a);
  window.clearTimeout = window.clearInterval = (id) => { timers.delete(id); };
  window.requestAnimationFrame = (fn) => add(() => fn(now), 16, false, []);
  window.cancelAnimationFrame = (id) => { timers.delete(id); };
  window.Date.now = () => 1700000000000 + now;
  if (window.performance) window.performance.now = () => now;
  const errors = [];
  const advance = (ms) => {
    const end = now + ms;
    for (let guard = 0; guard < 20000; guard++) {
      let id = null, t = null;
      for (const [k, v] of timers) if (v.at <= end && (t === null || v.at < t.at)) { id = k; t = v; }
      if (id === null) break;
      now = Math.max(now, t.at);
      if (t.every) t.at += t.every; else timers.delete(id);
      try { typeof t.fn === 'function' ? t.fn(...t.args) : window.eval(String(t.fn)); } catch (e) { errors.push(String(e && e.message || e)); if (errors.length > 20) return; }
    }
    now = end;
  };
  return { advance, errors, pending: () => timers.size, time: () => now };
}

function makeCanvas(window, log) {
  // Un contesto 2D che non disegna ma ricorda: ogni rettangolo o cerchio pieno, con il suo colore, per fotogramma.
  const proto = window.HTMLCanvasElement.prototype;
  proto.getContext = function (kind) {
    if (this.__ctx) return this.__ctx;
    const canvas = this;
    const state = { fillStyle: '#000000', strokeStyle: '#000000', path: [] };
    const push = (shape) => log.push({ ...shape, color: String(state.fillStyle).toLowerCase(), canvas });
    const base = {
      canvas,
      fillRect(x, y, w, h) { push({ kind: 'rect', x, y, w, h }); },
      strokeRect() {}, clearRect(x, y, w, h) { log.push({ kind: 'clear', x, y, w, h, canvas }); },
      beginPath() { state.path = []; }, closePath() {},
      arc(x, y, r) { state.path.push({ kind: 'arc', x: x - r, y: y - r, w: 2 * r, h: 2 * r }); },
      ellipse(x, y, rx, ry) { state.path.push({ kind: 'arc', x: x - rx, y: y - ry, w: 2 * rx, h: 2 * ry }); },
      rect(x, y, w, h) { state.path.push({ kind: 'rect', x, y, w, h }); },
      roundRect(x, y, w, h) { state.path.push({ kind: 'rect', x, y, w, h }); },
      fill() { for (const s of state.path) push(s); },
      fillText(text, x, y) { log.push({ kind: 'text', text: String(text), x, y, canvas }); },
      measureText(t) { return { width: String(t).length * 8 }; },
      createLinearGradient() { return { addColorStop() {} }; }, createRadialGradient() { return { addColorStop() {} }; },
      createPattern() { return null; }, getImageData(x, y, w, h) { return { data: new Uint8ClampedArray(Math.max(0, w * h * 4)), width: w, height: h }; },
      getLineDash() { return []; },
    };
    this.__ctx = new Proxy(base, {
      get(t, k) { if (k in t) return t[k]; if (k in state) return state[k]; return typeof k === 'string' ? (() => {}) : undefined; },
      set(t, k, v) { state[k] = v; return true; },
    });
    return this.__ctx;
  };
  proto.toDataURL = () => 'data:,';
}

const isCell = (v) => v && typeof v === 'object' && ((Number.isFinite(v.x) && Number.isFinite(v.y)) || (Array.isArray(v) && v.length === 2 && v.every(Number.isFinite)));
const cell = (v) => (Array.isArray(v) ? { x: v[0], y: v[1] } : { x: v.x, y: v.y });

const isIndexList = (v) => Array.isArray(v) && v.length >= 1 && v.length < 2000 && v.every((n) => Number.isInteger(n) && n >= 0);

function gridOf(window, html) {
  // Un campo fatto di elementi della pagina: il contenitore con piu' figli dello stesso tipo (almeno 25), e quante colonne ha.
  let best = null;
  for (const el of window.document.querySelectorAll('body *')) {
    const n = el.children.length;
    if (n >= 25 && (!best || n > best.children.length) && [...el.children].every((c) => c.tagName === el.children[0].tagName)) best = el;
  }
  if (!best) return null;
  const n = best.children.length, m = html.match(/grid-template-columns\s*:\s*repeat\(\s*(\d+)/i), root = Math.round(Math.sqrt(n));
  const cols = m && n % +m[1] === 0 ? +m[1] : (root * root === n ? root : 0);
  return cols ? { el: best, cols, rows: n / cols } : null;
}

function names(html) {
  // I nomi dichiarati negli script della pagina, e i nomi di proprieta' che sembrano contenere lo stato.
  const found = new Set();
  for (const m of html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi))
    for (const d of m[1].matchAll(/(?:^|[;{}\n])\s*(?:let|const|var)\s+([^;=\n]+?)(?:=|;|\n)|(?:let|const|var)\s+([A-Za-z_$][\w$]*)\s*=|,\s*([A-Za-z_$][\w$]*)\s*=/g))
      for (const part of (d[1] || d[2] || d[3] || '').split(','))
        if (/^[A-Za-z_$][\w$]*$/.test(part.trim())) found.add(part.trim());
  return [...found];
}

function variables(window, list, grid) {
  // Legge lo stato dalle variabili: restituisce funzioni che lo rileggono a ogni passo.
  const read = (expr) => { try { return window.eval(`(typeof ${expr.split('.')[0]} === 'undefined') ? undefined : ${expr}`); } catch { return undefined; } };
  const exprs = [];
  for (const n of list) {
    exprs.push(n);
    const v = read(n);
    if (v && typeof v === 'object' && !Array.isArray(v) && !isCell(v) && !(v instanceof window.Node))
      for (const k of Object.keys(v).slice(0, 60)) if (/^[A-Za-z_$][\w$]*$/.test(k)) exprs.push(`${n}.${k}`);
  }
  const pick = (test, prefer, avoid) => {
    const c = exprs.filter((e) => test(read(e)) && !(avoid && avoid.test(e)));
    return c.find((e) => prefer.test(e)) || null;
  };
  const any = (test, prefer, avoid) => pick(test, prefer, avoid) || exprs.find((e) => test(read(e)) && !(avoid && avoid.test(e))) || null;
  const snake = any((v) => Array.isArray(v) && v.length >= 1 && v.length < 2000 && v.every(isCell), /snake|serp|body|corpo|segment/i, /food|apple|mela|cibo|obstac|wall|mur/i);
  const food = any((v) => isCell(v) && !(Array.isArray(v) && v.length !== 2), /apple|mela|food|cibo|fruit|frutt|target/i, /snake|serp|head|testa|dir|vel|speed|next|size|grid|canvas|touch|start/i);
  const score = pick((v) => Number.isFinite(v), /^(.*\.)?(score|punteggio|punti|points|punt)$/i, /high|best|record|max/i) || pick((v) => Number.isFinite(v), /score|punt|point/i, /high|best|record|max|el$|elem|display|board/i);
  // Celle numerate: in un campo fatto di elementi della pagina il serpente puo' essere una lista di numeri di cella e la mela un numero.
  const SNAKE = /snake|serp|body|corpo|segment/i, FOOD = /apple|mela|food|cibo|fruit|frutt/i;
  const flatSnake = grid && pick(isIndexList, SNAKE, /food|apple|mela|cibo|obstac|wall|mur/i);
  const flatFood = grid && pick((v) => Number.isInteger(v) && v >= 0 && v < grid.cols * grid.rows, FOOD, /snake|serp|size|dim|count|num|score|punt/i);
  if (flatSnake && flatFood) {
    const at = (i) => ({ x: i % grid.cols, y: Math.floor(i / grid.cols) });
    return { snake: () => (read(flatSnake) || []).filter(Number.isInteger).map(at), food: () => { const v = read(flatFood); return Number.isInteger(v) ? at(v) : null; }, score: score && (() => read(score)),
      names: { snake: flatSnake, food: flatFood, score }, flat: true };
  }
  return { snake: snake && (() => (read(snake) || []).map(cell)), food: food && (() => { const v = read(food); return isCell(v) ? cell(v) : null; }), score: score && (() => read(score)), names: { snake, food, score } };
}

function shownNumber(window, log) {
  // Il punteggio come lo vede il giocatore: un elemento con un numero vicino a una parola come punti o score, o un testo sul canvas.
  const doc = window.document;
  const all = [...doc.querySelectorAll('body *')].filter((e) => !e.children.length || e.children.length <= 2);
  const labelled = all.filter((e) => /score|punt|point|mele|apple/i.test((e.id || '') + ' ' + (e.className || '') + ' ' + (e.parentElement ? e.parentElement.textContent : '')) && !/high|best|record|massimo|migliore/i.test((e.id || '') + ' ' + (e.className || '')));
  const numeric = labelled.find((e) => /^\s*\d+\s*$/.test(e.textContent)) || labelled.find((e) => /\d/.test(e.textContent) && e.textContent.length < 40);
  if (numeric) return () => { const m = numeric.textContent.match(/\d+/); return m ? +m[0] : null; };
  return () => {
    for (let i = log.length - 1; i >= 0 && i > log.length - 400; i--)
      if (log[i].kind === 'text' && /score|punt|point/i.test(log[i].text) && /\d/.test(log[i].text) && !/high|best|record/i.test(log[i].text)) return +log[i].text.match(/\d+/)[0];
    return null;
  };
}

function frame(log, from) {
  // Che cosa e' stato disegnato dall'ultima pulizia in poi: celle per colore. Il rettangolo che copre tutto il canvas e' lo sfondo.
  let start = from;
  for (let i = log.length - 1; i >= from; i--) {
    const s = log[i];
    if ((s.kind === 'clear' || s.kind === 'rect') && s.canvas && s.w >= s.canvas.width * .9 && s.h >= s.canvas.height * .9) { start = i + 1; break; }
  }
  const colors = new Map();
  for (let i = start; i < log.length; i++) {
    const s = log[i];
    if (s.kind !== 'rect' && s.kind !== 'arc') continue;
    if (s.canvas && (s.w >= s.canvas.width * .5 || s.h >= s.canvas.height * .5)) continue; // bordi e pannelli
    if (s.w < 3 || s.h < 3) continue; // occhi e dettagli
    const key = `${Math.round(s.x + s.w / 2)},${Math.round(s.y + s.h / 2)}`;
    if (!colors.has(s.color)) colors.set(s.color, new Map());
    colors.get(s.color).set(key, { x: s.x + s.w / 2, y: s.y + s.h / 2, size: Math.max(s.w, s.h), kind: s.kind });
  }
  return colors;
}

function press(window, dir, style) {
  const [key, code, letter] = KEYS[dir];
  const k = style === 'wasd' ? letter : key;
  for (const type of ['keydown', 'keyup']) {
    const ev = new window.KeyboardEvent(type, { key: k, code: style === 'wasd' ? 'Key' + letter.toUpperCase() : key, bubbles: true, cancelable: true });
    const kc = style === 'wasd' ? letter.toUpperCase().charCodeAt(0) : code;
    for (const p of ['keyCode', 'which']) Object.defineProperty(ev, p, { get: () => kc });
    (window.document.activeElement || window.document.body || window.document).dispatchEvent(ev);
  }
}

export async function check(text, options = {}) {
  const out = { html_found: false, js_syntax_ok: false, runs: false, state_from: null, state_names: null, apples_eaten: 0, score_increases: null, snake_grows: null, body_follows: null, drawn_grows: null,
    food_moves: null, growth: [], runtime_errors: [], notes: [], verdict: 'fail' };
  const html = /<html|<!doctype html/i.test(text) && !/```/.test(text) ? text : extract(text);
  if (!html) { out.notes.push('nessuna pagina HTML nella risposta'); return out; }
  out.html_found = true;
  const syn = syntax(html);
  out.js_syntax_ok = syn.errors.length === 0 && syn.scripts > 0;
  if (syn.errors.length) out.runtime_errors.push(...syn.errors.map((e) => 'sintassi: ' + e));
  if (!syn.scripts) { out.notes.push(syn.modules ? 'script di tipo module: la prova non li esegue' : 'nessuno script nella pagina'); out.verdict = syn.modules ? 'non_verificabile' : 'fail'; return out; }
  if (!out.js_syntax_ok) return out;

  const log = [];
  const vc = new VirtualConsole();
  vc.on('jsdomError', (e) => out.runtime_errors.push(String(e && (e.detail && e.detail.message || e.message) || e).slice(0, 300)));
  let clock;
  const dom = new JSDOM(html, { runScripts: 'dangerously', pretendToBeVisual: true, virtualConsole: vc, url: 'http://localhost/',
    beforeParse(window) {
      clock = makeClock(window);
      makeCanvas(window, log);
      window.alert = () => {}; window.confirm = () => true; window.prompt = () => null;
      window.AudioContext = window.webkitAudioContext = class { createOscillator() { return { connect() {}, start() {}, stop() {}, frequency: { value: 0, setValueAtTime() {} }, type: '' }; } createGain() { return { connect() {}, gain: { value: 0, setValueAtTime() {}, exponentialRampToValueAtTime() {}, linearRampToValueAtTime() {} } }; } get destination() { return {}; } get currentTime() { return 0; } close() {} resume() { return Promise.resolve(); } };
      window.matchMedia = window.matchMedia || (() => ({ matches: false, addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {} }));
      let seed = options.seed || 12345; // sempre le stesse mele: la prova si puo' ripetere
      window.Math.random = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
    } });
  const window = dom.window;
  await new Promise((r) => setTimeout(r, 30)); // l'evento load di jsdom
  clock.advance(50);

  const grid = gridOf(window, html);
  let vars = variables(window, names(html), grid);
  const scoreShown = shownNumber(window, log);
  let swap = false; // alcune pagine scrivono le caselle come [riga, colonna]: lo si vede da che cosa fanno le frecce
  const turned = (c) => (swap && !vars.flat && c ? { ...c, x: c.y, y: c.x } : c);
  const viaPage = () => {
    // Le celle della pagina che portano una classe da serpente o da mela.
    if (!grid) return { snake: [], food: null };
    const snake = [], foods = [], at = (i) => ({ x: i % grid.cols, y: Math.floor(i / grid.cols) });
    [...grid.el.children].forEach((e, i) => {
      const c = typeof e.className === 'string' ? e.className : '';
      if (/snake|serp|body|corpo|head|testa|coda|tail/i.test(c)) snake.push(at(i));
      else if (/food|apple|mela|cibo|fruit|frutt/i.test(c)) foods.push(at(i));
    });
    return { snake, food: foods[0] || null };
  };
  const viaCanvas = () => {
    // Il serpente e' il colore con piu' celle che cambia da un passo all'altro; la mela e' un colore con una cella sola.
    const colors = frame(log, 0);
    let snake = null, food = null;
    for (const [color, cells] of colors) {
      if (cells.size === 1 && (!food || [...cells.values()][0].kind === 'arc')) { if (!snake || color !== snake.color) food = { color, cells }; }
    }
    for (const [color, cells] of colors) if ((!food || color !== food.color) && (!snake || cells.size > snake.cells.size)) snake = { color, cells };
    if (snake && food && snake.color === food.color) food = null;
    return { snake: snake ? [...snake.cells.values()] : [], food: food ? [...food.cells.values()][0] : null, colors: colors.size };
  };
  const state = () => {
    if (vars.snake && vars.food) { const s = vars.snake().map(turned), f = turned(vars.food()); if (s.length && f) return { snake: s, food: f, score: vars.score ? vars.score() : scoreShown(), from: 'variabili' }; }
    const p = viaPage();
    if (p.snake.length && p.food) return { snake: p.snake, food: p.food, score: (vars.score && Number.isFinite(vars.score())) ? vars.score() : scoreShown(), from: 'pagina' };
    const c = viaCanvas();
    return { snake: c.snake, food: c.food, score: (vars.score && Number.isFinite(vars.score())) ? vars.score() : scoreShown(), from: 'canvas' };
  };
  const headOf = (s) => (s.from === 'variabili' ? s.snake[0] : null);

  // Avvio: se nulla si muove, prova i pulsanti e i tasti con cui di solito si comincia.
  const moving = () => { // a piccoli passi: un serpente lasciato andare dritto arriva al muro in un secondo
    const before = JSON.stringify(state().snake);
    for (let i = 0; i < 150; i++) { clock.advance(10); if (JSON.stringify(state().snake) !== before) return true; }
    return false;
  };
  const starters = [() => {}, () => { for (const b of window.document.querySelectorAll('button, [onclick], .btn, input[type=button]')) if (/start|inizia|avvia|gioca|play|nuova|comincia|restart|riprova|ricomincia/i.test(b.textContent + ' ' + (b.id || '') + ' ' + (b.value || ''))) { b.click(); break; } },
    () => press(window, 'right', 'arrows'), () => { const ev = new window.KeyboardEvent('keydown', { key: ' ', code: 'Space', bubbles: true }); Object.defineProperty(ev, 'keyCode', { get: () => 32 }); window.document.body.dispatchEvent(ev); },
    () => { const ev = new window.KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', bubbles: true }); Object.defineProperty(ev, 'keyCode', { get: () => 13 }); window.document.body.dispatchEvent(ev); },
    () => { const c = window.document.querySelector('canvas'); if (c) c.dispatchEvent(new window.MouseEvent('click', { bubbles: true })); }];
  let started = false;
  for (const s of starters) { try { s(); } catch (e) { out.runtime_errors.push(String(e.message)); } if (moving()) { started = true; break; } vars = variables(window, names(html), grid); }
  out.runs = started && clock.errors.length === 0;
  if (!started) {
    out.runtime_errors.push(...clock.errors.slice(0, 5));
    const blind = !state().snake.length && !vars.snake && !log.length; // ne' variabili, ne' celle della pagina, ne' disegni sul canvas
    out.notes.push(blind ? 'la prova non riesce a leggere lo stato del gioco: ne\' variabili, ne\' celle della pagina, ne\' canvas' : 'il gioco non parte: nulla si muove dopo pulsanti e tasti');
    if (blind && !out.runtime_errors.length) out.verdict = 'non_verificabile';
    return out;
  }
  vars = variables(window, names(html), grid);
  let s0 = state();
  out.state_from = s0.from;
  out.state_names = vars.names;
  if (!s0.snake.length || !s0.food) {
    out.runtime_errors.push(...clock.errors.slice(0, 5));
    out.notes.push('stato del gioco non trovato ne\' nelle variabili ne\' sul canvas');
    out.verdict = out.runtime_errors.length ? 'fail' : 'non_verificabile'; // una pagina che lancia errori mentre gira e' un gioco rotto
    return out;
  }

  // Quanto dura un passo e quanto e' lungo: si avanza finche' la testa (o l'insieme delle celle) cambia.
  const key = (s) => JSON.stringify(s.snake.map((c) => [Math.round(c.x), Math.round(c.y)]));
  const tick = () => { const before = key(state()); for (let i = 0; i < 200; i++) { clock.advance(10); if (key(state()) !== before) return true; } return false; };
  let headLast = false; // nelle variabili la testa e' il primo elemento della lista, o l'ultimo: si vede da quale cambia
  const head = (s, prev) => {
    if (s.from === 'variabili') {
      if (prev && prev.snake.length && s.snake.length > 1) {
        const old = new Set(prev.snake.map((c) => `${Math.round(c.x)},${Math.round(c.y)}`));
        const fresh = (c) => !old.has(`${Math.round(c.x)},${Math.round(c.y)}`);
        if (fresh(s.snake[s.snake.length - 1]) && !fresh(s.snake[0])) headLast = true;
        else if (fresh(s.snake[0])) headLast = false;
      }
      return s.snake[headLast ? s.snake.length - 1 : 0];
    }
    if (!prev) return s.snake[s.snake.length - 1];
    const old = new Set(prev.snake.map((c) => `${Math.round(c.x)},${Math.round(c.y)}`));
    return s.snake.find((c) => !old.has(`${Math.round(c.x)},${Math.round(c.y)}`)) || null;
  };
  let prev = state();
  if (!tick()) { out.notes.push('il serpente non si muove'); return out; }
  let cur = state(), h0 = head(prev, null), h1 = head(cur, prev);
  if (cur.from === 'variabili') h0 = prev.snake[headLast ? prev.snake.length - 1 : 0];
  let unit = h1 && h0 ? Math.max(Math.abs(h1.x - h0.x), Math.abs(h1.y - h0.y)) : 0;
  if (!unit && cur.from === 'canvas' && cur.snake.length) unit = cur.snake[0].size || 20;
  if (!unit) unit = 1;
  let heading = h1 && h0 ? (Math.abs(h1.x - h0.x) >= Math.abs(h1.y - h0.y) ? (h1.x > h0.x ? 'right' : 'left') : (h1.y > h0.y ? 'down' : 'up')) : 'right';
  let style = 'arrows', lastHead = h1 || h0, stuck = 0;
  const eaten = [];
  // Il campo in passi: dal canvas (larghezza / lato di una cella disegnata); senza, dai valori piu' grandi visti fin qui.
  const field = () => {
    // un campo fatto di celle della pagina ha bordi certi, anche quando lo stato si legge dalle variabili in coordinate di cella
    if (grid && (vars.flat || state().from === 'pagina' || (state().from === 'variabili' && unit === 1))) return { cols: grid.cols, rows: grid.rows, sure: true };
    const sizes = [];
    for (const cells of frame(log, 0).values()) for (const c of cells.values()) sizes.push(c.size);
    sizes.sort((a, b) => a - b);
    const px = sizes.length ? sizes[sizes.length >> 1] : 0, cv = window.document.querySelector('canvas');
    if (px >= 3 && cv && cv.width) return { cols: Math.round(cv.width / Math.max(px, 1)), rows: Math.round(cv.height / Math.max(px, 1)), sure: true };
    return { cols: seen.x + 1, rows: seen.y + 1, sure: false };
  };
  const seen = { x: 0, y: 0 };
  const note = (c) => { if (c) { seen.x = Math.max(seen.x, Math.round(c.x / unit)); seen.y = Math.max(seen.y, Math.round(c.y / unit)); } };

  let pending = null, steps = 0, missed = 0, obeyed = 0, tries = 0, breaks = 0, chained = 0;
  const ACROSS = { right: 'down', down: 'right', left: 'up', up: 'left' };
  const flip = (c) => (c ? { ...c, x: c.y, y: c.x } : c);
  // Due caselle sono vicine se distano un passo, o se stanno ai due capi del campo (giochi senza muri).
  const near = (a, b, f) => {
    const dx = Math.abs(Math.round((a.x - b.x) / unit)), dy = Math.abs(Math.round((a.y - b.y) / unit));
    if (dx + dy <= 1) return true;
    const slack = f.sure ? 0 : 1;
    return (dy === 0 && dx >= f.cols - 1 - slack) || (dx === 0 && dy >= f.rows - 1 - slack);
  };
  // Il corpo segue la testa? Lista ordinata: ogni pezzo vicino al successivo. Celle della pagina: un pezzo solo.
  const whole = (st, f) => {
    if (st.from === 'variabili') { for (let i = 1; i < st.snake.length; i++) if (!near(st.snake[i - 1], st.snake[i], f)) return false; return true; }
    const left = st.snake.slice(1), reached = [st.snake[0]];
    for (let i = 0; i < reached.length; i++) for (let j = left.length - 1; j >= 0; j--) if (near(reached[i], left[j], f)) reached.push(left.splice(j, 1)[0]);
    return left.length === 0;
  };
  const drawn = () => (grid && cur.from === 'variabili' ? viaPage().snake.length : null);
  const began = clock.time();
  for (let step = 0; step < 900 && eaten.length < 3; step++) {
    const now = state();
    if (!now.food || !now.snake.length) { out.notes.push('stato perso al passo ' + step); break; }
    const hd = head(now, prev) || lastHead;
    if (!hd) break;
    lastHead = hd;
    const dx = Math.round((now.food.x - hd.x) / unit), dy = Math.round((now.food.y - hd.y) / unit);
    const body = new Set(now.snake.map((c) => `${Math.round(c.x / unit)},${Math.round(c.y / unit)}`));
    const wanted = [];
    if (dx > 0) wanted.push('right'); if (dx < 0) wanted.push('left'); if (dy > 0) wanted.push('down'); if (dy < 0) wanted.push('up');
    now.snake.forEach(note); note(now.food);
    const f = field(), px0 = Math.floor(hd.x / unit), py0 = Math.floor(hd.y / unit);
    const inside = (d) => { const x = px0 + STEP[d][0], y = py0 + STEP[d][1]; return x >= 0 && y >= 0 && x < f.cols && y < f.rows; };
    const free = (d) => !body.has(`${Math.round(hd.x / unit) + STEP[d][0]},${Math.round(hd.y / unit) + STEP[d][1]}`) && (inside(d) || !f.sure && wanted.includes(d));
    let go = wanted.find((d) => d !== OPPOSITE[heading] && free(d));
    if (!go) go = ['up', 'down', 'left', 'right'].find((d) => d !== OPPOSITE[heading] && d !== heading && free(d)) || heading;
    const before = { score: now.score, length: now.snake.length, drawn: drawn(), food: now.food, adjacent: Math.abs(dx) + Math.abs(dy) === 1 && STEP[go][0] === dx && STEP[go][1] === dy };
    if (go !== heading) press(window, go, style);
    prev = now;
    if (!tick()) { stuck++; if (stuck > 2) { out.notes.push('il gioco si e\' fermato al passo ' + step + ' (probabile fine partita)'); break; } continue; }
    steps++;
    const after = state();
    const ha = head(after, prev);
    if (ha && lastHead && (Math.round(ha.x - lastHead.x) || Math.round(ha.y - lastHead.y))) { // un passo in cui la testa resta ferma non dice nulla sulla direzione
      const mx = ha.x - lastHead.x, my = ha.y - lastHead.y;
      const moved = Math.abs(mx) >= Math.abs(my) ? (mx > 0 ? 'right' : 'left') : (my > 0 ? 'down' : 'up');
      let turnedNow = false;
      if (go !== heading) {
        if (moved === go) obeyed++;
        else if (!obeyed && tries < 8) {
          // Il tasto non ha fatto cio' che ci si aspettava. Due spiegazioni, provate a turno finche' un tasto obbedisce:
          // le caselle sono scritte [riga, colonna] (allora x e y vanno scambiate), o il gioco vuole WASD invece delle frecce.
          tries++;
          const canTurn = after.from === 'variabili' && !vars.flat;
          if (canTurn) { swap = !swap; turnedNow = true; }
          if (!canTurn || !swap) style = style === 'arrows' ? 'wasd' : 'arrows';
        }
      }
      heading = turnedNow ? ACROSS[moved] : moved;
      if (turnedNow) { prev = { ...prev, snake: prev.snake.map(flip), food: flip(prev.food) }; lastHead = flip(lastHead); [seen.x, seen.y] = [seen.y, seen.x]; }
    }
    const foodMoved = after.food && (Math.round(after.food.x) !== Math.round(before.food.x) || Math.round(after.food.y) !== Math.round(before.food.y));
    // La testa e' arrivata sulla casella della mela e non e' successo nulla: la mela non si puo' mangiare (per esempio non sta sulla griglia).
    if (ha && !foodMoved && Math.round((before.food.x - ha.x) / unit) === 0 && Math.round((before.food.y - ha.y) / unit) === 0 && !(Number.isFinite(after.score) && Number.isFinite(before.score) && after.score > before.score)) missed++;
    // Alcuni giochi allungano il serpente al passo dopo: la lunghezza si giudica un passo piu' tardi, continuando a guidare
    // (un passo alla cieca dopo una mela nell'angolo finirebbe contro il muro per colpa della prova).
    // Dopo la prima mela: il serpente e' ancora un pezzo solo? (non si giudica dal canvas, dove si vedono solo i colori)
    if ((eaten.length || pending) && after.from !== 'canvas' && after.snake.length > 1) { chained++; if (!whole(after, f)) breaks++; }
    if (pending) {
      pending.length_after = Math.max(pending.length_after, after.snake.length);
      if (pending.drawn_before !== null) pending.drawn_after = drawn(); // un passo dopo, a disegno assestato
      if (Number.isFinite(after.score)) pending.score_after = Number.isFinite(pending.score_after) ? Math.max(pending.score_after, after.score) : after.score;
      eaten.push(pending);
      pending = null;
    }
    if (before.adjacent && (foodMoved || (Number.isFinite(after.score) && Number.isFinite(before.score) && after.score > before.score)))
      pending = { score_before: before.score, score_after: after.score, length_before: before.length, length_after: after.snake.length, food_moved: !!foodMoved, drawn_before: before.drawn, drawn_after: before.drawn === null ? null : drawn() };
    if (clock.errors.length > 5) break;
    if (missed >= 4 && !eaten.length && !pending) break;
  }
  if (pending) eaten.push(pending);
  const pace = steps ? steps / Math.max(1, clock.time() - began) : 0; // passi per millisecondo, con un ciclo solo
  out.runtime_errors.push(...clock.errors.slice(0, 5));
  out.apples_eaten = eaten.length;
  out.growth = eaten;
  if (!eaten.length && missed >= 4) { out.notes.push(`il serpente e' arrivato ${missed} volte sulla casella della mela senza mangiarla`); out.verdict = 'fail'; return out; }
  if (!eaten.length) { out.notes.push('la prova non e\' riuscita a far mangiare una mela: tasti non riconosciuti o stato letto male'); out.verdict = out.runtime_errors.length ? 'fail' : 'non_verificabile'; return out; }
  const scored = eaten.filter((e) => Number.isFinite(e.score_before) && Number.isFinite(e.score_after));
  out.score_increases = scored.length ? scored.every((e) => e.score_after > e.score_before) : null;
  out.snake_grows = eaten.every((e) => e.length_after > e.length_before);
  out.food_moves = eaten.every((e) => e.food_moved);
  // Il corpo deve seguire la testa: un serpente che lascia pezzi fermi dietro di se' cresce nei numeri ma non e' un serpente.
  out.body_follows = chained >= 3 ? breaks * 2 <= chained : null;
  if (out.body_follows === false) out.notes.push(`il corpo non segue la testa: serpente spezzato in ${breaks} passi su ${chained} dopo la prima mela`);
  // Dove il campo e' fatto di celle della pagina, deve crescere anche il serpente disegnato, non solo la lista nelle variabili.
  const shown = eaten.filter((e) => Number.isFinite(e.drawn_before) && Number.isFinite(e.drawn_after) && (e.drawn_before > 0 || e.drawn_after > 0));
  out.drawn_grows = shown.length ? shown.every((e) => e.drawn_after > e.drawn_before) : null;
  if (out.drawn_grows === false) out.notes.push('la lista del serpente si allunga ma il serpente disegnato sulla pagina no');
  if (swap) out.notes.push('caselle scritte come [riga, colonna]: la prova ha scambiato x e y');
  if (out.score_increases === null) out.notes.push('punteggio non trovato: da controllare a mano');

  // Ripartenza: premere di nuovo il pulsante d'avvio non deve far andare il gioco al doppio della velocita'.
  const button = [...window.document.querySelectorAll('button, [onclick], .btn')].find((b) => /start|inizia|avvia|gioca|play|nuova|restart|riprova|ricomincia/i.test(b.textContent + ' ' + (b.id || '')));
  if (button) {
    // La strada fatta dalla testa in 300 ms dopo due clic sul pulsante d'avvio, contro il ritmo misurato mentre si giocava.
    const travel = () => {
      if (state().from !== 'variabili') return null;
      let at = state().snake[0], far = 0;
      for (let i = 0; i < 60; i++) { clock.advance(5); const h = state().snake[0]; if (!h) return null; far += (Math.abs(h.x - at.x) + Math.abs(h.y - at.y)) / unit; at = h; }
      return far;
    };
    try {
      button.click(); // ora il gioco e' di certo in corso
      button.click();
      const far = travel();
      out.restart_doubles_speed = far !== null && pace > 0 ? far / 300 >= 1.6 * pace : null;
      if (out.restart_doubles_speed) out.notes.push('premendo di nuovo il pulsante d\'avvio a gioco in corso partono piu\' cicli insieme');
    } catch (e) { out.notes.push('ripartenza non provata: ' + String(e.message).slice(0, 80)); }
  }
  const ok = out.js_syntax_ok && out.runs && out.runtime_errors.length === 0 && out.apples_eaten >= 2 && out.snake_grows && out.score_increases === true && out.body_follows !== false && out.drawn_grows !== false;
  out.verdict = ok ? 'pass' : (out.score_increases === null && out.snake_grows ? 'non_verificabile' : 'fail');
  window.close();
  return out;
}

if (process.argv[1] && import.meta.url === new URL('file://' + fs.realpathSync(process.argv[1])).href) {
  const file = process.argv[2];
  if (!file) { console.error('uso: node snake_check.mjs RISPOSTA.txt|PAGINA.html'); process.exit(2); }
  const r = await check(fs.readFileSync(file, 'utf8'));
  console.log(JSON.stringify(r, null, 1));
  process.exit(r.verdict === 'pass' ? 0 : 1);
}
