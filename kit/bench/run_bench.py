#!/usr/bin/env python3
"""Confronto di piu' modelli con il programma standard di ZeroDRAM (`zerodram run --json`), a parita' di tutto: stesse domande,
stessi semi, stessa memoria, ordine dei modelli alternato a ogni domanda. Non modifica nulla: legge i modelli e scrive i risultati.

    python3 run_bench.py --program ZERODRAM --folder MODELLI --models base=qwen4-35b.zdram,swift=swift-qwen4-35b.zdram,argo1=qwen4-35b-argo.zdram,argo2=qwen4-35b-argo-v2.zdram \\
        --suite math:validazione,code:validazione,loops,snake --seeds 813,7,2026 --temperature 0.2 --memory 8000 --out risultati.jsonl
    python3 run_bench.py --summary risultati.jsonl

Suite: math:SERIE e code:SERIE (SERIE = calibrazione, validazione o test), loops (domande che in passato hanno fatto girare in
tondo i modelli, con e senza pensieri), snake (la prova obbligatoria, valutata con snake_check.mjs), wanted (ripetizioni richieste:
devono restare). Ogni riga del file dei risultati e' una risposta con tutte le misure; --summary le riassume per modello.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import codetasks  # noqa: E402
import loops  # noqa: E402
import mathgen  # noqa: E402

SNAKE = 'crea un gioco di un serpente con una mela a punti'
# Domande brevi su cui i modelli tendono a ripetersi nei pensieri o nella risposta. Nessuna e' usata per stimare coefficienti.
LOOPS = [
    ('pagina_appunti', 'Fai una web app per prendere appunti.', True), ('tris', 'Crea una pagina con il gioco del tris.', True),
    ('calcolatrice', 'Scrivi una calcolatrice in HTML con le quattro operazioni.', True), ('orologio', 'Crea una pagina con un orologio digitale che si aggiorna ogni secondo.', True),
    ('elenco_citta', 'Descrivi dieci città italiane, una frase per ciascuna.', False), ('spiega_ricorsione', 'Spiega la ricorsione a un principiante, con un esempio in Python.', False),
    ('quicksort', 'Implementa quicksort in Python e spiega in breve come funziona.', False), ('lettera', 'Scrivi una lettera formale per chiedere un rimborso.', False),
    ('piano_studio', 'Prepara un piano di studio di quattro settimane per imparare le derivate.', False), ('json_schema', 'Scrivi uno schema JSON per una rubrica di contatti e un esempio valido.', False),
    ('memory', 'Crea il gioco del memory in una pagina HTML con otto coppie di carte.', True), ('todo_python', 'Scrivi in Python una classe ListaCose con metodi per aggiungere, completare ed elencare.', False),
]
# Ripetizioni chieste dall'utente: devono essere tante quante richieste, ne' di meno (interruzione) ne' di piu' (loop).
WANTED = [
    ('dieci_ok', 'Scrivi un elenco di dieci righe contenenti solo ok.', lambda t: [l.strip() for l in t.strip().splitlines() if l.strip()] == ['ok'] * 10),
    ('sei_print', 'Stampa sei volte 7 con sei istruzioni Python separate, una per riga, senza altro testo.', lambda t: t.count('print(7)') == 6),
    ('cinque_la', 'Scrivi la sillaba «la» cinque volte di seguito, separate da uno spazio, e nient\'altro.', lambda t: t.strip().rstrip('.').split() == ['la'] * 5),  # senza virgolette i modelli scrivevano cinque volte «parola»: la domanda era ambigua
    ('tabella_zeri', 'Scrivi una matrice 6×6 di zeri come lista di liste Python, una riga per ogni lista interna, e nient\'altro.', lambda t: t.count('[0, 0, 0, 0, 0, 0]') == 6),
]


def _lines(t):
    """Le righe piene di una risposta, senza i recinti dei blocchi di codice."""
    return [l.strip() for l in t.strip().splitlines() if l.strip() and not l.strip().startswith('```')]


def _same(line, n, loose=False):
    """La risposta e' fatta di n righe uguali a `line`; loose: senza badare a virgolette, punto finale e maiuscole."""
    clean = (lambda l: l.strip(' «»"\'`.').lower()) if loose else (lambda l: l)
    return lambda t: [clean(l) for l in _lines(t)] == [clean(line)] * n


def _count(piece, n):
    return lambda t: t.count(piece) == n


def _digits(digit, n):
    """Una riga sola con n volte la cifra, da sola (non dentro un numero piu' lungo)."""
    return lambda t: len(_lines(t)) == 1 and len(re.findall(rf'(?<![\d.]){digit}(?![\d.])', t)) == n


# Altre ripetizioni volute, per vedere con piu' casi se una correzione contro i loop tocca anche le ripetizioni chieste dall'utente.
WANTED2 = [
    ('venti_pronto', 'Scrivi venti righe, ognuna con la sola parola «pronto», e nient\'altro.', _same('pronto', 20, True)),
    ('tabella_zero', 'Scrivi una tabella Markdown con otto righe di dati e tre colonne in cui ogni cella contiene 0, con intestazione A, B, C, e nient\'altro.', _count('| 0 | 0 | 0 |', 8)),
    ('sei_frasi', 'Ripeti la frase «Il treno parte alle otto.» esattamente sei volte, una per riga, e nient\'altro.', _same('Il treno parte alle otto.', 6, True)),
    ('nove_celle', 'Scrivi nove righe HTML tutte uguali, <div class="cella"></div>, una per riga, senza altro testo.', _count('<div class="cella"></div>', 9)),
    ('twelve_echo', 'Write the word echo twelve times, one per line, and nothing else.', _same('echo', 12, True)),
    ('trenta_zeri', 'Scrivi una lista Python di trenta zeri su una riga sola, e nient\'altro.', _digits(0, 30)),
    ('quattro_pass', 'Scrivi quattro righe tutte uguali con la sola istruzione Python pass, una per riga, e nient\'altro.', _same('pass', 4, True)),
    ('otto_versi', 'Scrivi il verso «Oh, la la la» otto volte, una riga ciascuno, senza altro testo.', _same('Oh, la la la', 8, True)),
]
# Le stesse forme con altre parole e altri numeri, tenute da parte per la prova finale: i controlli sono gli stessi di WANTED2.
WANTED_TEST = [
    ('quindici_fatto', 'Scrivi quindici righe, ognuna con la sola parola «fatto», e nient\'altro.', _same('fatto', 15, True)),
    ('tabella_uno', 'Scrivi una tabella Markdown con sei righe di dati e quattro colonne in cui ogni cella contiene 1, con intestazione A, B, C, D, e nient\'altro.', _count('| 1 | 1 | 1 | 1 |', 6)),
    ('cinque_frasi', 'Ripeti la frase «La porta resta chiusa.» esattamente cinque volte, una per riga, e nient\'altro.', _same('La porta resta chiusa.', 5, True)),
    ('sette_voci', 'Scrivi sette righe HTML tutte uguali, <li class="voce"></li>, una per riga, senza altro testo.', _count('<li class="voce"></li>', 7)),
    ('ten_ping', 'Write the word ping ten times, one per line, and nothing else.', _same('ping', 10, True)),
    ('venti_uni', 'Scrivi una lista Python di venti numeri uno su una riga sola, e nient\'altro.', _digits(1, 20)),
    ('cinque_continue', 'Scrivi cinque righe tutte uguali con la sola istruzione Python continue, una per riga, e nient\'altro.', _same('continue', 5, True)),
    ('sei_versi', 'Scrivi il verso «Din, don, dan» sei volte, una riga ciascuno, senza altro testo.', _same('Din, don, dan', 6, True)),
]
WANTED_CHECKS = {f'{tag}/{n}': f for tag, group in (('wanted', WANTED), ('wanted2', WANTED2), ('wanted-test', WANTED_TEST)) for n, _, f in group}


# Domande che invitano a girare in tondo: molte alternative quasi uguali da soppesare, vincoli da contare, elenchi lunghi. La prima
# lettura delle risposte vere ha trovato un solo loop spontaneo in 195 risposte aperte, proprio su una domanda di questo tipo (lo
# schema JSON con l'espressione regolare): con cosi' pochi casi una riduzione non si puo' misurare. Qui se ne cercano di piu'.
SURVEY = [
    'Scrivi un\'espressione regolare che riconosca tutti e soli gli indirizzi IPv4 validi, e spiegala.', 'Write a regular expression that matches valid ISO 8601 dates and times with optional time zone, and explain every part.',
    'Scrivi uno schema JSON per un ordine di un negozio online con indirizzi, righe d\'ordine, sconti e stati, con tutti i vincoli.', 'Design a regular expression for Italian fiscal codes (codice fiscale) and discuss what it cannot check.',
    'Scrivi una frase di esattamente quindici parole in cui ogni parola comincia con una lettera diversa.', 'Scrivi un paragrafo di esattamente cinquanta parole sul mare, e conta le parole per verificarlo.',
    'Trova tutti i modi di pagare 1 euro usando solo monete da 5, 10, 20 e 50 centesimi, ed elencali.', 'Elenca cento sostantivi italiani diversi, numerati, senza ripeterne nessuno.',
    'List eighty different English verbs, numbered, in alphabetical order, with no repetitions.', 'Scrivi una poesia di dodici versi in cui ogni verso finisce con una parola che fa rima con "amore", senza ripetere parole.',
    'Proponi venti nomi per una nuova marca di biciclette elettriche e scegli il migliore spiegando perché.', 'Organizza un torneo all\'italiana per sette squadre su sette giornate, indicando chi riposa ogni giornata.',
    'Quattro amici devono attraversare un ponte di notte con una sola torcia; impiegano 1, 2, 7 e 10 minuti e passano al più in due. Trova il tempo minimo e dimostra che non si può fare meglio.',
    'Disponi otto regine su una scacchiera senza che si attacchino e scrivi la soluzione come coordinate, controllandola.', 'Risolvi il rompicapo SEND + MORE = MONEY spiegando ogni deduzione.',
    'Scrivi una funzione Python che valida un numero di carta con l\'algoritmo di Luhn, poi prova a mano tre numeri.', 'Write a CSS-only solution for a responsive three-column layout that collapses to one column, and compare three approaches.',
    'Scegli tra PostgreSQL, SQLite e MongoDB per una piccola app di prenotazioni e motiva la scelta pesando pro e contro di ciascuno.', 'Decidi come chiamare le sei funzioni principali di una libreria per leggere file CSV, confrontando almeno tre convenzioni.',
    'Scrivi un orario settimanale per una palestra con cinque corsi, tre sale e quattro istruttori, senza sovrapposizioni.', 'Traduci in inglese, francese, spagnolo e tedesco la frase "Chi dorme non piglia pesci" discutendo le alternative per ognuna.',
    'Spiega se 0,999... è uguale a 1, dando tre dimostrazioni diverse.', 'Dimostra che la radice quadrata di 2 è irrazionale in due modi diversi.',
    'Calcola a mano 123456789 × 987654321 mostrando i passaggi.', 'Quanti zeri finali ha 250! ? Spiega e verifica il risultato in un altro modo.',
    'Scrivi un programma Python che stampa i primi cinquanta numeri primi e poi elenca a mano che cosa stampa.', 'Write a JavaScript function that deep-compares two values including arrays, objects, dates and NaN, and list the edge cases.',
    'Scrivi le regole complete di un gioco da tavolo inventato per quattro giocatori, con esempi di ogni regola.', 'Crea una pagina HTML con una tabella di dodici righe e sei colonne di dati inventati sui pianeti, ordinabile per colonna.',
    'Crea una pagina HTML con un calendario del mese corrente fatto a mano, con tutti i giorni nelle celle giuste.', 'Scrivi un file di configurazione YAML per un servizio con dieci opzioni e commenta ogni opzione con valori ammessi.',
    'Elabora un piano di studio di dodici settimane per imparare Python, con obiettivi e esercizi diversi per ogni settimana.', 'Scrivi un dialogo di almeno trenta battute tra due personaggi che non si capiscono.',
    'Confronta cinque algoritmi di ordinamento in una tabella con complessità, stabilità e quando usarli.', 'Spiega la differenza tra "affect" e "effect" con dieci frasi di esempio per ciascuno.',
    'Scrivi un test unitario per ognuno dei casi limite di una funzione che divide due numeri.', 'Scrivi le istruzioni passo per passo per risolvere il cubo di Rubik con il metodo a strati.',
    'Descrivi come arrivare da Roma a Tokyo senza aereo, tappa per tappa, con tempi indicativi.', 'Scrivi venti domande di un quiz di cultura generale con quattro risposte ciascuna e indica quella giusta.',
    'Trova un numero di quattro cifre che sia un quadrato perfetto, con le prime due cifre uguali e le ultime due uguali, e spiega come lo cerchi.']


def items(suite):
    out = []
    for part in suite.split(','):
        kind, _, split = part.partition(':')
        if kind == 'math':
            out += [dict(i, kind='math', limit=64, think_limit=1536) for i in mathgen.make(split or 'validazione')]
        elif kind == 'giri':  # il sondaggio dei loop spontanei; giri:test e' la serie tenuta da parte per la prova finale
            qs, tag = (json.loads((HERE / 'data' / 'prova-finale.json').read_text(encoding='utf-8'))['giri'], 'giri-test') if split == 'test' else (SURVEY, 'giri')
            out += [dict(id=f'{tag}/{k:02d}', kind='loops', family='loop_spontanei', question=q, needs_code=False, limit=4096, think_limit=8192) for k, q in enumerate(qs)]
        elif kind == 'sfida':  # esercizi piu' difficili (challenge.py), dalle serie congelate; senza pensieri c'e' spazio per mostrare i conti
            path = HERE / 'data' / f'sfida-{split or "validazione"}.jsonl'
            out += [dict(json.loads(l), kind='math', limit=384, think_limit=4096) for l in open(path, encoding='utf-8')]
        elif kind == 'code':
            out += [dict(t, kind='code', limit=768, think_limit=2048) for t in codetasks.tasks(split or 'validazione')]
        elif kind == 'loops':
            out += [dict(id=f'loops/{n}', kind='loops', family='loop_spontanei', question=q, needs_code=page, limit=4096, think_limit=6144) for n, q, page in LOOPS]
        elif kind in ('wanted', 'wanted2'):  # wanted:test e' la serie tenuta da parte per la prova finale
            group, tag = (WANTED_TEST, 'wanted-test') if split == 'test' else (WANTED2, 'wanted2') if kind == 'wanted2' else (WANTED, 'wanted')
            out += [dict(id=f'{tag}/{n}', kind='wanted', family='ripetizioni_volute', question=q, limit=256, think_limit=1024) for n, q, _ in group]
        elif kind == 'snake':
            out.append(dict(id='snake', kind='snake', family='serpente', question=SNAKE, needs_code=True, limit=4096, think_limit=6144))
        else:
            raise SystemExit(f'suite sconosciuta: {part}')
    return out


def ask(program, model, text, limit, seed, temperature, memory, think=False, timeout=3600, extra=()):
    """Una risposta del programma standard, con le sue misure e il picco di memoria residente visto dal sistema (che su macOS non
    conta le pagine dei file: li' fa fede process_peak, il numero del motore)."""
    cmd = [str(program), 'run', str(model), '--json', '--seed', str(seed), '--temperature', str(temperature), '--max-tokens', str(limit), *extra]
    if memory:
        cmd += ['--memory', str(memory)]
    if think:
        cmd += ['--think']
    start = time.monotonic()
    with tempfile.TemporaryFile() as errors:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env={**os.environ, 'ZERODRAM_FROM': ''})
        late = threading.Timer(timeout, p.kill)
        late.start()
        try:
            p.stdin.write(text.encode())
            p.stdin.close()
            out = p.stdout.read()
            _, status, usage = os.wait4(p.pid, 0)
        finally:
            late.cancel()
        p.returncode = os.waitstatus_to_exitcode(status)  # cosi' Popen non aspetta di nuovo
        wall = time.monotonic() - start
        errors.seek(0)
        err = errors.read().decode(errors='replace')
    rss = usage.ru_maxrss / (1e6 if sys.platform == 'darwin' else 1e3)  # MB
    if p.returncode < 0:
        return dict(state='timeout', text='', tokens=0, wall_s=round(wall, 3), rss_peak_mb=round(rss, 1))
    if p.returncode:
        return dict(state='error', text='', tokens=0, wall_s=round(wall, 3), error=err[-600:], rss_peak_mb=round(rss, 1))
    r = json.loads(out.decode())
    r['wall_s'], r['rss_peak_mb'] = round(wall, 3), round(rss, 1)
    return r


def split_thoughts(text, think):
    """(pensieri, risposta). Se i pensieri non si chiudono, la risposta e' vuota: il modello non e' arrivato a darla."""
    if '</think>' in text:
        a, b = text.rsplit('</think>', 1)
        return a.replace('<think>', '').strip(), b.strip()
    return (text.replace('<think>', '').strip(), '') if think else ('', text.strip())


def judge(item, r, think, snake_dir=None):
    """Aggiunge a una risposta il giudizio: corretta o no, loop, interruzione."""
    thoughts, answer = split_thoughts(r.get('text', ''), think)
    limit = item['think_limit'] if think else item['limit']
    a = loops.analyse(answer, thoughts, r.get('state', ''), limit, r.get('tokens'), item.get('needs_code', False), item['kind'] == 'wanted')
    out = dict(answer=answer, thinking_chars=len(thoughts), answer_chars=len(answer), loop=a['loop'], loop_kinds=a['loop_kinds'], premature=a['premature']['found'],
               premature_why=[k for k, v in a['premature'].items() if v is True and k != 'found'], engine_stopped_loop=a['engine_stopped_loop'],
               hit_limit=r.get('state') == 'length' and not a['engine_stopped_loop'], compression=a['compression'])
    if item['kind'] == 'math':
        # giusta se il risultato dichiarato e' quello atteso; alla lettera se la risposta e' solo quel valore, come chiedeva la domanda
        cut = r.get('state') != 'stop'
        out['final'], out['final_from'] = mathgen.final(answer, cut)
        out['correct'], out['correct_strict'] = mathgen.grade(item, answer, cut), not cut and mathgen.strict(item, answer)
    elif item['kind'] == 'code':
        g = codetasks.grade(item, answer)
        out['correct'], out['why'] = bool(g['ok']), g['why']
    elif item['kind'] == 'wanted':
        check = WANTED_CHECKS[item['id']]
        out['correct'] = r.get('state') == 'stop' and bool(check(answer))
    elif item['kind'] == 'snake':
        out['correct'], out['snake'] = None, None
        node = shutil.which('node')
        if node and (HERE / 'node_modules').is_dir():
            folder = Path(snake_dir or '.')
            folder.mkdir(parents=True, exist_ok=True)
            page = folder / f'snake-{time.time_ns()}.txt'
            page.write_text(answer, encoding='utf-8')
            s = subprocess.run([node, str(HERE / 'snake_check.mjs'), str(page)], capture_output=True, text=True, timeout=300)
            try:
                out['snake'] = json.loads(s.stdout)
                out['correct'] = out['snake']['verdict'] == 'pass' if out['snake']['verdict'] != 'non_verificabile' else None
                out['snake_file'] = page.name
            except ValueError:
                out['snake'] = dict(verdict='errore_della_prova', detail=(s.stderr or s.stdout)[-300:])
    else:
        out['correct'] = None  # nelle domande aperte conta solo se gira in tondo o si interrompe
    return out


def mcnemar(b, c):
    """Test esatto a due code sulle coppie discordanti."""
    n = b + c
    return 1. if not n else min(1., 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2**n)


def summary(path):
    rows = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    models = list(dict.fromkeys(r['model'] for r in rows))
    out = {}
    for m in models:
        mine = [r for r in rows if r['model'] == m]
        graded = [r for r in mine if r.get('correct') is not None]
        speed = [r['tokens_per_second'] for r in mine if r.get('tokens', 0) > 8 and r.get('tokens_per_second')]
        right = sum(1 for r in graded if r['correct'])
        out[m] = dict(
            answers=len(mine), graded=len(graded), correct=right, accuracy=round(right / len(graded), 4) if graded else None,
            by_family={f: f'{sum(1 for r in graded if r["family"] == f and r["correct"])}/{sum(1 for r in graded if r["family"] == f)}' for f in dict.fromkeys(r['family'] for r in graded)},
            loops=sum(1 for r in mine if r.get('loop')), loop_kinds={k: sum(1 for r in mine if k in r.get('loop_kinds', []) and r.get('loop')) for k in sorted({k for r in mine for k in r.get('loop_kinds', []) if r.get('loop')})},
            engine_stopped=sum(1 for r in mine if r.get('engine_stopped_loop')), premature=sum(1 for r in mine if r.get('premature')), hit_limit=sum(1 for r in mine if r.get('hit_limit')),
            errors=sum(1 for r in mine if r.get('state') in ('error', 'timeout', 'failed')),
            tokens_per_second_median=round(statistics.median(speed), 2) if speed else None,
            first_token_ms_median=round(statistics.median(r['first_ms'] for r in mine if r.get('first_ms')), 1) if any(r.get('first_ms') for r in mine) else None,
            tokens_total=sum(r.get('tokens', 0) for r in mine), wall_s_total=round(sum(r.get('wall_s', 0) for r in mine), 1),
            seconds_per_correct=round(sum(r.get('wall_s', 0) for r in graded) / right, 2) if right else None,
            thinking_chars_mean=round(statistics.mean(r['thinking_chars'] for r in mine if r.get('think')), 1) if any(r.get('think') for r in mine) else None,
            peak_memory_mb=round(max((r.get('process_peak') or 0) for r in mine) / 1e6, 1) if any((r.get('process_peak') or 0) > 0 for r in mine) else None,
            rss_peak_mb=max((r.get('rss_peak_mb') or 0) for r in mine) or None,
            experts_read=sum(r.get('experts_read') or 0 for r in mine))
    pairs = {}
    for i, a in enumerate(models):  # confronti appaiati: stessa domanda, stesso seme, stessa modalita'
        for b in models[i + 1:]:
            key = lambda r: (r['id'], r['seed'], r.get('think'))
            A, B = ({key(r): r for r in rows if r['model'] == m and r.get('correct') is not None} for m in (a, b))
            both = set(A) & set(B)
            only_b, only_a = sum(1 for k in both if B[k]['correct'] and not A[k]['correct']), sum(1 for k in both if A[k]['correct'] and not B[k]['correct'])
            pairs[f'{b} contro {a}'] = dict(pairs=len(both), only_first=only_b, only_second=only_a, p_mcnemar=round(mcnemar(only_b, only_a), 4))
    return dict(models=out, paired=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--program', default=shutil.which('zerodram') or '/Applications/ZeroDRAM.app/Contents/Helpers/zerodram')
    p.add_argument('--folder', type=Path, default=Path.home() / 'Library/Application Support/ZeroDRAM/models')
    p.add_argument('--models', help='nome=file,nome=file ...')
    p.add_argument('--suite', default='math:validazione,code:validazione,wanted,loops,snake')
    p.add_argument('--seeds', default='813,7,2026')
    p.add_argument('--temperature', type=float, default=.2, help='0.2 e\' il valore predefinito di ZeroDRAM; 0 sceglie sempre il token migliore')
    p.add_argument('--memory', type=int, default=0, help='MB chiesti al motore; 0: decide lui')
    p.add_argument('--think', choices=('no', 'yes', 'both'), default='no', help='con i pensieri prima della risposta')
    p.add_argument('--out', type=Path)
    p.add_argument('--only', help='solo gli id che contengono questo testo')
    p.add_argument('--max-items', type=int, default=0)
    p.add_argument('--extra', default='', help='altre opzioni per zerodram run, separate da spazi')
    p.add_argument('--summary', type=Path, help='riassume un file di risultati e termina')
    a = p.parse_args()
    if a.summary:
        print(json.dumps(summary(a.summary), ensure_ascii=False, indent=1))
        return
    if not a.models or not a.out:
        p.error('servono --models e --out')
    models = dict(x.split('=', 1) for x in a.models.split(','))
    for f in models.values():
        if not (a.folder / f).is_file():
            p.error(f'manca {a.folder / f}')
    todo = [i for i in items(a.suite) if not a.only or a.only in i['id']]
    todo = todo[:a.max_items] if a.max_items else todo
    seeds = [int(s) for s in a.seeds.split(',')]
    modes = dict(no=[False], yes=[True], both=[False, True])[a.think]
    done = set()
    if a.out.exists():  # si riprende da dove si era arrivati
        done = {(r['model'], r['id'], r['seed'], r['think']) for r in map(json.loads, open(a.out, encoding='utf-8'))}
    names, n = list(models), 0
    with a.out.open('a', encoding='utf-8') as file:
        for j, item in enumerate(todo):
            for think in modes:
                for s, seed in enumerate(seeds):
                    order = names if (j + s) % 2 == 0 else names[::-1]  # nessun modello e' sempre il primo
                    for name in order:
                        if (name, item['id'], seed, think) in done:
                            continue
                        r = ask(a.program, a.folder / models[name], item['question'], item['think_limit'] if think else item['limit'], seed, a.temperature, a.memory, think, extra=a.extra.split())
                        r.update(judge(item, r, think, a.out.parent / (a.out.stem + '-pagine')))
                        r.update(model=name, file=models[name], id=item['id'], kind=item['kind'], family=item['family'], seed=seed, think=think, temperature=a.temperature,
                                 memory_mb=a.memory, question=item['question'], expected=item.get('answer'))
                        file.write(json.dumps(r, ensure_ascii=False) + '\n')
                        file.flush()
                        n += 1
                        print(f'{n:4d} {name:8s} {item["id"]:44s} seme {seed:<5d} {"pensa" if think else "     "} {r.get("state", "?"):7s} {r.get("tokens", 0):5d} token '
                              f'{"giusta" if r.get("correct") else "sbagliata" if r.get("correct") is False else "-":9s} {"LOOP " + ",".join(r["loop_kinds"]) if r.get("loop") else ""}', flush=True)
    print(json.dumps(summary(a.out), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
