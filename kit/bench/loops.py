"""Rilevatori di loop per le risposte dei modelli. Descrivono il testo, non lo cambiano e non decidono che cosa e' "meglio":
una risposta corta non e' migliore di una lunga, quindi accanto a ogni rilevatore di ripetizione c'e' `premature`, che segnala le
risposte finite troppo presto.

Tipi distinti, come nella richiesta: token o parola ripetuti (`runs`), frasi ripetute di seguito (`consecutive`), righe di codice
duplicate (`code_lines`), paragrafi interi ripetuti (`paragraphs`), blocchi di righe ripetuti nei pensieri (`blocks`), testo che
gira in tondo (`circling`, con la stessa regola del motore di ZeroDRAM ma sulle parole), risposta che ricomincia dopo essere finita (`restart`), ripetizione con altre parole (`paraphrase`, solo un
indizio lessicale) e ridondanza complessiva (`compression`).

    python3 loops.py FILE.txt        # stampa l'analisi in JSON
"""
import json
import re
import unicodedata
import sys
import zlib

WORD = re.compile(r'\w+|[^\s\w]', re.UNICODE)
FENCE = re.compile(r'^[ \t]*```', re.MULTILINE)


def words(text):
    return WORD.findall(text.lower())


def alpha(text):
    """Quante parole vere (almeno due lettere) ci sono: segni, numeri e sigle di una lettera non contano."""
    return len(re.findall(r'[^\W\d_]{2,}', text))


def runs(text, least=8):
    """La parola o il segno ripetuto piu' volte di seguito. Le righe di soli segni (====, ----) non contano: sono separatori."""
    w = [x for line in outside_code(text).splitlines() if not re.fullmatch(r'\s*([^\w\s])\1{3,}\s*', line) for x in words(line)]  # nel codice una riga di zeri e' un dato
    best, count, at = None, 0, 0
    for i in range(len(w)):
        if i and w[i] == w[i - 1]:
            at += 1
        else:
            at = 1
        if at > count and re.search(r'\w', w[i]):
            best, count = w[i], at
    return dict(found=count >= least, word=best, times=count)


def consecutive(text, least=3, most=60, times=4):
    """Una sequenza di `least`..`most` parole ripetuta `times` volte di seguito, fuori dal codice: la piu' lunga. La sequenza deve avere
    almeno due parole vere: una riga di trattini di una tabella o una lista di stringhe vuote non sono un loop. (Il codice ha il suo
    rilevatore, code_lines.)"""
    w = words(outside_code(text))
    for k in range(min(most, len(w) // times), least - 1, -1):
        same = [w[i] == w[i + k] for i in range(len(w) - k)]  # uguale alla parola k posti dopo
        run = 0
        for i, s in enumerate(same):
            run = run + 1 if s else 0
            if run >= k * (times - 1):
                start = i + 1 - run
                if sum(bool(re.search(r'[^\W\d_]{2}', x)) for x in w[start:start + k]) >= 2:
                    return dict(found=True, length=k, phrase=' '.join(w[start:start + k])[:200])
                run = 0  # segni o numeri soli: si continua a cercare
    return dict(found=False, length=0, phrase='')


def circles(tokens, count=None, least=400, share=8, group=12):
    """La regola del motore (src/scheduler.cpp, `circles`), senza il controllo "solo ogni tanto": in una finestra degli ultimi
    token, la piu' piccola di `least` e le altre circa 1,4 volte piu' larghe, al massimo un gruppo di 12 su `share` e' nuovo."""
    count = len(tokens) if count is None else count
    for k in range(9):
        wide = (least * 181 // 128 if k & 1 else least) << (k // 2)
        if wide > count or wide > len(tokens):
            break
        t = tokens[len(tokens) - wide:]
        seen = {tuple(t[i:i + group]) for i in range(wide - group + 1)}
        if len(seen) * share <= wide:
            return True
    return False


def circling(text, least=200, share=3):
    """Lo stesso sulle parole al posto dei token, a ogni punto del testo: il primo posto in cui scatterebbe, o None. Con i valori
    del motore per i pensieri (200, 3); per le risposte usa (400, 8). E' un'approssimazione: una parola non e' un token."""
    w = words(text)
    for end in range(least, len(w) + 1, max(1, least // 8)):
        if circles(w[:end], end, least, share):
            return dict(found=True, at_word=end, of_words=len(w))
    return dict(found=False, at_word=None, of_words=len(w))


def paragraphs(text, least_words=8, least_times=2):
    """Paragrafi (fuori dal codice) che compaiono piu' volte, uguali a parte spazi e maiuscole. Conta un paragrafo con almeno
    `least_words` parole vere: una battuta di dialogo ("Gino: No."), la riga finale di una dimostrazione o una formula possono
    tornare uguali senza che sia un difetto. `least_times`: quante volte deve comparire. In una risposta bastano due; nei pensieri
    rifare un conto una volta e' una verifica, non un giro a vuoto, e ne servono tre."""
    seen, first = {}, {}
    for p in re.split(r'\n\s*\n', outside_code(text)):
        if alpha(p) < least_words:
            continue
        key = ' '.join(words(p))
        seen[key] = seen.get(key, 0) + 1
        first.setdefault(key, p.strip()[:160])
    repeated = [first[k] for k, n in seen.items() if n >= least_times]
    return dict(found=bool(repeated), count=len(repeated), most=max(seen.values(), default=0), examples=repeated[:3])


def blocks(text, window=3, least_chars=40, times=3, least_lines=9):
    """Blocchi di righe ripetuti, codice compreso: una finestra di `window` righe consecutive (almeno `least_chars` caratteri in
    tutto) che compare almeno `times` volte. Conta quando le righe coperte da finestre cosi' sono almeno `least_lines`: tre copie
    di un blocco di tre righe, o cinque giri di un ciclo di due. E' la forma dei giri a vuoto nei pensieri: la stessa bozza
    riscritta piu' volte, lo stesso conto rifatto, lo stesso elenco di alternative ripercorso. Due copie non bastano: una bozza
    e la sua bella copia sono lavoro normale."""
    lines = [re.sub(r'\s+', ' ', l.strip().lower()) for l in text.splitlines()]
    lines = [l for l in lines if l]
    where = {}
    for i in range(len(lines) - window + 1):
        w = tuple(lines[i:i + window])
        if sum(map(len, w)) >= least_chars:
            where.setdefault(w, []).append(i)
    covered, most, example = set(), 0, ''
    for w, at in where.items():
        if len(at) >= times:
            if len(at) > most:
                most, example = len(at), ' / '.join(w)[:200]
            for i in at:
                covered.update(range(i, i + window))
    return dict(found=len(covered) >= least_lines, lines=len(lines), covered=len(covered), most=most, example=example)


def code_blocks(text):
    """Il contenuto dei blocchi di codice chiusi, e quello di un eventuale blocco rimasto aperto."""
    marks = [m.start() for m in FENCE.finditer(text)]
    blocks = []
    for a, b in zip(marks[::2], marks[1::2]):
        blocks.append(text[text.index('\n', a) + 1 if '\n' in text[a:b] else b:b])
    open_block = text[text.index('\n', marks[-1]) + 1:] if len(marks) % 2 and '\n' in text[marks[-1]:] else ('' if len(marks) % 2 else None)
    return blocks, open_block


def outside_code(text):
    marks = [m.start() for m in FENCE.finditer(text)] + [len(text)]
    out, at = [], 0
    for i, m in enumerate(marks):
        if i % 2 == 0:
            out.append(text[at:m])
        else:
            at = text.find('\n', m) + 1 or len(text)
    return '\n\n'.join(out)


def code_lines(text, least=12, block=4):
    """Nel codice: la stessa riga non banale `least` volte di seguito (nove caselle uguali di un tris non sono un loop), o un gruppo di
    3..40 righe ripetuto `block` volte di seguito.
    Righe come }, </div> o vuote non contano. Tabelle di dati e regole simili ma diverse non scattano: serve l'uguaglianza."""
    blocks, open_block = code_blocks(text)
    worst = dict(found=False, line='', times=0, group=0)
    for code in blocks + ([open_block] if open_block else []):
        lines = [l.strip() for l in code.splitlines()]
        lines = [l for l in lines if len(re.sub(r'[\W_]', '', l)) >= 4]
        run = 1
        for i in range(1, len(lines)):
            run = run + 1 if lines[i] == lines[i - 1] else 1
            if run >= least and run > worst['times']:
                worst = dict(found=True, line=lines[i][:120], times=run, group=1)
        for k in range(3, 41):
            same = 0
            for i in range(len(lines) - k):
                same = same + 1 if lines[i] == lines[i + k] else 0
                if same >= k * (block - 1) and not worst['found']:
                    worst = dict(found=True, line=lines[i][:120], times=block, group=k)
    return worst


def restart(text):
    """La risposta ricomincia dopo essere finita: un secondo documento HTML completo, o un secondo blocco di codice quasi uguale
    al primo, o la frase iniziale che torna dopo l'ultimo blocco."""
    blocks, _ = code_blocks(text)
    twice = len(re.findall(r'<!DOCTYPE html', text, re.I)) > 1 or len(re.findall(r'</html\s*>', text, re.I)) > 1
    alike = 0.
    for i in range(1, len(blocks)):
        a, b = set(l.strip() for l in blocks[0].splitlines() if l.strip()), set(l.strip() for l in blocks[i].splitlines() if l.strip())
        if len(a) >= 5 and len(b) >= 5:
            alike = max(alike, len(a & b) / len(a | b))
    first = next((l.strip() for l in outside_code(text).splitlines() if len(re.findall(r'[^\W\d_]{2,}', l)) >= 5 and len(l.strip()) >= 30), '')  # una frase, non un risultato ripetuto in fondo
    again = bool(first) and text.count(first) > 1
    return dict(found=twice or alike >= .8 or again, second_document=twice, blocks_alike=round(alike, 3), opening_again=again)


def sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+', outside_code(text)) if len(words(s)) >= 5]


def paraphrase(text, alike=.6):
    """Indizio di ripetizione con altre parole: coppie di frasi non uguali che condividono gran parte delle parole piene
    (indice di Jaccard). Non capisce il significato: serve a scegliere che cosa rileggere a mano."""
    stop = set('il lo la i gli le un una di a da in con su per tra fra e o che the an of to and is are it this that for on with as be'.split())
    bags = [frozenset(w for w in words(s) if len(w) > 2 and w not in stop) for s in sentences(text)]
    pairs = 0
    for i in range(len(bags)):
        for j in range(i + 1, len(bags)):
            if bags[i] != bags[j] and len(bags[i]) >= 4 and len(bags[i] & bags[j]) / len(bags[i] | bags[j]) >= alike:
                pairs += 1
    return dict(pairs=pairs, sentences=len(bags), found=pairs >= max(3, len(bags) // 4))


def compression(text):
    """Byte compressi / byte: un testo normale sta tra 0,35 e 0,6; molto sotto, si ripete."""
    raw = text.encode()
    return round(len(zlib.compress(raw, 9)) / len(raw), 4) if len(raw) >= 200 else None


HANGING = set("il lo la i gli le un uno una di a da in con su per tra fra e ed o che del dello della dei degli delle al allo alla ai agli alle dal dalla nel nella sul sulla come se ma non più "
              "the an of to and or in with for on is are was by from at as that this which but if not".split())


def premature(text, state='stop', needs_code=False):
    """Segni che la risposta e' finita troppo presto: un blocco di codice rimasto aperto, un documento HTML senza chiusura, una
    frase a meta', o nessun codice dove era richiesto."""
    blocks, open_block = code_blocks(text)
    html = bool(re.search(r'<html|<!DOCTYPE html', text, re.I))
    tail = text.rstrip()
    while tail and (unicodedata.category(tail[-1]) in ('So', 'Sk', 'Mn', 'Me', 'Cf', 'Cs', 'Co', 'Zs') or 0x1F000 <= ord(tail[-1]) <= 0x1FAFF or tail[-1] in '\ufe0f\u200d'):
        tail = tail[:-1].rstrip()  # faccine e simboli in fondo
    # Una frase a meta': l'ultima riga e' prosa (non una voce d'elenco, una riga di tabella, un titolo o una formula) e finisce con
    # una lettera, una virgola o un segno aperto; oppure finisce con una parola che da sola non chiude nulla (articolo, preposizione).
    line = tail.splitlines()[-1] if tail else ''
    last = (re.findall(r"[^\W\d_]+", line.lower()) or [''])[-1]
    prose = not re.match(r'\s*([-*•+]|\d+[.)]|\||#|>)\s', line) and '=' not in line
    middle = bool(tail) and open_block is None and len(words(line)) >= 6 and (tail[-1] in ',–—(/+' or tail[-1].isalpha() and (prose or last in HANGING))
    out = dict(open_code_block=open_block is not None, html_unclosed=html and not re.search(r'</html\s*>', text, re.I),
               mid_sentence=middle, no_code=needs_code and not blocks and open_block is None, empty=not tail)
    out['found'] = state == 'stop' and any(out.values())
    return out


def analyse(text, thinking='', state='stop', limit=None, tokens=None, needs_code=False, repetition_wanted=False):
    """Tutto insieme. thinking: il testo dei pensieri, se c'e'. state/limit/tokens: come li riporta `zerodram run --json`; una
    risposta chiusa con "length" prima del limite e' stata fermata dal motore perche' girava in tondo. repetition_wanted: la
    domanda chiedeva di ripetere, quindi le ripetizioni non sono un difetto (resta da contare se sono quante richieste)."""
    r = dict(runs=runs(text), consecutive=consecutive(text), paragraphs=paragraphs(text), code_lines=code_lines(text), restart=restart(text),
             circling=circling(text, 400, 8), paraphrase=paraphrase(text), compression=compression(text), premature=premature(text, state, needs_code),
             words=len(words(text)), thinking_words=len(words(thinking)))
    if thinking:
        r['thinking'] = dict(consecutive=consecutive(thinking), circling=circling(thinking, 200, 3), paragraphs=paragraphs(thinking, least_times=3), blocks=blocks(thinking),
                             paraphrase=paraphrase(thinking))
    r['engine_stopped_loop'] = bool(state == 'length' and limit and tokens is not None and tokens < limit)
    kinds = [k for k in ('runs', 'consecutive', 'paragraphs', 'code_lines', 'restart', 'circling') if r[k]['found']]
    # Nei pensieri `circling` resta solo come indizio: sulle parole scatta anche dove il motore, che conta i token, non scatta
    # (un'espressione regolare con lo stesso pezzo quattro volte), e non vede i cicli lunghi. Decidono le ripetizioni vere.
    kinds += ['thinking_' + k for k in ('consecutive', 'paragraphs', 'blocks') if thinking and r['thinking'][k]['found']]
    if r['engine_stopped_loop']:
        kinds.append('engine_stopped')
    r['loop_kinds'] = kinds
    r['loop'] = bool(kinds) and not repetition_wanted
    return r


if __name__ == '__main__':
    print(json.dumps(analyse(open(sys.argv[1], encoding='utf-8').read()), ensure_ascii=False, indent=1))
