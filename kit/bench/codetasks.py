"""Piccoli compiti di programmazione in Python con prove eseguibili: il programma scritto dal modello viene eseguito davvero,
in un processo a parte con limiti di tempo e di memoria. Una serie di validazione (8) e una di test (16), mai mescolate.

    python3 codetasks.py check            # le soluzioni di riferimento passano, quelle sbagliate no
    grade(task, risposta) -> dict(ok, why)
"""
import json
import os
import re
import subprocess
import sys
import tempfile

ASK = ('Scrivi in Python la funzione `{signature}`: {what} Rispondi con un solo blocco di codice che contiene la funzione, '
       'senza esempi d\'uso e senza leggere dati dalla tastiera.')

# nome, firma, descrizione, prove [(argomenti, atteso)], soluzione di riferimento, soluzione sbagliata
TASKS = [
    ('somma_pari', 'somma_pari(numeri)', 'restituisce la somma dei numeri pari di una lista di interi.', [(([1, 2, 3, 4],), 6), (([],), 0), (([-2, 7, 10],), 8), (([1, 3],), 0)],
     'def somma_pari(numeri):\n    return sum(n for n in numeri if n % 2 == 0)', 'def somma_pari(numeri):\n    return sum(numeri)'),
    ('inverti_parole', 'inverti_parole(frase)', 'restituisce la frase con le parole in ordine inverso, separate da uno spazio.', [(('uno due tre',), 'tre due uno'), (('ciao',), 'ciao'), (('  a   b ',), 'b a'), (('',), '')],
     'def inverti_parole(frase):\n    return " ".join(frase.split()[::-1])', 'def inverti_parole(frase):\n    return frase[::-1]'),
    ('conta_vocali', 'conta_vocali(testo)', 'conta le vocali a, e, i, o, u, maiuscole o minuscole, senza contare le lettere accentate.', [(('Ciao Mondo',), 5), (('xyz',), 0), (('AEIOU aeiou',), 10), (('',), 0)],
     'def conta_vocali(testo):\n    return sum(c in "aeiou" for c in testo.lower())', 'def conta_vocali(testo):\n    return sum(c in "aeiou" for c in testo)'),
    ('e_primo', 'e_primo(n)', 'dice se un intero è un numero primo (True o False); i numeri minori di 2 non lo sono.', [((2,), True), ((1,), False), ((91,), False), ((97,), True), ((0,), False), ((-7,), False), ((7919,), True), ((7917,), False)],
     'def e_primo(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True', 'def e_primo(n):\n    return n % 2 == 1'),
    ('fibonacci', 'fibonacci(n)', 'restituisce la lista dei primi n numeri di Fibonacci, a partire da 0 e 1.', [((0,), []), ((1,), [0]), ((2,), [0, 1]), ((8,), [0, 1, 1, 2, 3, 5, 8, 13])],
     'def fibonacci(n):\n    out, a, b = [], 0, 1\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out', 'def fibonacci(n):\n    out, a, b = [], 1, 1\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out'),
    ('palindromo', 'palindromo(testo)', 'dice se un testo è palindromo ignorando spazi, punteggiatura e differenza tra maiuscole e minuscole.', [(('I topi non avevano nipoti',), True), (('Ciao',), False), (('A man, a plan, a canal: Panama',), True), (('',), True)],
     'def palindromo(testo):\n    t = [c.lower() for c in testo if c.isalnum()]\n    return t == t[::-1]', 'def palindromo(testo):\n    return testo == testo[::-1]'),
    ('appiattisci', 'appiattisci(lista)', 'restituisce una lista piatta con tutti gli elementi di una lista annidata a qualunque profondità, nello stesso ordine.', [(([1, [2, [3, 4]], 5],), [1, 2, 3, 4, 5]), (([],), []), (([[], [[]]],), []), (([[1], 2],), [1, 2])],
     'def appiattisci(lista):\n    out = []\n    for x in lista:\n        if isinstance(x, list):\n            out.extend(appiattisci(x))\n        else:\n            out.append(x)\n    return out', 'def appiattisci(lista):\n    return [y for x in lista for y in (x if isinstance(x, list) else [x])]'),
    ('frequenze', 'frequenze(parole)', 'restituisce un dizionario che a ogni parola di una lista associa quante volte compare.', [((['a', 'b', 'a'],), {'a': 2, 'b': 1}), (([],), {}), ((['x'],), {'x': 1})],
     'def frequenze(parole):\n    d = {}\n    for p in parole:\n        d[p] = d.get(p, 0) + 1\n    return d', 'def frequenze(parole):\n    return {p: 1 for p in parole}'),
    # --- da qui in poi: serie di test
    ('mcd', 'mcd(a, b)', 'restituisce il massimo comune divisore di due interi positivi.', [((12, 18), 6), ((7, 13), 1), ((100, 10), 10), ((17, 17), 17)],
     'def mcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a', 'def mcd(a, b):\n    return min(a, b)'),
    ('binario', 'binario(n)', 'restituisce la scrittura in base 2 di un intero non negativo, come stringa senza prefisso.', [((0,), '0'), ((5,), '101'), ((255,), '11111111'), ((1024,), '10000000000')],
     'def binario(n):\n    return bin(n)[2:]', 'def binario(n):\n    return bin(n)'),
    ('romano', 'romano(n)', 'converte un intero tra 1 e 3999 in numero romano.', [((4,), 'IV'), ((9,), 'IX'), ((14,), 'XIV'), ((1994,), 'MCMXCIV'), ((3999,), 'MMMCMXCIX'), ((40,), 'XL')],
     'def romano(n):\n    out = ""\n    for v, s in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):\n        while n >= v:\n            out += s\n            n -= v\n    return out',
     'def romano(n):\n    out = ""\n    for v, s in ((1000, "M"), (500, "D"), (100, "C"), (50, "L"), (10, "X"), (5, "V"), (1, "I")):\n        while n >= v:\n            out += s\n            n -= v\n    return out'),
    ('anagrammi', 'anagrammi(a, b)', 'dice se due parole sono anagrammi l\'una dell\'altra, ignorando maiuscole e spazi.', [(('Roma', 'amor'), True), (('ciao', 'caio'), True), (('abc', 'abd'), False), (('aab', 'abb'), False), (('a b', 'ba'), True)],
     'def anagrammi(a, b):\n    f = lambda s: sorted(s.replace(" ", "").lower())\n    return f(a) == f(b)', 'def anagrammi(a, b):\n    return set(a.lower()) == set(b.lower())'),
    ('trasposta', 'trasposta(matrice)', 'restituisce la trasposta di una matrice data come lista di righe.', [(([[1, 2, 3], [4, 5, 6]],), [[1, 4], [2, 5], [3, 6]]), (([[1]],), [[1]]), (([[1, 2]],), [[1], [2]])],
     'def trasposta(matrice):\n    return [list(r) for r in zip(*matrice)]', 'def trasposta(matrice):\n    return matrice[::-1]'),
    ('secondo_massimo', 'secondo_massimo(numeri)', 'restituisce il secondo valore più grande tra quelli distinti di una lista, o None se non esiste.', [(([3, 1, 4, 4],), 3), (([5],), None), (([2, 2],), None), (([-1, -5, -3],), -3)],
     'def secondo_massimo(numeri):\n    s = sorted(set(numeri))\n    return s[-2] if len(s) > 1 else None', 'def secondo_massimo(numeri):\n    return sorted(numeri)[-2] if len(numeri) > 1 else None'),
    ('senza_doppioni', 'senza_doppioni(lista)', 'restituisce la lista senza elementi ripetuti, mantenendo l\'ordine della prima comparsa.', [(([3, 1, 3, 2, 1],), [3, 1, 2]), (([],), []), ((['b', 'a', 'b'],), ['b', 'a'])],
     'def senza_doppioni(lista):\n    out = []\n    for x in lista:\n        if x not in out:\n            out.append(x)\n    return out', 'def senza_doppioni(lista):\n    return sorted(set(lista))'),
    ('somma_cifre', 'somma_cifre(n)', 'restituisce la somma delle cifre decimali di un intero, ignorando il segno.', [((0,), 0), ((1234,), 10), ((-905,), 14), ((99999,), 45)],
     'def somma_cifre(n):\n    return sum(int(c) for c in str(abs(n)))', 'def somma_cifre(n):\n    return sum(int(c) for c in str(n) if c != "0") if n > 0 else 0'),
    ('bilanciate', 'bilanciate(testo)', 'dice se le parentesi tonde, quadre e graffe di un testo sono aperte e chiuse correttamente.', [(('(a[b]{c})',), True), (('(]',), False), (('((',), False), (('',), True), ((')(',), False), (('{[()]}[]',), True)],
     'def bilanciate(testo):\n    pila, coppie = [], {")": "(", "]": "[", "}": "{"}\n    for c in testo:\n        if c in "([{":\n            pila.append(c)\n        elif c in coppie:\n            if not pila or pila.pop() != coppie[c]:\n                return False\n    return not pila',
     'def bilanciate(testo):\n    return testo.count("(") == testo.count(")") and testo.count("[") == testo.count("]")'),
    ('unisci_intervalli', 'unisci_intervalli(intervalli)', 'riceve una lista di intervalli chiusi [inizio, fine] e restituisce la lista ordinata degli intervalli uniti dove si sovrappongono o si toccano.',
     [(([[1, 3], [2, 6], [8, 10]],), [[1, 6], [8, 10]]), (([],), []), (([[5, 7], [1, 2], [2, 4]],), [[1, 4], [5, 7]]), (([[1, 10], [2, 3]],), [[1, 10]])],
     'def unisci_intervalli(intervalli):\n    out = []\n    for a, b in sorted(intervalli):\n        if out and a <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], b)\n        else:\n            out.append([a, b])\n    return out',
     'def unisci_intervalli(intervalli):\n    return sorted(intervalli)'),
    ('cesare', 'cesare(testo, k)', 'applica il cifrario di Cesare: sposta ogni lettera dell\'alfabeto inglese di k posti in avanti, mantenendo maiuscole e minuscole e lasciando invariati gli altri caratteri.',
     [(('abc', 1), 'bcd'), (('xyz', 3), 'abc'), (('Ciao, Mondo!', 13), 'Pvnb, Zbaqb!'), (('abc', 26), 'abc'), (('b', -1), 'a')],
     'def cesare(testo, k):\n    out = ""\n    for c in testo:\n        if "a" <= c <= "z":\n            out += chr((ord(c) - 97 + k) % 26 + 97)\n        elif "A" <= c <= "Z":\n            out += chr((ord(c) - 65 + k) % 26 + 65)\n        else:\n            out += c\n    return out',
     'def cesare(testo, k):\n    return "".join(chr(ord(c) + k) if c.isalpha() else c for c in testo)'),
    ('mediana', 'mediana(numeri)', 'restituisce la mediana di una lista non vuota di numeri (la media dei due centrali se sono in numero pari).', [(([3, 1, 2],), 2), (([4, 1, 3, 2],), 2.5), (([7],), 7), (([1, 1, 5, 9],), 3)],
     'def mediana(numeri):\n    s, n = sorted(numeri), len(numeri)\n    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2', 'def mediana(numeri):\n    return sorted(numeri)[len(numeri) // 2]'),
    ('primi_fino_a', 'primi_fino_a(n)', 'restituisce la lista ordinata di tutti i numeri primi minori o uguali a n.', [((1,), []), ((2,), [2]), ((20,), [2, 3, 5, 7, 11, 13, 17, 19]), ((30,), [2, 3, 5, 7, 11, 13, 17, 19, 23, 29])],
     'def primi_fino_a(n):\n    return [p for p in range(2, n + 1) if all(p % d for d in range(2, int(p**.5) + 1))]', 'def primi_fino_a(n):\n    return [p for p in range(2, n + 1) if p % 2 or p == 2]'),
    ('comprimi', 'comprimi(testo)', 'comprime le ripetizioni consecutive: ogni carattere è seguito dal numero di volte che si ripete di seguito, per esempio "aaabcc" diventa "a3b1c2".', [(('aaabcc',), 'a3b1c2'), (('',), ''), (('abc',), 'a1b1c1'), (('zzzzzzzzzzzz',), 'z12'), (('aabaa',), 'a2b1a2')],
     'def comprimi(testo):\n    out, i = "", 0\n    while i < len(testo):\n        j = i\n        while j < len(testo) and testo[j] == testo[i]:\n            j += 1\n        out += testo[i] + str(j - i)\n        i = j\n    return out',
     'def comprimi(testo):\n    return "".join(c + str(testo.count(c)) for c in dict.fromkeys(testo))'),
    ('resto_minimo', 'resto_minimo(monete, totale)', 'restituisce il numero minimo di monete, tra i tagli dati e usabili più volte, che sommate danno esattamente il totale, oppure -1 se è impossibile.',
     [(([1, 2, 5], 11), 3), (([2], 3), -1), (([1, 3, 4], 6), 2), (([5, 10], 0), 0), (([186, 419, 83, 408], 6249), 20)],
     'def resto_minimo(monete, totale):\n    best = [0] + [float("inf")] * totale\n    for t in range(1, totale + 1):\n        for m in monete:\n            if m <= t and best[t - m] + 1 < best[t]:\n                best[t] = best[t - m] + 1\n    return best[totale] if best[totale] != float("inf") else -1',
     'def resto_minimo(monete, totale):\n    n = 0\n    for m in sorted(monete, reverse=True):\n        n += totale // m\n        totale %= m\n    return n if totale == 0 else -1'),
    ('parole_piu_lunghe', 'parole_piu_lunghe(frase)', 'restituisce la lista delle parole più lunghe di una frase (tutte quelle con la lunghezza massima), nell\'ordine in cui compaiono; le parole sono separate da spazi.',
     [(('il gatto dorme sul letto',), ['gatto', 'dorme', 'letto']), (('',), []), (('a bb a bb',), ['bb', 'bb']), (('solo',), ['solo'])],
     'def parole_piu_lunghe(frase):\n    w = frase.split()\n    m = max(map(len, w), default=0)\n    return [x for x in w if len(x) == m]', 'def parole_piu_lunghe(frase):\n    w = frase.split()\n    return [max(w, key=len)] if w else []'),
]


def tasks(split=None):
    out = []
    for i, (name, signature, what, tests, good, bad) in enumerate(TASKS):
        s = 'validazione' if i < 8 else 'test'
        if split in (None, s):
            out.append(dict(id=f'codice/{s}/{name}', split=s, family='programmazione', name=name, question=ASK.format(signature=signature, what=what), tests=tests, reference=good, wrong=bad))
    return out


def code_of(answer):
    """Il codice nella risposta: il blocco che definisce la funzione, o tutta la risposta se non ci sono blocchi."""
    blocks = re.findall(r'```[a-zA-Z0-9]*[^\n]*\n(.*?)```', answer, re.S)
    if not blocks:
        return answer if 'def ' in answer else None
    with_def = [b for b in blocks if 'def ' in b]
    return '\n\n'.join(with_def) if with_def else None


DRIVER = r'''
import json, resource, sys
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
source, name, tests = json.load(open(sys.argv[1]))
space = {}
sys.stdin = open('/dev/null')
try:
    exec(compile(source, 'risposta.py', 'exec'), space)
    f = space[name]
except BaseException as e:
    print(json.dumps(dict(ok=False, why='non si carica: ' + repr(e)[:200])))
    sys.exit(0)
for args, want in tests:
    try:
        got = f(*json.loads(json.dumps(args)))
    except BaseException as e:
        print(json.dumps(dict(ok=False, why=f'{name}{tuple(args)!r} lancia {e!r}'[:300])))
        sys.exit(0)
    same = got == want and type(got) == type(want) if isinstance(want, bool) or want is None else got == want
    if not same:
        print(json.dumps(dict(ok=False, why=f'{name}{tuple(args)!r} da\' {got!r}, atteso {want!r}'[:300])))
        sys.exit(0)
print(json.dumps(dict(ok=True, why='')))
'''


def run(source, name, tests, timeout=12):
    """Esegue le prove in un altro processo Python isolato (-I), con 1 GB di memoria e 8 secondi di processore al massimo."""
    with tempfile.TemporaryDirectory() as d:
        job = os.path.join(d, 'job.json')
        json.dump([source, name, tests], open(job, 'w'))
        try:
            p = subprocess.run([sys.executable, '-I', '-c', DRIVER, job], capture_output=True, text=True, timeout=timeout, cwd=d, env={'PATH': os.environ.get('PATH', '')})
        except subprocess.TimeoutExpired:
            return dict(ok=False, why='tempo scaduto')
    line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''
    try:
        return json.loads(line)
    except ValueError:
        return dict(ok=False, why=('uscita inattesa: ' + (p.stderr or p.stdout))[-300:])


def grade(task, answer):
    source = code_of(answer)
    if source is None:
        return dict(ok=False, why='nessun codice nella risposta')
    return run(source, task['name'], task['tests'])


def check():
    for t in tasks():
        good, bad = run(t['reference'], t['name'], t['tests']), run(t['wrong'], t['name'], t['tests'])
        assert good['ok'], (t['id'], good)
        assert not bad['ok'], (t['id'], 'la soluzione sbagliata passa le prove')
        assert grade(t, f'Ecco:\n```python\n{t["reference"]}\n```\nFatto.')['ok']
    loop = run('def f():\n    while True:\n        pass', 'f', [((), 1)])
    assert not loop['ok'], loop
    assert not grade(tasks()[0], 'Non so farlo.')['ok']
    return {s: len(tasks(s)) for s in ('validazione', 'test')}


if __name__ == '__main__':
    if sys.argv[1:] == ['check']:
        print('riferimenti giusti, soluzioni sbagliate respinte, ciclo infinito fermato:', check())
    else:
        sys.exit(__doc__)
