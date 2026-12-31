#!/usr/bin/env python3
"""Esercizi piu' difficili, con risposta verificabile, per misurare il ragionamento dove c'e' ancora margine.

Le prime risposte vere hanno mostrato che con i pensieri accesi Qwen4, Swift e Argo v1 risolvono quasi tutti gli esercizi di
mathgen.py (155 o 156 su 156): li' un miglioramento non si puo' vedere. Qui i conti sono piu' lunghi, i casi da contare piu' tanti e
i vincoli piu' intrecciati. Ogni risposta e' calcolata dal programma e confermata per un'altra via (`check`).

    python3 challenge.py check          ricalcola tutte le risposte per un'altra via
    python3 challenge.py write          scrive data/sfida-validazione.jsonl e data/sfida-test.jsonl
"""
import hashlib
import itertools
import json
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mathgen import FRAC, ONLY, frac  # noqa: E402

SPLITS = {'validazione': 4_000_003, 'test': 9_000_011}
NAME = ' Rispondi solo con il nome.'
PEOPLE = ['Aldo', 'Bice', 'Ciro', 'Dora', 'Enzo', 'Fede', 'Gina']


def big_product(r, lv):
    a, b = r.randint(10**(2 + lv), 10**(3 + lv) - 1), r.randint(1000, 9999)
    return f'Quanto fa {a} × {b}?' + ONLY, str(a * b), dict(kind='product', a=a, b=b)


def power_mod(r, lv):
    a, b, m = r.randint(3, 29), r.randint(15, 30 * lv + 20), r.randint(40, 300 * lv)
    return f'Qual è il resto della divisione di {a}^{b} per {m}?' + ONLY, str(pow(a, b, m)), dict(kind='power', a=a, b=b, m=m)


def system3(r, lv):
    while True:
        x, y, z = (r.randint(-6 * lv, 6 * lv) for _ in range(3))
        A = [[r.randint(-5, 5) for _ in range(3)] for _ in range(3)]
        det = (A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]))
        if det and all(any(row) for row in A) and sum(v == 0 for row in A for v in row) <= 2:
            break
    rhs = [row[0] * x + row[1] * y + row[2] * z for row in A]

    def side(row):
        out = ''
        for c, v in zip(row, 'xyz'):
            if c:
                out += (' + ' if c > 0 and out else ' − ' if c < 0 and out else '−' if c < 0 else '') + (str(abs(c)) if abs(c) != 1 else '') + v
        return out
    p, q, s = r.randint(1, 4), r.randint(1, 4), r.randint(1, 4)
    one = lambda c, v: (str(c) if c != 1 else '') + v
    return (f'Risolvi il sistema: {side(A[0])} = {rhs[0]}; {side(A[1])} = {rhs[1]}; {side(A[2])} = {rhs[2]}. Quanto vale {one(p, "x")} − {one(q, "y")} + {one(s, "z")}?' + ONLY,
            str(p * x - q * y + s * z), dict(kind='system', A=A, rhs=rhs, combo=[p, -q, s]))


def count_multiples(r, lv):
    n, a, b, c = r.randint(200, 900) * lv, r.choice([4, 6, 9, 10, 14, 15]), r.choice([7, 8, 11, 12, 21]), r.choice([3, 5, 13])
    k = sum(1 for i in range(1, n + 1) if (i % a == 0 or i % b == 0) and i % c)
    return f'Quanti numeri interi da 1 a {n} sono divisibili per {a} oppure per {b}, ma non per {c}?' + ONLY, str(k), dict(kind='multiples', n=n, a=a, b=b, c=c)


def digit_count(r, lv):
    d, s = 3 + (lv > 1), r.randint(9, 20)
    k = sum(1 for i in range(10**(d - 1), 10**d) if len(set(str(i))) == d and sum(map(int, str(i))) == s)
    return f'Quanti numeri di {d} cifre hanno le cifre tutte diverse tra loro e la somma delle cifre uguale a {s}?' + ONLY, str(k), dict(kind='digits', d=d, s=s)


SEATING = {
    'lontani_e_ordine': ('{a} e {b} non devono stare vicini e {c} deve stare più a sinistra di {d}', lambda p, a, b, c, d: abs(p.index(a) - p.index(b)) != 1 and p.index(c) < p.index(d)),
    'vicini_e_centro': ('{a} e {b} devono stare vicini e {c} non può stare a un\'estremità', lambda p, a, b, c, d: abs(p.index(a) - p.index(b)) == 1 and p.index(c) not in (0, len(p) - 1)),
    'estremi_e_lontani': ('{a} deve stare a un\'estremità, {b} e {c} non devono stare vicini e {d} non può stare accanto a {a}',
                          lambda p, a, b, c, d: p.index(a) in (0, len(p) - 1) and abs(p.index(b) - p.index(c)) != 1 and abs(p.index(d) - p.index(a)) != 1)}


def seating(r, lv):
    n = 4 + lv
    names = r.sample(PEOPLE, n)
    kind = r.choice(sorted(SEATING))
    text, rule = SEATING[kind]
    k = sum(1 for p in itertools.permutations(names) if rule(p, *names[:4]))
    return (f'{", ".join(names[:-1])} e {names[-1]} si siedono in fila su {n} sedie. In quanti modi possono farlo se {text.format(a=names[0], b=names[1], c=names[2], d=names[3])}?' + ONLY,
            str(k), dict(kind='seating', names=names, rule=kind))


def urn(r, lv):
    red, blue, green, k = r.randint(3, 6), r.randint(2, 5), r.randint(2, 4), 3 + (lv > 2)
    balls = 'r' * red + 'b' * blue + 'g' * green
    what = r.choice(['two', 'mix'])
    hands = list(itertools.combinations(range(len(balls)), k))
    if what == 'two':
        good = sum(1 for h in hands if sum(balls[i] == 'r' for i in h) == 2)
        text = 'esattamente 2 palline rosse'
    else:
        good = sum(1 for h in hands if {'r', 'b'} <= {balls[i] for i in h})
        text = 'almeno una rossa e almeno una blu'
    return (f'Un\'urna contiene {red} palline rosse, {blue} blu e {green} verdi. Se ne estraggono {k} insieme, senza rimetterle. Qual è la probabilità di avere {text}?' + FRAC,
            frac(Fraction(good, len(hands))), dict(kind='urn', red=red, blue=blue, green=green, k=k, what=what))


def recurrence(r, lv):
    a1, a2, p, q, n = r.randint(1, 5), r.randint(1, 6), r.randint(2, 3), r.randint(-3, 3) or 1, 7 + 2 * lv
    x, y = a1, a2
    for _ in range(n - 2):
        x, y = y, p * y + q * x
    sign = f'+ {q}' if q > 0 else f'− {-q}'
    return (f'Una successione ha a₁ = {a1}, a₂ = {a2} e, per ogni n maggiore di 2, aₙ = {p}·aₙ₋₁ {sign}·aₙ₋₂. Quanto vale a con indice {n}?' + ONLY,
            str(y), dict(kind='recurrence', a1=a1, a2=a2, p=p, q=q, n=n))


def polygon(r, lv):
    while True:
        k = 4 + (lv > 1)
        pts = [(r.randint(0, 6 + 3 * lv), r.randint(0, 6 + 3 * lv)) for _ in range(k)]
        cx, cy = sum(p[0] for p in pts) / k, sum(p[1] for p in pts) / k
        pts.sort(key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
        cross = [(pts[(i + 1) % k][0] - pts[i][0]) * (pts[(i + 2) % k][1] - pts[(i + 1) % k][1]) - (pts[(i + 1) % k][1] - pts[i][1]) * (pts[(i + 2) % k][0] - pts[(i + 1) % k][0]) for i in range(k)]
        if len(set(pts)) == k and all(c > 0 for c in cross):  # convesso, senza tre punti in fila
            break
    area = Fraction(sum(pts[i][0] * pts[(i + 1) % k][1] - pts[(i + 1) % k][0] * pts[i][1] for i in range(k)), 2)
    return (f'Un poligono ha i vertici, nell\'ordine, nei punti {", ".join(f"({x}, {y})" for x, y in pts)}. Qual è la sua area?' + FRAC, frac(area), dict(kind='polygon', pts=pts))


def integral(r, lv):
    c = [r.randint(-4, 6) for _ in range(3 + (lv > 1))]
    c[-1] = c[-1] or 2
    a, b = Fraction(r.randint(-2, 1), r.choice([1, 2])), Fraction(r.randint(2, 4), r.choice([1, 2, 3]))
    if b - a < 1:
        b += 1  # un intervallo vero
    prim = lambda x: sum(Fraction(ck, k + 1) * x**(k + 1) for k, ck in enumerate(c))
    term = lambda ck, k: ('' if abs(ck) == 1 and k else str(abs(ck))) + ('x' + (f'^{k}' if k > 1 else '') if k else '')
    top = max(k for k, ck in enumerate(c) if ck)
    text = ''.join((' + ' if ck > 0 else ' − ') * (k < top) + ('−' if ck < 0 and k == top else '') + term(ck, k) for k, ck in reversed(list(enumerate(c))) if ck)
    return f'Calcola l\'integrale da {frac(a)} a {frac(b)} di ({text}) dx.' + FRAC, frac(prim(b) - prim(a)), dict(kind='integral', c=c, a=str(a), b=str(b))


def trace(r, lv):
    x, n, m, k, c = r.randint(2, 20), r.randint(6, 6 + 3 * lv), r.randint(3, 5), r.randint(0, 2), r.randint(2, 5)
    code = f'x = {x}\nfor i in range(1, {n}):\n    if x % {m} == {k}:\n        x = x * 2 - i\n    else:\n        x = x + i * {c}\nprint(x)'
    scope = {}
    exec(code.replace('print(x)', 'out = x'), {}, scope)
    return f'Che numero stampa questo programma Python?\n\n{code}\n' + ONLY, str(scope['out']), dict(kind='trace', code=code)


def row_puzzle(r, lv):
    n = 4 + (lv > 1)
    names = r.sample(PEOPLE, n)
    for _ in range(400):
        truth = names[:]
        r.shuffle(truth)
        pos = {p: i for i, p in enumerate(truth)}
        clues, pool = [], []
        for a, b in itertools.permutations(names, 2):
            if pos[a] + 1 == pos[b]:
                pool.append((f'{a} è subito a sinistra di {b}', lambda p, a=a, b=b: p.index(a) + 1 == p.index(b)))
            if pos[a] < pos[b] - 1:
                pool.append((f'{a} è più a sinistra di {b}, ma non accanto', lambda p, a=a, b=b: p.index(a) < p.index(b) - 1))
            if abs(pos[a] - pos[b]) == 2 and a < b:
                pool.append((f'tra {a} e {b} c\'è esattamente una persona', lambda p, a=a, b=b: abs(p.index(a) - p.index(b)) == 2))
        for a in names:
            if pos[a] not in (0, n - 1):
                pool.append((f'{a} non è a un\'estremità', lambda p, a=a, n=n: p.index(a) not in (0, n - 1)))
        r.shuffle(pool)
        left = list(itertools.permutations(names))
        for text, test in pool:
            new = [p for p in left if test(p)]
            if len(new) < len(left):
                clues.append(text)
                left = new
            if len(left) == 1:
                break
        if len(left) == 1 and 3 <= len(clues) <= 6 and not any('subito' in c for c in clues[:1]):
            ask = r.randrange(n)
            return (f'{", ".join(names[:-1])} e {names[-1]} sono in fila, da sinistra a destra. Si sa che: {"; ".join(clues)}. Chi occupa il posto numero {ask + 1} da sinistra?' + NAME,
                    truth[ask], dict(kind='row', names=names, clues=clues, ask=ask))
    raise ValueError('nessun rompicapo con una sola soluzione')


def truth_count(r, lv):
    n = 3 + lv
    v = 'ABCDEF'[:n]
    def clause():
        a, b = r.sample(v, 2)
        return r.choice([f'({a} o non {b})', f'(non {a} o {b})', f'({a} e non {b})', f'({a} o {b})', f'(se {a} allora {b})', f'({a} se e solo se {b})'])
    parts = [clause() for _ in range(2 + lv)]
    text = ' e '.join(parts[:2]) if lv == 1 else f'({" e ".join(parts[:2])}) o ({" e ".join(parts[2:])})'

    def value(vals, c):
        t = c.strip('()')
        if t.startswith('se ') and ' allora ' in t:
            a, b = t[3:].split(' allora ')
            return (not vals[a]) or vals[b]
        if ' se e solo se ' in t:
            a, b = t.split(' se e solo se ')
            return vals[a] == vals[b]
        for op in (' o ', ' e '):
            if op in t:
                a, b = t.split(op)
                g = lambda s: (not vals[s[4:]]) if s.startswith('non ') else vals[s]
                return (g(a) or g(b)) if op == ' o ' else (g(a) and g(b))
    count = 0
    for bits in itertools.product([False, True], repeat=n):
        vals = dict(zip(v, bits))
        got = [value(vals, c) for c in parts]
        count += (got[0] and got[1]) if lv == 1 else ((got[0] and got[1]) or all(got[2:]))
    return (f'Le proposizioni {", ".join(v[:-1])} e {v[-1]} possono essere vere o false. Tra le {2**n} combinazioni possibili, quante rendono vera la proposizione «{text}»?' + ONLY,
            str(count), dict(kind='truth', n=n, parts=parts, lv=lv))


def remainders(r, lv):
    m, n, p = r.sample([3, 4, 5, 7, 9, 11, 13], 3) if lv > 1 else r.sample([3, 4, 5, 7], 2) + [1]
    a, b, c = r.randrange(m), r.randrange(n), 0 if p == 1 else r.randrange(p)
    if math.gcd(m, n) != 1 or math.gcd(m * n, p) != 1:
        return remainders(r, lv)
    x = next(i for i in range(1, m * n * p + 1) if i % m == a and i % n == b and (p == 1 or i % p == c))
    third = '' if p == 1 else f' e resto {c} se diviso per {p}'
    return f'Qual è il più piccolo intero positivo che dà resto {a} se diviso per {m}, resto {b} se diviso per {n}{third}?' + ONLY, str(x), dict(kind='remainders', m=[m, n, p], r=[a, b, c])


def percent_chain(r, lv):
    start, steps = r.randint(4, 40) * 100, [r.choice([-40, -25, -20, -10, 10, 20, 25, 50]) for _ in range(2 + lv)]
    end = Fraction(start)
    for s in steps:
        end *= Fraction(100 + s, 100)
    text = ', poi '.join(('aumenta' if s > 0 else 'diminuisce') + f' del {abs(s)}%' for s in steps)
    return f'Un prezzo di {start} euro {text}. Qual è il prezzo finale in euro?' + FRAC, frac(end), dict(kind='percent', start=start, steps=steps)


FAMILIES = dict(prodotti=big_product, potenze_modulo=power_mod, sistemi_tre=system3, conta_multipli=count_multiples, conta_cifre=digit_count, posti_a_sedere=seating, urna=urn,
                successioni=recurrence, poligoni=polygon, integrali_razionali=integral, traccia_codice=trace, fila_logica=row_puzzle, tavole_di_verita=truth_count, resti=remainders,
                percentuali=percent_chain)


def make_all(per_family=6):
    """Le due serie. Nessuna domanda compare due volte, nemmeno da una serie all'altra: una domanda gia' uscita viene rifatta con un altro seme."""
    seen, sets = set(), {}
    for split in SPLITS:
        out = sets[split] = []
        for name, f in FAMILIES.items():
            for i in range(per_family):
                level = 1 + i * 3 // per_family
                for attempt in range(300):
                    seed = int(hashlib.sha256(f'sfida/{split}/{name}/{i}/{attempt}'.encode()).hexdigest()[:12], 16)
                    q, a, data = f(random.Random(SPLITS[split] + seed), level)
                    if q not in seen:
                        break
                else:
                    raise ValueError(f'la famiglia {name} non ha abbastanza domande diverse')
                seen.add(q)
                out.append(dict(id=f'sfida-{split}/{name}/{i}', split=f'sfida-{split}', family=name, level=level, question=q, answer=a, check=data))
    return sets


def make(split, per_family=6):
    return make_all(per_family)[split]


def check(item):
    """La risposta per un'altra via, dove ce n'e' una diversa da quella che ha generato l'esercizio."""
    d, a = item['check'], item['answer']
    k = d['kind']
    if k == 'product':
        return int(a) % d['a'] == 0 and int(a) // d['a'] == d['b'] and sum(int(x) * d['b'] * 10**i for i, x in enumerate(reversed(str(d['a'])))) == int(a)
    if k == 'power':
        x = 1
        for _ in range(d['b']):
            x = x * d['a'] % d['m']
        return x == int(a)
    if k == 'system':
        import sympy
        x, y, z = sympy.symbols('x y z')
        s = sympy.solve([sum(c * v for c, v in zip(row, (x, y, z))) - rhs for row, rhs in zip(d['A'], d['rhs'])], [x, y, z], dict=True)
        return len(s) == 1 and sum(c * s[0][v] for c, v in zip(d['combo'], (x, y, z))) == int(a)
    if k == 'multiples':
        n, p, q, c = d['n'], d['a'], d['b'], d['c']
        l = lambda *v: math.lcm(*v)
        return n // p + n // q - n // l(p, q) - (n // l(p, c) + n // l(q, c) - n // l(p, q, c)) == int(a)
    if k == 'digits':
        return sum(1 for t in itertools.permutations(range(10), d['d']) if t[0] and sum(t) == d['s']) == int(a)
    if k == 'seating':  # un'altra via: si riempiono le sedie una alla volta, scartando appena un vincolo non puo' piu' valere
        names, n = d['names'], len(d['names'])
        A, B, C, D = names[:4]

        def fill(row):
            if len(row) == n:
                at = {x: i for i, x in enumerate(row)}
                near = lambda x, y: abs(at[x] - at[y]) == 1
                end = lambda x: at[x] in (0, n - 1)
                return int({'lontani_e_ordine': not near(A, B) and at[C] < at[D], 'vicini_e_centro': near(A, B) and not end(C), 'estremi_e_lontani': end(A) and not near(B, C) and not near(D, A)}[d['rule']])
            return sum(fill(row + [x]) for x in names if x not in row)
        return fill([]) == int(a)
    if k == 'urn':
        r, b, g, kk = d['red'], d['blue'], d['green'], d['k']
        C, n = math.comb, d['red'] + d['blue'] + d['green']
        good = C(r, 2) * C(n - r, kk - 2) if d['what'] == 'two' else C(n, kk) - C(n - r, kk) - C(n - b, kk) + C(n - r - b, kk)
        return frac(Fraction(good, C(n, kk))) == a
    if k == 'recurrence':
        import sympy
        M = sympy.Matrix([[d['p'], d['q']], [1, 0]])**(d['n'] - 2) * sympy.Matrix([d['a2'], d['a1']])
        return int(M[0]) == int(a)
    if k == 'polygon':  # teorema di Pick: area = punti interni + punti sul bordo / 2 - 1
        pts, n = [tuple(p) for p in d['pts']], len(d['pts'])
        edge = sum(math.gcd(abs(pts[(i + 1) % n][0] - pts[i][0]), abs(pts[(i + 1) % n][1] - pts[i][1])) for i in range(n))
        inside = 0
        for x in range(min(p[0] for p in pts), max(p[0] for p in pts) + 1):
            for y in range(min(p[1] for p in pts), max(p[1] for p in pts) + 1):
                inside += all((pts[(i + 1) % n][0] - pts[i][0]) * (y - pts[i][1]) - (pts[(i + 1) % n][1] - pts[i][1]) * (x - pts[i][0]) > 0 for i in range(n))
        return frac(Fraction(2 * inside + edge - 2, 2)) == a
    if k == 'integral':
        import sympy
        x = sympy.symbols('x')
        v = sympy.integrate(sum(c * x**i for i, c in enumerate(d['c'])), (x, sympy.Rational(d['a']), sympy.Rational(d['b'])))
        return frac(Fraction(int(v.p), int(v.q))) == a
    if k == 'trace':
        import subprocess
        return subprocess.run([sys.executable, '-I', '-c', d['code']], capture_output=True, text=True, timeout=20).stdout.strip() == a
    if k == 'row':
        names, n = d['names'], len(d['names'])

        def ok(p, c):
            w = c.replace(',', '').split()
            if 'subito' in c:
                return p.index(w[0]) + 1 == p.index(w[-1])
            if 'non accanto' in c:
                return p.index(w[0]) < p.index(w[6]) - 1
            if 'esattamente una persona' in c:
                return abs(p.index(w[1]) - p.index(w[3])) == 2
            return p.index(w[0]) not in (0, n - 1)
        sols = [p for p in itertools.permutations(names) if all(ok(p, c) for c in d['clues'])]
        return len(sols) == 1 and sols[0][d['ask']] == a
    if k == 'truth':
        import sympy
        from sympy.logic.boolalg import And, Equivalent, Implies, Not, Or
        sym = {c: sympy.Symbol(c) for c in 'ABCDEF'[:d['n']]}

        def lit(s):
            return Not(sym[s[4:]]) if s.startswith('non ') else sym[s]

        def clause(c):
            t = c.strip('()')
            if t.startswith('se '):
                x, y = t[3:].split(' allora ')
                return Implies(sym[x], sym[y])
            if ' se e solo se ' in t:
                x, y = t.split(' se e solo se ')
                return Equivalent(sym[x], sym[y])
            x, y = t.split(' o ') if ' o ' in t else t.split(' e ')
            return Or(lit(x), lit(y)) if ' o ' in t else And(lit(x), lit(y))
        cs = [clause(c) for c in d['parts']]
        f = And(cs[0], cs[1]) if d['lv'] == 1 else Or(And(cs[0], cs[1]), And(*cs[2:]))
        return len(list(sympy.satisfiable(f, all_models=True))) * (1 if f != sympy.false else 0) * 2**(d['n'] - len(f.free_symbols)) == int(a) if sympy.satisfiable(f) else int(a) == 0
    if k == 'remainders':
        (m, n, p), (x, y, z) = d['m'], d['r']
        from sympy.ntheory.modular import crt
        v = int(crt([m, n, p], [x, y, z])[0])
        return (v or m * n * p) == int(a)
    if k == 'percent':
        cents = d['start'] * 100
        num, den = cents, 100
        for s in d['steps']:
            num, den = num * (100 + s), den * 100
        return frac(Fraction(num, den)) == a
    raise ValueError(k)


def write():
    data = HERE / 'data'
    lines = []
    for split in SPLITS:
        items = make(split)
        path = data / f'sfida-{split}.jsonl'
        path.write_text(''.join(json.dumps(i, ensure_ascii=False) + '\n' for i in items), encoding='utf-8')
        lines.append(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}')
        print(lines[-1], len(items))
    return lines


if __name__ == '__main__':
    if sys.argv[1:] == ['check']:
        bad = [i['id'] for split in SPLITS for i in make(split) if not check(i)]
        both = {i['question'] for i in make('validazione')} & {i['question'] for i in make('test')}
        print(f'{sum(len(make(s)) for s in SPLITS)} esercizi, {len(bad)} non confermati {bad[:6]}, {len(both)} in comune tra le due serie')
        sys.exit(1 if bad or both else 0)
    elif sys.argv[1:] == ['write']:
        write()
    else:
        for i in make(sys.argv[1] if len(sys.argv) > 1 else 'validazione'):
            print(i['id'], '|', i['question'][:150].replace('\n', ' / '), '→', i['answer'])
