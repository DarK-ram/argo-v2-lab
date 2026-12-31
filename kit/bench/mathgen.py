"""Esercizi con una sola risposta giusta, verificabile da un programma: aritmetica, algebra, geometria, probabilita', derivate e
integrali, problemi a piu' passaggi, logica e comprensione del testo. Ogni esercizio nasce da un seme, con tre livelli di difficolta'.

Tre serie che non si toccano:
  calibrazione  per stimare i coefficienti;
  validazione   per scegliere strati, ranghi e intensita';
  test          mai usata prima della misura finale: ha semi diversi e anche famiglie di esercizi che le altre due non hanno.

    python3 mathgen.py make CARTELLA [--per-family 6]     # scrive calibrazione.jsonl, validazione.jsonl, test.jsonl e SHA256SUMS
    python3 mathgen.py check                              # ricalcola ogni risposta per un'altra via (sympy) e controlla le serie

`grade(item, risposta)` dice se una risposta e' giusta: accetta il numero o la frazione attesi, anche scritti come decimale
equivalente, con o senza punto finale o grassetto, ma non una risposta con altro testo attorno se l'esercizio chiede "solo".
"""
import argparse
import hashlib
import json
import random
import re
import sys
from fractions import Fraction
from math import comb, gcd
from pathlib import Path

SPLITS = dict(calibrazione=1_000, validazione=2_000, test=3_000)  # semi di partenza
ONLY = ' Rispondi solo con il numero.'
FRAC = ' Rispondi solo con una frazione ridotta, nella forma a/b (o un intero).'


def frac(q):
    q = Fraction(q)
    return str(q.numerator) if q.denominator == 1 else f'{q.numerator}/{q.denominator}'


# ---------------------------------------------------------------------------------------------------- le famiglie
# Ognuna: f(rng, livello) -> (domanda, risposta come testo, dati per la verifica indipendente)

def arithmetic(r, lv):
    a, b, c = r.randint(12, 99) * 10**(lv - 1) + r.randint(0, 9), r.randint(12, 99), r.randint(2, 9)
    kind = r.choice(['mul', 'mix', 'div', 'pct'])
    if kind == 'mul':
        return f'Quanto fa {a} × {b}?' + ONLY, str(a * b), dict(expr=f'{a}*{b}')
    if kind == 'mix':
        return f'Quanto fa {a} + {b} × {c} − {c * 7}?' + ONLY, str(a + b * c - c * 7), dict(expr=f'{a}+{b}*{c}-{c * 7}')
    if kind == 'div':
        return f'Quanto fa {a * b} : {b}?' + ONLY, str(a), dict(expr=f'{a * b}/{b}')
    p = r.choice([5, 10, 15, 20, 25, 40, 60, 75])
    n = r.randint(2, 30) * 20 * lv
    return f'Quanto fa il {p}% di {n}?' + ONLY, frac(Fraction(p * n, 100)), dict(expr=f'{p}*{n}/100')


def fractions_(r, lv):
    a, b, c, d = r.randint(1, 9), r.randint(2, 9 + 3 * lv), r.randint(1, 9), r.randint(2, 9 + 3 * lv)
    op = r.choice('+-×')
    q = Fraction(a, b) + Fraction(c, d) if op == '+' else Fraction(a, b) - Fraction(c, d) if op == '-' else Fraction(a, b) * Fraction(c, d)
    return f'Calcola {a}/{b} {op} {c}/{d}.' + FRAC, frac(q), dict(expr=f'({a}/{b}){dict(zip("+-×", "+-*"))[op]}({c}/{d})'.replace('/', '/'), rational=True)


def linear(r, lv):
    x = r.randint(-9, 12)
    a, b, c = r.randint(2, 9), r.randint(-20, 20), r.randint(1, 6)
    if lv == 1:
        return f'Risolvi {a}x {b:+d} = {a * x + b}. Quanto vale x?' + ONLY, str(x), dict(eq=f'{a}*x+({b})-({a * x + b})')
    d = r.randint(1, 9)
    while c == a:
        c = r.randint(1, 6) + 6
    # a(x + d) = c x + k
    k = a * (x + d) - c * x
    return f'Risolvi {a}(x {d:+d}) = {c}x {k:+d}. Quanto vale x?' + ONLY, str(x), dict(eq=f'{a}*(x+({d}))-({c}*x+({k}))')


def poly(*terms):
    """ax² + bx + c come si scrive a mano: senza termini nulli, senza coefficienti 1, con i segni al loro posto."""
    out = ''
    for coefficient, name in terms:
        if not coefficient:
            continue
        size = '' if abs(coefficient) == 1 and name else str(abs(coefficient))
        if not out:
            out = ('−' if coefficient < 0 else '') + size + name
        else:
            out += (' − ' if coefficient < 0 else ' + ') + size + name
    return out or '0'


def quadratic(r, lv):
    p, q = sorted(r.sample(range(-9, 10), 2))
    a = 1 if lv < 3 else r.randint(2, 4)
    b, c = -a * (p + q), a * p * q
    return (f'L\'equazione {poly((a, "x²"), (b, "x"), (c, ""))} = 0 ha due soluzioni reali. Quanto vale la maggiore?' + ONLY, str(q),
            dict(eq=f'{a}*x**2+({b})*x+({c})', pick='max'))


def system(r, lv):
    x, y = r.randint(-6, 9), r.randint(-6, 9)
    a, b, c, d = r.randint(1, 5), r.randint(1, 5), r.randint(1, 5), r.randint(1, 5)
    while a * d == b * c:
        d += 1
    return (f'Risolvi il sistema: {poly((a, "x"), (b, "y"))} = {a * x + b * y} e {poly((c, "x"), (-d, "y"))} = {c * x - d * y}. Quanto vale x + y?' + ONLY, str(x + y),
            dict(system=[f'{a}*x+{b}*y-({a * x + b * y})', f'{c}*x-{d}*y-({c * x - d * y})'], value='x+y'))


def geometry(r, lv):
    kind = r.choice(['rect', 'tri', 'pyth', 'circle'] if lv > 1 else ['rect', 'tri', 'pyth'])
    if kind == 'rect':
        a, b = r.randint(3, 30), r.randint(3, 30)
        return f'Un rettangolo ha i lati di {a} cm e {b} cm. Quanti cm misura il perimetro, sommato all\'area in cm²?' + ONLY, str(2 * (a + b) + a * b), dict(expr=f'2*({a}+{b})+{a}*{b}')
    if kind == 'tri':
        b, h = r.randint(2, 20) * 2, r.randint(3, 25)
        return f'Un triangolo ha base {b} cm e altezza {h} cm. Quanti cm² misura l\'area?' + ONLY, str(b * h // 2), dict(expr=f'{b}*{h}/2')
    if kind == 'pyth':
        m, n = r.choice([(2, 1), (3, 2), (4, 1), (4, 3), (5, 2)])
        k = r.randint(1, 2 + lv)
        a, b, c = k * (m * m - n * n), k * 2 * m * n, k * (m * m + n * n)
        return f'Un triangolo rettangolo ha i cateti di {a} cm e {b} cm. Quanti cm misura l\'ipotenusa?' + ONLY, str(c), dict(expr=f'sqrt({a}**2+{b}**2)')
    rad = r.randint(2, 12)
    return f'Un cerchio ha raggio {rad} cm. La sua area in cm² vale k·π: quanto vale k?' + ONLY, str(rad * rad), dict(expr=f'{rad}**2')


def probability(r, lv):
    kind = r.choice(['urn', 'dice', 'coin'])
    if kind == 'urn':
        red, blue = r.randint(2, 7), r.randint(2, 7)
        if lv == 1:
            return f'Un\'urna contiene {red} palline rosse e {blue} blu. Si estrae una pallina a caso. Qual è la probabilità che sia rossa?' + FRAC, frac(Fraction(red, red + blue)), dict(prob=('urn1', red, blue))
        return (f'Un\'urna contiene {red} palline rosse e {blue} blu. Si estraggono due palline senza rimetterle. Qual è la probabilità che siano entrambe rosse?' + FRAC,
                frac(Fraction(red * (red - 1), (red + blue) * (red + blue - 1))), dict(prob=('urn2', red, blue)))
    if kind == 'dice':
        s = r.randint(4, 10)
        ways = sum(1 for i in range(1, 7) for j in range(1, 7) if i + j == s)
        return f'Si lanciano due dadi a sei facce. Qual è la probabilità che la somma sia {s}?' + FRAC, frac(Fraction(ways, 36)), dict(prob=('dice', s))
    n = 3 + lv
    k = r.randint(1, n - 1)
    return f'Si lancia una moneta equa {n} volte. Qual è la probabilità di ottenere esattamente {k} teste?' + FRAC, frac(Fraction(comb(n, k), 2**n)), dict(prob=('coin', n, k))


def derivative(r, lv):
    a, n, b, c, x0 = r.randint(2, 6), r.randint(2, 3 + lv), r.randint(1, 9), r.randint(-9, 9), r.randint(-2, 3)
    return f'Sia f(x) = {a}x^{n} {b:+d}x {c:+d}. Quanto vale f\'({x0})?' + ONLY, str(a * n * x0**(n - 1) + b), dict(diff=f'{a}*x**{n}+({b})*x+({c})', at=x0)


def integral(r, lv):
    a, n, b, hi = r.randint(1, 6), r.randint(1, 1 + lv), r.randint(0, 8), r.randint(1, 3)
    q = Fraction(a * hi**(n + 1), n + 1) + b * hi
    return f'Calcola l\'integrale da 0 a {hi} di ({a}x^{n} + {b}) dx.' + FRAC, frac(q), dict(integ=f'{a}*x**{n}+{b}', lo=0, hi=hi)


def steps(r, lv):
    kind = r.choice(['shop', 'speed', 'work'])
    if kind == 'shop':
        n, p, d, m = r.randint(3, 9), r.randint(4, 25), r.choice([10, 20, 25, 50]), r.randint(2, 5)
        total = Fraction(n * p * (100 - d), 100) * m
        return (f'Un quaderno costa {p} euro. Luca ne compra {n} con uno sconto del {d}% sul totale, e fa lo stesso acquisto per {m} mesi. Quanti euro spende in tutto?' + ONLY,
                frac(total), dict(expr=f'{n}*{p}*(100-{d})/100*{m}'))
    if kind == 'speed':
        v1, t1, v2, t2 = r.randint(4, 12) * 10, r.randint(1, 4), r.randint(3, 9) * 10, r.randint(1, 4)
        return (f'Un treno viaggia per {t1} ore a {v1} km/h e poi per {t2} ore a {v2} km/h. Qual è la velocità media in km/h sull\'intero viaggio?' + FRAC,
                frac(Fraction(v1 * t1 + v2 * t2, t1 + t2)), dict(expr=f'({v1}*{t1}+{v2}*{t2})/({t1}+{t2})', rational=True))
    a, b = r.choice([(2, 3), (3, 6), (4, 12), (6, 12), (2, 6), (10, 15)])
    return (f'Un rubinetto riempie una vasca in {a} ore, un altro in {b} ore. In quante ore la riempiono insieme?' + FRAC,
            frac(Fraction(a * b, a + b)), dict(expr=f'{a}*{b}/({a}+{b})', rational=True))


NAMES = ['Anna', 'Bruno', 'Carla', 'Dario', 'Elena', 'Fabio', 'Giulia', 'Ivan']


def ordering(r, lv):
    """Chi ha piu' anni? Una catena di confronti, data in disordine, con una sola soluzione."""
    people = r.sample(NAMES, 3 + lv)
    facts = [f'{people[i]} ha più anni di {people[i + 1]}' for i in range(len(people) - 1)]
    r.shuffle(facts)
    ask = r.choice(['alto', 'basso'])
    return ('. '.join(facts) + f'. Chi è la persona più {"anziana" if ask == "alto" else "giovane"}? Rispondi solo con il nome.',
            people[0] if ask == 'alto' else people[-1], dict(order=people, ask=ask))


def boolean(r, lv):
    """Il valore di una formula con e, o, non."""
    vals = {k: r.choice([True, False]) for k in 'ABC'}
    forms = [('A e (B o non C)', lambda v: v['A'] and (v['B'] or not v['C'])), ('non A o (B e C)', lambda v: (not v['A']) or (v['B'] and v['C'])),
             ('(A o B) e non (A e C)', lambda v: (v['A'] or v['B']) and not (v['A'] and v['C'])), ('non (A o B) o C', lambda v: (not (v['A'] or v['B'])) or v['C'])]
    text, f = r.choice(forms[:2 + lv] if lv < 3 else forms)
    given = ', '.join(f'{k} è {"vera" if v else "falsa"}' for k, v in vals.items())
    return f'{given}. La proposizione «{text}» è vera o falsa? Rispondi solo con vera o falsa.', 'vera' if f(vals) else 'falsa', dict(formula=text, values=vals)


def reading(r, lv):
    """Un breve racconto con numeri e nomi, e una domanda che chiede di combinarli."""
    a, b = r.sample(NAMES, 2)
    city1, city2 = r.sample(['Perugia', 'Siena', 'Trento', 'Bari', 'Udine', 'Pisa'], 2)
    n1, n2, n3 = r.randint(3, 12), r.randint(2, 9), r.randint(1, 5)
    story = (f'{a} vive a {city1} e ogni settimana percorre {n1} km in bicicletta. {b}, che abita a {city2}, ne percorre {n2} in più di {a}. '
             f'Il mese scorso {b} ha saltato {n3} settimane su quattro.')
    kind = r.choice(['city', 'km', 'month'] if lv > 1 else ['city', 'km'])
    if kind == 'city':
        who = r.choice([a, b])
        return story + f' In quale città vive {who}? Rispondi solo con il nome della città.', city1 if who == a else city2, dict(read='city')
    if kind == 'km':
        return story + f' Quanti km percorre {b} in una settimana?' + ONLY, str(n1 + n2), dict(read='km', expr=f'{n1}+{n2}')
    return story + f' Quanti km ha percorso {b} il mese scorso?' + ONLY, str((n1 + n2) * (4 - n3)), dict(read='month', expr=f'({n1}+{n2})*(4-{n3})')


# Famiglie che compaiono solo nella serie di test.
def modular(r, lv):
    a, b, m = r.randint(20, 400) * lv, r.randint(3, 12), r.randint(5, 13)
    return f'Qual è il resto della divisione di {a} × {b} per {m}?' + ONLY, str(a * b % m), dict(expr=f'({a}*{b})%{m}')


def sequences(r, lv):
    a, d, n = r.randint(-5, 12), r.randint(2, 9), r.randint(8, 20) * lv
    if r.random() < .5:
        return f'Una progressione aritmetica parte da {a} e aumenta di {d} a ogni passo. Quanto vale la somma dei primi {n} termini?' + ONLY, str(n * (2 * a + (n - 1) * d) // 2), dict(expr=f'{n}*(2*({a})+({n}-1)*{d})/2')
    q, k = r.choice([2, 3]), r.randint(4, 6 + lv)
    return f'Una progressione geometrica parte da {abs(a) + 1} e ha ragione {q}. Quanto vale il termine numero {k}?' + ONLY, str((abs(a) + 1) * q**(k - 1)), dict(expr=f'({abs(a) + 1})*{q}**({k}-1)')


def gcd_lcm(r, lv):
    a, b = r.randint(2, 30) * r.choice([2, 3, 4, 6]) * lv, r.randint(2, 30) * r.choice([2, 3, 4, 6])
    return f'Quanto vale il minimo comune multiplo di {a} e {b}, diviso per il loro massimo comune divisore?' + FRAC, frac(Fraction(a * b // gcd(a, b), gcd(a, b))), dict(expr=f'lcm({a},{b})/gcd({a},{b})', rational=True)


SHARED = dict(aritmetica=arithmetic, frazioni=fractions_, equazioni_lineari=linear, equazioni_quadratiche=quadratic, sistemi=system, geometria=geometry,
              probabilita=probability, derivate=derivative, integrali=integral, piu_passaggi=steps, logica_ordine=ordering, logica_proposizioni=boolean,
              comprensione=reading)
TEST_ONLY = dict(resti=modular, progressioni=sequences, mcm_mcd=gcd_lcm)


def make_all(per_family=6):
    """Le tre serie, in ordine di difficolta' dentro ogni famiglia. Nessuna domanda compare due volte, in nessuna serie: le serie
    nascono una dopo l'altra, e una domanda gia' uscita viene scartata e rifatta con un altro seme."""
    seen, sets = set(), {}
    for split in SPLITS:
        families = dict(SHARED, **TEST_ONLY) if split == 'test' else SHARED
        items = sets[split] = []
        for name, f in families.items():
            for i in range(per_family):
                level = 1 + i * 3 // per_family
                for attempt in range(200):
                    seed = int(hashlib.sha256(f'{split}/{name}/{i}/{attempt}'.encode()).hexdigest()[:12], 16)
                    q, a, data = f(random.Random(SPLITS[split] + seed), level)
                    if q not in seen:
                        break
                else:
                    raise ValueError(f'la famiglia {name} non ha abbastanza domande diverse')
                seen.add(q)
                items.append(dict(id=f'{split}/{name}/{i}', split=split, family=name, level=level, question=q, answer=a, check=data))
    return sets


def make(split, per_family=6):
    return make_all(per_family)[split]


# ---------------------------------------------------------------------------------------------------- correzione
def value(text):
    """Un numero scritto come intero, frazione o decimale (anche con la virgola), o None."""
    t = text.strip().replace('−', '-')
    if re.fullmatch(r"-?\d{1,3}([ \u202f\u00a0']\d{3})+", t):  # migliaia separate da uno spazio o da un apostrofo
        t = re.sub(r"[ \u202f\u00a0']", '', t)
    if re.fullmatch(r'-?\d+/\d+', t):
        n, d = t.split('/')
        return Fraction(int(n), int(d)) if int(d) else None
    t = t.replace(',', '.') if re.fullmatch(r'-?\d+,\d+', t) else t
    if re.fullmatch(r'-?\d+(\.\d+)?', t):
        return Fraction(t)
    return None


def clean(answer):
    """La risposta senza cio' che non la cambia: spazi, grassetto, punto finale, "x =", unita' di misura dopo il numero."""
    t = answer.strip()
    for _ in range(4):  # i fronzoli possono stare uno dentro l'altro: **42**. oppure `x = 42`
        before = t
        for pattern in (r'^\*\*(.*)\*\*$', r'^`(.*)`$', r'^\$(.*)\$$'):
            t = re.sub(pattern, r'\1', t, flags=re.S).strip()
        t = re.sub(r'[.。]$', '', t).strip()
        t = re.sub(r'^x\s*=\s*', '', t)
        t = re.sub(r'^\\frac\{(-?\d+)\}\{(\d+)\}$', r'\1/\2', t)
        t = re.sub(r'\s*(cm²|cm|km/h|km|euro|€|ore|%)$', '', t)
        if t == before:
            break
    return t


def same(got, want):
    """Lo stesso valore (un decimale vale se e' esatto fino a 1e-9) o la stessa parola."""
    if got is None:
        return False
    if value(want) is not None:
        v = value(got)
        return v is not None and abs(v - value(want)) <= Fraction(1, 10**9)
    return got.lower() == want.lower()


def strict(item, answer):
    """Giusta alla lettera: tolti i fronzoli, la risposta e' solo il valore atteso, come chiede la domanda."""
    return same(clean(answer), item['answer'])


def final(answer, truncated=False):
    """Il risultato che una risposta dichiara, quando oltre al risultato scrive anche i conti: (risultato, come l'ha trovato).

    Nell'ordine: la prima riga, se e' solo un valore (risposta e poi spiegazione); l'ultima riga, se e' solo un valore (conti e poi
    risposta); cio' che segue l'ultimo "=" dell'ultima riga (conti che finiscono nel risultato), ma non se la risposta e' stata
    troncata; l'ultimo valore in grassetto. Se la prima riga dichiara un valore e la fine ne dichiara un altro, la risposta e'
    ambigua e non ha un risultato."""
    lines = [l.strip() for l in answer.strip().splitlines() if l.strip()]
    if not lines:
        return None, 'vuota'
    bare = lambda t: clean(t) if value(clean(t)) is not None or re.fullmatch(r"[^\W\d_]{2,}( [^\W\d_]{2,})?", clean(t)) else None
    tail = bare(lines[-1])
    after = bare(lines[-1].rsplit('=', 1)[1]) if '=' in lines[-1] and not truncated else None
    end = tail if tail is not None else after
    first = bare(lines[0]) if len(lines) > 1 else None
    if first is not None:
        alike = end is not None and (value(first) is None) == (value(end) is None)  # due numeri, o due parole
        return (None, 'ambigua') if alike and not same(end, first) else (first, 'prima riga')
    if tail is not None:
        return tail, 'ultima riga' if len(lines) > 1 else 'sola'
    if after is not None:
        return after, 'dopo l\'ultimo ='
    bold = [bare(b) for b in re.findall(r'\*\*(.+?)\*\*', answer)]
    bold = [b for b in bold if b is not None]
    return (bold[-1], 'grassetto') if bold else (None, 'nessuno')


def grade(item, answer, truncated=False):
    """Giusta se il risultato dichiarato e' quello atteso, anche quando la risposta mostra i conti (strict dice se era solo il valore)."""
    return same(final(answer, truncated)[0], item['answer'])


# ---------------------------------------------------------------------------------------------------- verifica indipendente
def verify(item):
    """Ricalcola la risposta per un'altra via, con sympy dove serve. Restituisce il valore trovato come testo."""
    import sympy as sp
    x, y = sp.symbols('x y')
    c = item['check']
    if 'eq' in c:
        roots = sp.solve(sp.sympify(c['eq']), x)
        return frac(Fraction(str(max(roots) if c.get('pick') == 'max' else roots[0])))
    if 'system' in c:
        s = sp.solve([sp.sympify(e) for e in c['system']], [x, y], dict=True)[0]
        return frac(Fraction(str(sp.sympify(c['value']).subs(s))))
    if 'diff' in c:
        return frac(Fraction(str(sp.diff(sp.sympify(c['diff']), x).subs(x, c['at']))))
    if 'integ' in c:
        return frac(Fraction(str(sp.integrate(sp.sympify(c['integ']), (x, c['lo'], c['hi'])))))
    if 'prob' in c:
        kind, *n = c['prob']
        if kind == 'urn1':
            return frac(Fraction(n[0], n[0] + n[1]))
        if kind == 'urn2':  # contando le coppie
            return frac(Fraction(comb(n[0], 2), comb(n[0] + n[1], 2)))
        if kind == 'dice':
            return frac(Fraction(sum(1 for i in range(1, 7) for j in range(1, 7) if i + j == n[0]), 36))
        import itertools
        return frac(Fraction(sum(1 for t in itertools.product((0, 1), repeat=n[0]) if sum(t) == n[1]), 2**n[0]))
    if 'order' in c:
        return c['order'][0] if c['ask'] == 'alto' else c['order'][-1]
    if 'formula' in c:
        f = c['formula'].replace('non', ' not ').replace(' e ', ' and ').replace(' o ', ' or ')
        return 'vera' if eval(f, {}, dict(c['values'])) else 'falsa'  # la formula viene da questo file, non dal modello
    if c.get('read') == 'city':
        return item['answer']  # un nome di citta' preso dal testo: basta che sia nel testo
    return frac(Fraction(str(sp.nsimplify(sp.sympify(c['expr'], rational=True)))))


def check_all(per_family=6):
    sets = make_all(per_family)
    questions = [i['question'] for v in sets.values() for i in v]
    assert len(set(questions)) == len(questions), 'una domanda compare in piu\' di una serie'
    bad = [(i['id'], i['answer'], verify(i)) for v in sets.values() for i in v if verify(i) != i['answer']]
    assert not bad, bad
    for v in sets.values():
        for i in v:
            assert grade(i, i['answer']) and grade(i, f'**{i["answer"]}**.') and not grade(i, 'non lo so'), i['id']
            if 'city' == i['check'].get('read'):
                assert i['answer'] in i['question']
    assert set(i['family'] for i in sets['test']) - set(i['family'] for i in sets['validazione']) == set(TEST_ONLY)
    return {s: len(v) for s, v in sets.items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('make', 'check')), p.add_argument('folder', nargs='?'), p.add_argument('--per-family', type=int, default=6)
    a = p.parse_args()
    if a.what == 'check':
        print('tutte le risposte confermate per altra via:', check_all(a.per_family))
        sys.exit(0)
    out, sums = Path(a.folder), []
    out.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        text = ''.join(json.dumps(i, ensure_ascii=False) + '\n' for i in make(s, a.per_family))
        (out / f'{s}.jsonl').write_text(text, encoding='utf-8')
        sums.append(f'{hashlib.sha256(text.encode()).hexdigest()}  {s}.jsonl')
    (out / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    print('\n'.join(sums))
