#!/usr/bin/env python3
"""Quante risposte al secondo da' il server standard se riceve piu' domande insieme, e se le risposte restano le stesse.

    python3 probe_parallel.py --program ZERODRAM --model FILE.zdram [--levels 1,4,8] [--tokens 60] --out FILE.json
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from serve_bench import Server  # noqa: E402

QUESTIONS = ['Spiega in dieci righe come funziona un motore a scoppio.', 'Write a Python function that checks whether a string is a palindrome, with comments.',
             'Racconta in breve la storia di Roma antica.', 'Descrivi il ciclo dell\'acqua.', 'Explain what a hash map is.', 'Scrivi una pagina HTML con un titolo e tre paragrafi.',
             'Elenca dieci capitali europee con una frase ciascuna.', 'Spiega la differenza tra una lista e una tupla in Python.']


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--program', required=True), p.add_argument('--model', required=True), p.add_argument('--levels', default='1,4,8')
    p.add_argument('--tokens', type=int, default=60), p.add_argument('--out', required=True), p.add_argument('--think', action='store_true')
    a = p.parse_args()
    levels = [int(x) for x in a.levels.split(',')]
    server = Server(a.program, a.model, extra=['--sessions', str(max(levels))], log=a.out + '.server.log')
    report, texts = dict(model=str(a.model), rows=[]), {}
    try:
        server.ready()
        server.chat('Di\' solo: pronto.', 8, 1, .2, False)  # scalda il modello
        for n in levels:
            ask = lambda k: server.chat(QUESTIONS[k % len(QUESTIONS)], a.tokens, 813 + k, .2, a.think)
            t0 = time.monotonic()
            with ThreadPoolExecutor(n) as pool:
                got = list(pool.map(ask, range(n)))
            t = time.monotonic() - t0
            tokens = sum(g.get('tokens', 0) for g in got)
            same = []
            for k, g in enumerate(got):  # la stessa domanda con lo stesso seme deve dare lo stesso testo a ogni livello
                text = (g.get('thoughts_text') or '') + '|' + (g.get('answer_text') or '')
                same.append(texts.setdefault(k, text) == text)
            row = dict(together=n, seconds=round(t, 2), tokens=tokens, tokens_per_second=round(tokens / t, 2), states=[g.get('state') for g in got],
                       same_text_as_before=all(same), errors=[g.get('error') for g in got if g.get('error')], rss_mb=server.rss_mb())
            report['rows'].append(row)
            print(json.dumps(row), flush=True)
    finally:
        server.close()
    Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
