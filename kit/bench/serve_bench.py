#!/usr/bin/env python3
"""Come run_bench.py, ma con `zerodram serve`: il modello resta caricato e ogni domanda e' una richiesta all'interfaccia
compatibile con OpenAI del programma standard. Un modello per esecuzione; i pensieri arrivano separati dalla risposta, con i
token contati dal motore, e la risposta dice se il motore l'ha fermata perche' girava in tondo (`round`).

    python3 serve_bench.py --program ZERODRAM --model CARTELLA/qwen4-35b-argo-v2.zdram --name argo2 \\
        --suite math:validazione,code:validazione,wanted,loops,snake --seeds 813,7,2026 --think both --out argo2.jsonl

Le righe hanno gli stessi campi di run_bench.py, quindi `run_bench.py --summary` riassume anche file uniti di piu' modelli.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loops  # noqa: E402
import run_bench  # noqa: E402


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class Server:
    """`zerodram serve` su una porta libera, fermato all'uscita."""

    def __init__(self, program, model, memory=0, extra=(), log=None, sessions=1):
        self.port = free_port()
        cmd = [str(program), 'serve', str(model), '--port', str(self.port), '--sessions', str(sessions), *extra]
        if memory:
            cmd += ['--memory', str(memory)]
        self.log = open(log, 'ab') if log else subprocess.DEVNULL
        self.p = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, 'ZERODRAM_FROM': ''})
        self.url = f'http://127.0.0.1:{self.port}'

    def ready(self, seconds=600):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.p.poll() is not None:
                raise RuntimeError('il server e\' uscito subito: vedi il suo registro')
            try:
                with urllib.request.urlopen(self.url + '/v1/models', timeout=5) as r:
                    return json.load(r)
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                time.sleep(1)
        raise RuntimeError('il server non risponde')

    def chat(self, question, limit, seed, temperature, think, timeout=7200, more=None):
        body = dict(messages=[dict(role='user', content=question)], max_tokens=limit, seed=seed, temperature=temperature, stream=False,
                    reasoning_effort='high' if think else 'none', **(more or {}))
        request = urllib.request.Request(self.url + '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        start = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as r:
                d = json.load(r)
        except urllib.error.HTTPError as e:
            return dict(state='error', text='', tokens=0, wall_s=round(time.monotonic() - start, 3), error=e.read().decode(errors='replace')[-500:])
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return dict(state='error', text='', tokens=0, wall_s=round(time.monotonic() - start, 3), error=repr(e)[-300:])
        wall = time.monotonic() - start
        choice, usage = d['choices'][0], d.get('usage') or {}
        z = d.get('zerodram') or usage.get('zerodram') or {}
        message = choice.get('message', {})
        finish = choice.get('finish_reason')
        return dict(state='stop' if finish == 'stop' else finish or '?', answer_text=message.get('content') or '', thoughts_text=message.get('reasoning_content') or '',
                    tokens=usage.get('completion_tokens', 0), prompt_tokens=usage.get('prompt_tokens'), usage=usage, zerodram=z, round=bool(z.get('round')),
                    first_ms=z.get('first_ms'), total_ms=z.get('total_ms'), experts_read=z.get('experts_read'), bytes_read=z.get('bytes_read'),
                    tokens_per_second=round((usage.get('completion_tokens', 0) - 1) / max(1e-9, (z['total_ms'] - z['first_ms']) / 1e3), 2)
                    if z.get('total_ms') and usage.get('completion_tokens', 0) > 1 else None, wall_s=round(wall, 3))

    def rss_mb(self):
        """Memoria residente del server adesso e al massimo (Linux), in MB."""
        try:
            status = Path(f'/proc/{self.p.pid}/status').read_text()
            get = lambda k: int(next(l for l in status.splitlines() if l.startswith(k)).split()[1]) / 1024
            return round(get('VmRSS:'), 1), round(get('VmHWM:'), 1)
        except (OSError, StopIteration):
            return None, None

    def close(self):
        self.p.terminate()
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill()
        if self.log is not subprocess.DEVNULL:
            self.log.close()


def judge(item, r, think, pages):
    """Lo stesso giudizio di run_bench, con i pensieri gia' separati dal motore."""
    text = (f'<think>{r["thoughts_text"]}</think>' if r.get('thoughts_text') or think and r.get('answer_text') else '') + r.get('answer_text', '')
    if think and not r.get('answer_text') and r.get('thoughts_text'):
        text = '<think>' + r['thoughts_text']  # i pensieri non si sono chiusi: nessuna risposta
    fake = dict(r, text=text)
    out = run_bench.judge(item, fake, think, pages)
    if r.get('round'):  # il motore l'ha detto in chiaro
        out['engine_stopped_loop'] = True
        out['loop'] = out['loop'] or item['kind'] != 'wanted'
        out['loop_kinds'] = sorted(set(out['loop_kinds']) | {'engine_stopped'})
        out['hit_limit'] = False
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--program', required=True), p.add_argument('--model', required=True, type=Path), p.add_argument('--name', required=True)
    p.add_argument('--suite', default='math:validazione,code:validazione,wanted,loops,snake'), p.add_argument('--seeds', default='813,7,2026')
    p.add_argument('--temperature', type=float, default=.2), p.add_argument('--memory', type=int, default=0)
    p.add_argument('--think', choices=('no', 'yes', 'both'), default='no'), p.add_argument('--out', type=Path, required=True)
    p.add_argument('--only'), p.add_argument('--max-items', type=int, default=0), p.add_argument('--extra', default='')
    p.add_argument('--budget-s', type=float, default=0, help='si ferma con ordine dopo tanti secondi: il resto riprende alla prossima esecuzione')
    p.add_argument('--shard', default='0/1', help='i/n: solo le domande con indice ≡ i modulo n')
    p.add_argument('--raw', action='store_true', help='salva anche la risposta completa del server per la prima domanda')
    p.add_argument('--parallel', type=int, default=1, help='domande insieme (le risposte non cambiano; i tempi si\')')
    a = p.parse_args()
    todo = [i for i in run_bench.items(a.suite) if not a.only or a.only in i['id']]
    todo = todo[:a.max_items] if a.max_items else todo
    part, parts = (int(x) for x in a.shard.split('/'))
    todo = [i for k, i in enumerate(todo) if k % parts == part]
    seeds, modes = [int(s) for s in a.seeds.split(',')], dict(no=[False], yes=[True], both=[False, True])[a.think]
    done = set()
    if a.out.exists():
        done = {(r['id'], r['seed'], r['think']) for r in map(json.loads, open(a.out, encoding='utf-8'))}
    tasks = [(item, think, seed) for item in todo for think in modes for seed in seeds if (item['id'], seed, think) not in done]
    server, begun, state = Server(a.program, a.model, a.memory, a.extra.split(), str(a.out) + '.server.log', max(1, a.parallel)), time.monotonic(), dict(n=0, errors=0, stop=0)
    lock = threading.Lock()

    def one(task):
        item, think, seed = task
        with lock:
            if state['stop']:
                return
            if a.budget_s and time.monotonic() - begun > a.budget_s:
                state['stop'] = 3
                print('tempo finito: il resto alla prossima esecuzione', flush=True)
                return
        r = server.chat(item['question'], item['think_limit'] if think else item['limit'], seed, a.temperature, think)
        if r['state'] != 'error':
            r.update(judge(item, r, think, a.out.parent / (a.out.stem + '-pagine')))
            r['thinking_tokens'] = (r.get('usage', {}).get('completion_tokens_details') or {}).get('reasoning_tokens')
        r['rss_mb'], r['rss_peak_mb'] = server.rss_mb()
        r.update(model=a.name, file=a.model.name, id=item['id'], kind=item['kind'], family=item['family'], seed=seed, think=think, temperature=a.temperature,
                 memory_mb=a.memory, question=item['question'], expected=item.get('answer'), together=a.parallel)
        with lock:
            state['errors'] = state['errors'] + 1 if r['state'] == 'error' else 0
            if state['errors'] >= 3 and not state['stop']:
                state['stop'] = 1
                print('tre errori di fila, mi fermo:', r.get('error'), flush=True)
            if a.raw and not state['n']:
                Path(str(a.out) + '.first.json').write_text(json.dumps(r, ensure_ascii=False, indent=1))
            file.write(json.dumps(r, ensure_ascii=False) + '\n')
            file.flush()
            state['n'] += 1
            print(f'{state["n"]:4d} {a.name:8s} {item["id"]:44s} seme {seed:<5d} {"pensa" if think else "     "} {r.get("state", "?"):7s} {r.get("tokens", 0):5d} token '
                  f'{r.get("tokens_per_second") or 0:6.1f}/s {"giusta" if r.get("correct") else "sbagliata" if r.get("correct") is False else "-":9s} '
                  f'{"LOOP " + ",".join(r["loop_kinds"]) if r.get("loop") else ""}{" INTERROTTA" if r.get("premature") else ""}', flush=True)

    try:
        server.ready()
        with a.out.open('a', encoding='utf-8') as file:
            if a.parallel > 1:  # piu' domande insieme: le risposte sono le stesse, i tempi no (non vanno usati per misurare la velocita')
                with ThreadPoolExecutor(a.parallel) as pool:
                    list(pool.map(one, tasks))
            else:
                for task in tasks:
                    one(task)
                    if state['stop']:
                        break
        return state['stop'] if state['stop'] != 0 else 0
    finally:
        server.close()


if __name__ == '__main__':
    sys.exit(main())
