"""I prompt di una domanda a Qwen4 come li costruisce il motore, con e senza pensieri.

Senza pensieri il prompt lo da' la libreria (Model.chat). Con i pensieri la libreria non ha una funzione: il prompt differisce in due
punti, letti dai prompt che il motore stesso ha costruito (registrati dal motore di ricerca nel lavoro 20-calibra): la parola dopo
"Reasoning effort is set to" e la fine, che resta aperta su <think>. `check` confronta con sequenze registrate, quando ci sono."""
import json
from pathlib import Path

import numpy as np

THINK, END_THINK = 248068, 248069   # <think>, </think>
OFF, ON, AT = 974, 1496, 9          # la parola che dice se pensare, e il suo posto nel prompt


def prompt(model, question, think=False):
    ids = [int(t) for t in model.chat([dict(role='user', content=question)])]
    if not think:
        return ids
    if ids[-2:] != [THINK, END_THINK] or ids[AT] != OFF:
        raise ValueError('questo modello non ha il formato di Qwen4')
    ids[AT] = ON
    return ids[:-1]


def check(model, data):
    """Quanti prompt registrati dal motore sono uguali a quelli costruiti qui: (uguali, confrontati)."""
    seqs, same, n = np.load(Path(data) / 'seqs.npz'), 0, 0
    for line in open(Path(data) / 'meta.jsonl', encoding='utf-8'):
        m = json.loads(line)
        k = m['id'].replace('/', '__')
        if k in seqs.files:
            n += 1
            same += seqs[k][:m['n_prompt']].tolist() == prompt(model, m['question'], m['think'])
    return same, n
