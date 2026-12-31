#!/usr/bin/env python3
"""Il file finale e l'archivio delle differenze.

    python3 build.py make --swift swift-qwen4-35b.zdram --add PARTI.npz [--add ALTRE.npz] --out qwen4-35b-argo-v2.zdram --delta CARTELLA

Il file finale e' il file sottile di Swift con in piu' le direzioni nuove: quelle di Swift restano bit per bit al loro posto.
L'archivio delle differenze contiene solo le direzioni nuove e lo script che, dato il file di Swift, ricostruisce il file finale
identico byte per byte (lo script controlla le impronte in entrata e in uscita). Serve solo numpy.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import zdthin

SWIFT_SHA = 'c49166b71df54c9eb5f22f704a6e575c89673e4c9e90f274c36b3b1a8e8c9399'
NOTICE = '''
Argo v2 for Qwen4-35B-A3B (ZeroDRAM thin file).
This file contains the Swift thin conversion published by ZeroDRAM, unchanged, followed by additional low-rank directions
estimated for Argo v2. The Swift directions and the notices above belong to their authors; the added directions are
released under the Apache License, Version 2.0. Changes made: added directions on the matrices listed in the report.
'''

REBUILD = '''#!/usr/bin/env python3
"""Ricostruisce {name} dal file sottile di Swift e dalle direzioni nuove di Argo v2, identico byte per byte.

    python3 ricostruisci.py swift-qwen4-35b.zdram correzione-v2.npz {name}

Serve solo numpy. Lo script controlla l'impronta del file di Swift in entrata e quella del risultato in uscita.
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zdthin

SWIFT_SHA = '{swift}'
PARTS_SHA = '{parts}'
FINAL_SHA = '{final}'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(swift, parts, target):
    if sha(swift) != SWIFT_SHA:
        sys.exit('il file di Swift non e\\' quello atteso: impronta ' + sha(swift))
    if sha(parts) != PARTS_SHA:
        sys.exit('il file delle direzioni nuove non e\\' quello atteso: impronta ' + sha(parts))
    here = Path(__file__).resolve().parent
    thin = zdthin.read(swift)
    out = zdthin.merge(thin, zdthin.load_parts(parts), tail=thin.tail + (here / 'NOTICE-argo-v2.txt').read_bytes())
    raw = out.to_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != FINAL_SHA:
        sys.exit('il risultato ha un\\'altra impronta: ' + got + ' invece di ' + FINAL_SHA)
    with open(target, 'xb') as f:
        f.write(raw)
    print(Path(target).name, len(raw), 'byte, SHA-256', got)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
'''


def make(a):
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if sha(a.swift) != SWIFT_SHA and not a.any_base:
        sys.exit(f'{a.swift} non e\' il file sottile di Swift atteso (impronta {sha(a.swift)}); --any-base per le prove')
    thin, more = zdthin.read(a.swift), {}
    for f in a.add:
        for key, p in zdthin.load_parts(f).items():
            more[key] = more[key].join(p) if key in more else p
    more = {k: p.trimmed() for k, p in more.items()}
    more = {k: p for k, p in more.items() if p.rank}
    notice = NOTICE.strip('\n').encode() + b'\n'
    out = zdthin.merge(thin, more, tail=thin.tail + notice)
    raw = out.to_bytes()
    zdthin.parse(raw)  # gli stessi controlli del motore
    Path(a.out).write_bytes(raw)
    final = hashlib.sha256(raw).hexdigest()
    delta = Path(a.delta)
    delta.mkdir(parents=True, exist_ok=True)
    zdthin.save_parts(delta / 'correzione-v2.npz', more)
    (delta / 'NOTICE-argo-v2.txt').write_bytes(notice)
    shutil.copy(Path(zdthin.__file__), delta / 'zdthin.py')
    (delta / 'ricostruisci.py').write_text(REBUILD.format(name=Path(a.out).name, swift=sha(a.swift), parts=sha(delta / 'correzione-v2.npz'), final=final), encoding='utf-8')
    names = ['correzione-v2.npz', 'NOTICE-argo-v2.txt', 'zdthin.py', 'ricostruisci.py']
    (delta / 'SHA256SUMS').write_text(''.join(f'{sha(delta / n)}  {n}\n' for n in names) + f'{final}  {Path(a.out).name}\n{sha(a.swift)}  {Path(a.swift).name}\n')
    # la prova: lo script dell'archivio, da solo, rifa' lo stesso file
    with tempfile.TemporaryDirectory() as t:
        copy = Path(t) / 'delta'
        shutil.copytree(delta, copy)
        subprocess.run([sys.executable, str(copy / 'ricostruisci.py'), str(a.swift), str(copy / 'correzione-v2.npz'), str(Path(t) / 'rifatto.zdram')], check=True, stdout=subprocess.DEVNULL)
        assert (Path(t) / 'rifatto.zdram').read_bytes() == raw, 'il file ricostruito e\' diverso'
    size = sum((delta / n).stat().st_size for n in names)
    print(f'{Path(a.out).name}: {len(raw)} byte, SHA-256 {final}')
    for (l, j), p in sorted(more.items()):
        print(f'  strato {l:2d}, matrice {3 + j}: {p.rank} direzioni nuove, in tutto {out.rank(l, j)}')
    print(f'archivio delle differenze in {delta}: {size} byte; ricostruzione provata, identica byte per byte')
    return final


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('what', choices=('make',))
    p.add_argument('--swift', required=True), p.add_argument('--add', action='append', required=True), p.add_argument('--out', required=True), p.add_argument('--delta', required=True)
    p.add_argument('--any-base', action='store_true')
    make(p.parse_args())
