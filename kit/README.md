# Kit Argo v2

Strumenti per costruire e misurare `qwen4-35b-argo-v2.zdram`, una variante ZDTHIN01 di Qwen4-35B-A3B per ZeroDRAM 4.0.7.

**Stato: il file dei pesi non c'è ancora.** Per stimarlo servono `qwen4-35b.zdram` (17,76 GB) e `swift-qwen4-35b.zdram`, che nella
sessione in cui il kit è nato non erano raggiungibili. Qui c'è tutto il resto, provato: formato, registrazione delle attivazioni,
stima, confronto, benchmark. Nessun numero di questo kit riguarda il comportamento del modello vero.

## Che cosa contiene

| file | a che cosa serve | come è stato provato |
|---|---|---|
| `zdthin.py` | legge, scrive e unisce file ZDTHIN01 conservando bit per bit le direzioni già presenti (Swift) | riscrive `correzione.bin` di Argo v1 identico; i file uniti sono identici, byte per byte, a quelli di `write_thin` di ZeroDRAM; il motore standard li apre e calcola ciò che dice la formula |
| `lab/capture.patch`, `lab/build_lab.sh` | motore di ricerca: ZeroDRAM 4.0.7 più un registratore degli ingressi delle matrici 3 e 4 | senza registrare dà gli stessi bit del motore standard; la variazione prevista dagli ingressi registrati coincide con quella reale entro 1e-6 |
| `capture.py` | fa leggere sequenze al motore di ricerca e salva attivazioni, stati finali e token più probabili | come sopra |
| `fit.py` | stima in forma chiusa: attenuazione del sottospazio "da loop", steering condizionato, sonda costante | dati con struttura nota: trova le direzioni giuste, toglie più del 99% del segnale, disturba il testo normale quanto previsto |
| `evaluate.py` | divergenza KL e primo token uguale tra due modelli sulle stesse sequenze, con il motore standard | usato nella prova di catena |
| `tests/check_pipeline.py` | la catena intera su un modello ibrido sintetico | registra → stima → unisce → motore standard |
| `bench/loops.py` | rilevatori di loop per tipo, più le interruzioni premature | casi costruiti e la risposta vera di Argo v1 |
| `bench/snake_check.mjs` | esegue il gioco del serpente generato, lo guida e controlla punti e crescita | giochi di riferimento giusti e sbagliati; sulla risposta di Argo v1 ritrova i due difetti noti |
| `bench/mathgen.py` | 252 esercizi verificabili in tre serie disgiunte (calibrazione, validazione, test) | ogni risposta ricalcolata per altra via con sympy |
| `bench/codetasks.py` | 24 compiti di programmazione con prove eseguite davvero | soluzioni di riferimento passano, soluzioni sbagliate no |
| `bench/run_bench.py` | confronto di più modelli con `zerodram run --json`: semi multipli, ordine alternato, test appaiati | provato sul programma standard con modelli sintetici |
| `bench/data/` | le serie congelate, con `SHA256SUMS` | la serie di test non va guardata prima della misura finale |

## Prove del kit

```sh
./build.sh                                   # nel repository di ZeroDRAM, poi:
export REPO=/percorso/zerodram KIT=$PWD
./run_tests.sh "$REPO" /percorso/Argo-verifica      # il secondo argomento è facoltativo
```

## Come si arriva al file (quando la base è disponibile)

Cartella di lavoro con `qwen4-35b.zdram` e `swift-qwen4-35b.zdram` uno accanto all'altro. Il motore cerca la base nella stessa
cartella del file sottile: un collegamento simbolico alla base va bene, così la cartella di ZeroDRAM non viene toccata.

```sh
lab/build_lab.sh "$REPO" lab/out                                     # motore di ricerca
# 1. sequenze di token: testo normale, loop indotti, loop spontanei raccolti dal modello stesso (serie di calibrazione)
# 2. attivazioni degli strati candidati
ZERODRAM_LIBRARY=lab/out/libzerodram.dylib PYTHONPATH=$REPO/python python3 capture.py swift-qwen4-35b.zdram calibrazione.npz cal --parts 36:4,37:4,38:4,39:4 --out
# 3. stima (fit.py), una parte per strato; 4. unione con Swift
python3 zdthin.py merge swift-qwen4-35b.zdram nuove.npz qwen4-35b-argo-v2.zdram
# 5. controllo sul testo normale e scelta sulla serie di validazione, con il motore standard
PYTHONPATH=$REPO/python python3 evaluate.py states swift-qwen4-35b.zdram normale.npz a.npz
PYTHONPATH=$REPO/python python3 evaluate.py states qwen4-35b-argo-v2.zdram normale.npz b.npz
PYTHONPATH=$REPO/python python3 evaluate.py compare swift-qwen4-35b.zdram a.npz b.npz
# 6. misura finale, una volta sola, sulla serie di test
python3 bench/run_bench.py --program zerodram --folder . --models base=qwen4-35b.zdram,swift=swift-qwen4-35b.zdram,argo1=qwen4-35b-argo.zdram,argo2=qwen4-35b-argo-v2.zdram \
    --suite math:test,code:test,wanted,loops,snake --seeds 813,7,2026 --think both --out finale.jsonl
```

Il motore di ricerca serve solo ai passi 2 e 3. Tutto ciò che si misura e si consegna passa dal motore standard.

## Licenze

ZeroDRAM è Apache-2.0; `capture.patch` modifica un suo file e resta sotto la stessa licenza. Il kit non contiene pesi.
