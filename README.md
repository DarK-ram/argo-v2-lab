# argo-v2-lab

Laboratorio per Argo v2, una variante sperimentale ZDTHIN01 di Qwen4-35B-A3B per ZeroDRAM. Esperimento indipendente.

- `kit/`: strumenti (formato ZDTHIN01, registrazione delle attivazioni, stima, benchmark) con le loro prove.
- `jobs/`: ogni file è un lavoro eseguito da GitHub Actions su un runner standard; i risultati finiscono nel ramo `results`.
- `tools/`: preparazione del runner (motore di ZeroDRAM 4.0.7 compilato dai sorgenti pubblici, modelli scaricati da Hugging Face).
- `v1/`: la correzione di Argo v1, per ricostruirlo e confrontarlo.

Nessun file dei pesi del modello base è in questo repository. ZeroDRAM, Qwen4-35B-A3B e Swift sono dei rispettivi autori, sotto Apache-2.0.
