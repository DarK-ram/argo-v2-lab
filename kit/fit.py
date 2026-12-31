"""Stima in forma chiusa delle direzioni di Argo v2, dalle attivazioni registrate (capture.py). Solo numpy, nessuna retropropagazione:
il motore di ZeroDRAM calcola solo in avanti.

Per una matrice M (ingressi x [righe, k] nelle unita' del file, risultati o = x M) una parte ZDTHIN01 aggiunge ((x D) unit + base) U.
Tre modi di sceglierla, tutti con una previsione di quanto disturbano il testo normale, da confermare poi con il motore standard:

* `attenuation`: toglie dai risultati una quota alpha della componente degli ingressi che vive nel sottospazio "da loop", cioe' nelle
  direzioni in cui le attivazioni dei loop hanno molta piu' energia di quelle normali (autovettori generalizzati C_L v = rho C_N v).
* `steering`: aggiunge ai risultati vettori dati (righe di S) in proporzione a un rivelatore lineare degli ingressi, stimato con
  regressione ridge su etichette per posizione.
* `constant`: aggiunge un vettore fisso (sonda a differenze finite, o steering non condizionato).
"""
import numpy as np

from zdthin import Part


def moments(X, mean=None):
    """Media e covarianza (attorno a `mean`, se data) delle righe di X, in doppia precisione."""
    X = np.asarray(X, 'd')
    mu = X.mean(0) if mean is None else mean
    Z = X - mu
    return mu, Z.T @ Z / len(Z)


def shrunk(C, shrink):
    """C con una quota della sua traccia media sulla diagonale: serve quando le righe sono poche rispetto alle dimensioni."""
    return C + shrink * np.trace(C) / len(C) * np.eye(len(C))


def generalized(CL, CN, rank):
    """Le `rank` direzioni v con il piu' grande rapporto v'CL v / v'CN v, normalizzate cosi' che V'CN V = I. CN definita positiva."""
    L = np.linalg.cholesky(CN)
    Li = np.linalg.inv(L)
    w, Q = np.linalg.eigh(Li @ CL @ Li.T)
    order = np.argsort(w)[::-1][:rank]
    return w[order], Li.T @ Q[:, order]


def attenuation(XN, ON, XL, rank=16, alpha=1., shrink=.05, least=2.):
    """Attenua nei risultati la componente "da loop" degli ingressi.

    XN, ON: ingressi e risultati della matrice su testo normale; XL: ingressi nelle posizioni di loop. Restituisce la parte e
    una diagnosi. Con mu la media normale, CN la covarianza normale e CL il secondo momento dei loop attorno a mu (cosi' conta
    anche lo spostamento della media), V sono le direzioni con il piu' grande rapporto di energia loop/normale, V'CN V = I.
    La componente di un ingresso e' c = (x - mu) V, la parte dell'ingresso che le corrisponde e' c V'CN (proiezione obliqua nella
    metrica di CN: a parita' di energia da loop tolta e' quella che cambia meno il testo normale) e cio' che la matrice M ne fa e'
    c G con G = V'CN M. La parte aggiunge -alpha c G. Servono piu' righe di testo normale che ingressi, altrimenti M non e'
    determinata. least: rapporto minimo di energia perche' una direzione conti."""
    XN, ON, XL = (np.asarray(v, 'd') for v in (XN, ON, XL))
    mu, sample = moments(XN)
    CN = shrunk(sample, shrink)
    _, CL = moments(XL, mu)
    ratio, V = generalized(CL, CN, rank)
    keep = ratio >= least
    ratio, V = ratio[keep], V[:, keep]
    if not V.shape[1]:
        return None, dict(rank=0, ratios=[], why='nessuna direzione supera il rapporto minimo')
    oN = ON.mean(0)
    # La matrice stessa, dai suoi ingressi e risultati (i risultati sono lineari negli ingressi, a meno dell'arrotondamento del
    # motore): cosi' G e' esattamente cio' che la matrice fa della componente tolta, anche con la covarianza ritoccata.
    M = np.linalg.solve(shrunk(sample, 1e-9), (XN - mu).T @ (ON - oN) / len(XN))
    G = V.T @ CN @ M  # [r, n]
    part = Part.make(V, -alpha * G, -(mu @ V))
    cN, cL, energy = (XN - mu) @ V, (XL - mu) @ V, ((ON - oN)**2).sum(1).mean()
    info = dict(rank=int(V.shape[1]), ratios=ratio.tolist(), alpha=alpha,
                normal_disturbance=float(alpha**2 * ((cN @ G)**2).sum(1).mean() / energy),
                loop_change=float(alpha**2 * ((cL @ G)**2).sum(1).mean() / energy))
    return part, info


def detector(X, G, shrink=.05, weights=None):
    """Regressione ridge delle etichette G [righe, m] sugli ingressi X, con intercetta: d [k, m] e b [m] tali che X d + b ~ G.
    weights: un peso per riga, per esempio per dare alle poche posizioni di loop lo stesso peso di tutte le altre."""
    X, G = np.asarray(X, 'd'), np.asarray(G, 'd').reshape(len(X), -1)
    w = np.ones(len(X)) if weights is None else np.asarray(weights, 'd')
    w = w / w.sum()
    mu, g = w @ X, w @ G
    Z = X - mu
    C = shrunk((Z * w[:, None]).T @ Z, shrink)
    d = np.linalg.solve(C, (Z * w[:, None]).T @ (G - g))
    return d, g - mu @ d


def steering(X, G, S, shrink=.05, weights=None, scale=1.):
    """Aggiunge ai risultati scale * (rivelatore_i(x)) * S[i]: le righe di S [m, n] sono i vettori da aggiungere dove l'etichetta
    i-esima vale 1. Restituisce la parte e la qualita' del rivelatore (correlazione con le etichette sugli stessi dati)."""
    d, b = detector(X, G, shrink, weights)
    S = np.atleast_2d(np.asarray(S, 'd')) * scale
    pred, G = np.asarray(X, 'd') @ d + b, np.asarray(G, 'd').reshape(len(X), -1)
    quality = [float(np.corrcoef(pred[:, i], G[:, i])[0, 1]) if G[:, i].std() > 0 else float('nan') for i in range(G.shape[1])]
    return Part.make(d, S, b), dict(correlation=quality)


def constant(inputs, S):
    """Aggiunge sempre la somma delle righe di S [m, n]: D = 0, base = 1."""
    S = np.atleast_2d(np.asarray(S, 'd'))
    return Part.make(np.zeros((inputs, len(S))), S, np.ones(len(S)))


def disturbance(part, X, O):
    """Quanto la parte cambia i risultati O sugli ingressi X: energia media del cambiamento / energia dei risultati attorno alla media."""
    X, O = np.asarray(X, 'd'), np.asarray(O, 'd')
    return float((part.apply(X)**2).sum(1).mean() / ((O - O.mean(0))**2).sum(1).mean())


def kl(p_scores, q_scores):
    """Divergenza media KL(p || q) tra due insiemi di punteggi [righe, token] (logit non normalizzati)."""
    def logp(s):
        s = np.asarray(s, 'd')
        s = s - s.max(1, keepdims=True)
        return s - np.log(np.exp(s).sum(1, keepdims=True))
    a, b = logp(p_scores), logp(q_scores)
    return float((np.exp(a) * (a - b)).sum(1).mean())


def restoration(SLL, SN, CxD, mean, rank=16, lam=10., shrink=1e-3, scale=1.):
    """Ripristino lineare di rango ridotto: nelle posizioni di loop l'uscita della matrice si e' spostata di do = o_loop - o_prima
    rispetto alla prima occorrenza degli stessi token; si cerca W, di rango `rank`, che dagli ingressi del loop preveda e tolga
    quello spostamento, cambiando il meno possibile il testo normale:

        min_W  E_loop |(x - mu) W + do|^2  +  lam * E_normale |(x - mu) W|^2

    SLL [k, k]: secondo momento degli ingressi di loop attorno alla media normale `mean`; SN [k, k]: covarianza normale;
    CxD [k, n]: E_loop[(x - mu)' do]. La soluzione piena e' W = -S^-1 CxD con S = SLL + lam SN; quella di rango ridotto e' la sua
    migliore approssimazione nella metrica di S (regressione di rango ridotto). rank puo' essere una lista: una parte per rango,
    da un solo calcolo. Restituisce la parte ZDTHIN01 e una diagnosi: `loop_fit` e' di quanto cambia E_loop |(x - mu) W + do|^2
    rispetto a nessuna correzione (negativo: toglie spostamento), `normal_change` e' E_normale |(x - mu) W|^2."""
    k = len(SN)
    S = SLL + lam * SN
    S = S + shrink * np.trace(S) / k * np.eye(k)
    L = np.linalg.cholesky(S)
    A = np.linalg.solve(L, CxD)  # L^-1 CxD
    P, sv, Qt = np.linalg.svd(A, full_matrices=False)
    out = []
    for want in np.atleast_1d(rank):
        r = min(int(want), int((sv > sv[0] * 1e-9).sum()))
        D = np.linalg.solve(L.T, P[:, :r])  # L^-T P_r
        U = -(sv[:r, None] * Qt[:r]) * scale
        W = D @ U
        info = dict(rank=r, lam=lam, scale=scale, singular=sv[:min(len(sv), 40)].tolist(), normal_change=float(np.einsum('ij,ij->', SN @ W, W)),
                    loop_fit=float(np.einsum('ij,ij->', SLL @ W, W) + 2 * np.einsum('ij,ij->', CxD, W)))
        out.append((Part.make(D, U, -(mean @ D)), info))
    return out if np.ndim(rank) else out[0]


def regression(S, C, mean, shift, ranks, shrink=1e-2, constant=True):
    """Regressione di rango ridotto per portare i risultati di una matrice verso quelli di un insegnante: e = t - o e' cio' che manca
    ai risultati o per essere quelli dell'insegnante t, e si cerca e ~ shift + (x - mean) W con W di rango r.

    S [k, k]: covarianza degli ingressi; C [k, n]: covarianza tra ingressi ed e; shift [n]: la media di e. La soluzione piena e'
    W = S^-1 C; quella di rango r tiene le r direzioni che spiegano piu' errore. shrink: quanto della media degli autovalori si
    aggiunge alla diagonale di S. Con constant la parte ha una direzione in piu', senza ingressi, che aggiunge shift.
    Per ogni rango restituisce (Part, info): `change` e' di quanto cambia E|e - shift - (x - mean) W|^2 (negativo: meno errore)."""
    k = len(S)
    L = np.linalg.cholesky(S + shrink * np.trace(S) / k * np.eye(k))
    A = np.linalg.solve(L, C)  # L^-1 C
    w, Q = np.linalg.eigh(A.T @ A)  # le direzioni delle uscite, dalla matrice piu' piccola
    order = np.argsort(w)[::-1]
    sv, Q = np.sqrt(np.maximum(w[order], 0)), Q[:, order]
    out = []
    for want in np.atleast_1d(ranks):
        r = min(int(want), int((sv > sv[0] * 1e-9).sum()))
        D = np.linalg.solve(L.T, A @ Q[:, :r] / sv[:r])  # L^-T P_r
        U = sv[:r, None] * Q[:, :r].T
        W = D @ U
        info = dict(rank=r, shrink=shrink, constant=bool(constant), singular=sv[:40].tolist(), change=float(np.einsum('ij,ij->', S @ W, W) - 2 * np.einsum('ij,ij->', C, W)))
        base = -(mean @ D)
        if constant:
            D, U, base = np.c_[D, np.zeros((k, 1))], np.r_[U, np.asarray(shift, 'd')[None]], np.r_[base, 1.]
        out.append((Part.make(D, U, base), info))
    return out if np.ndim(ranks) else out[0]
