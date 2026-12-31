"""Prove di fit.py su dati con una struttura nota: che cosa trova, quanto toglie, quanto disturba."""
import unittest

import numpy as np

import fit


def planted(seed=0, k=96, n=64, rows=6000, hidden=3, strength=6.):
    """Testo normale con covarianza qualunque; nei "loop" si aggiunge un segnale forte in `hidden` direzioni note."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(k, k)) * np.exp(rng.normal(0, .5, k))
    M = rng.normal(size=(k, n)) / k**.5
    P = np.linalg.qr(rng.normal(size=(k, hidden)))[0].T  # [hidden, k]
    mean = rng.normal(size=k)  # la stessa per tutti: i loop differiscono solo per il segnale
    XN, XV = rng.normal(size=(rows, k)) @ A.T / k**.5 + mean, rng.normal(size=(rows, k)) @ A.T / k**.5 + mean
    z = strength * (1 + .25 * rng.normal(size=(rows // 4, hidden)))  # sempre presente, di ampiezza variabile
    XL = rng.normal(size=(rows // 4, k)) @ A.T / k**.5 + mean + z @ P
    return XN, XN @ M, XL, XL @ M, P, M, z, XV, XV @ M


class Attenuation(unittest.TestCase):
    def test_finds_and_removes_the_planted_signal(self):
        XN, ON, XL, OL, P, M, z, XV, OV = planted()
        part, info = fit.attenuation(XN, ON, XL, rank=8, alpha=1., shrink=.01, least=4.)
        self.assertEqual(info['rank'], 3)  # solo le direzioni vere superano il rapporto
        spectrum = fit.attenuation(XN, ON, XL, rank=8, shrink=.01, least=0.)[1]['ratios']  # oltre le tre vere, i loop non hanno piu' energia del normale
        self.assertGreater(spectrum[2], 4 * spectrum[3])
        self.assertLess(spectrum[3], 2)
        signal = z @ P @ M  # cio' che il segnale da loop aggiunge ai risultati
        left = signal + part.apply(XL) - part.apply(XL - z @ P)  # quanto ne resta dopo la parte (la parte e' affine)
        self.assertLess((left**2).sum() / (signal**2).sum(), .02)
        # sul testo normale mai visto cambia poco, e quanto previsto
        real = fit.disturbance(part, XV, OV)
        self.assertLess(real, .12)
        self.assertLess(abs(real - info['normal_disturbance']), .03)
        self.assertGreater(info['loop_change'], 20 * info['normal_disturbance'])

    def test_alpha_scales_and_nothing_found_means_nothing_done(self):
        XN, ON, XL, *_ = planted(1)
        full, a = fit.attenuation(XN, ON, XL, rank=4, alpha=1., shrink=.01)
        half, b = fit.attenuation(XN, ON, XL, rank=4, alpha=.5, shrink=.01)
        np.testing.assert_allclose(half.apply(XL[:9]), .5 * full.apply(XL[:9]), rtol=2e-3, atol=1e-6)
        self.assertAlmostEqual(b['normal_disturbance'], a['normal_disturbance'] / 4, places=6)
        none, c = fit.attenuation(XN, ON, XN[:500] + 0., rank=4, least=2.)  # i "loop" sono testo normale
        self.assertIsNone(none)
        self.assertEqual(c['rank'], 0)


class Steering(unittest.TestCase):
    def test_detector_and_vectors(self):
        XN, ON, XL, OL, P, M, z, XV, OV = planted(2)
        X, G = np.r_[XN, XL], np.r_[np.zeros(len(XN)), np.ones(len(XL))]
        w = np.r_[np.full(len(XN), .5 / len(XN)), np.full(len(XL), .5 / len(XL))]
        S = np.random.default_rng(3).normal(size=(1, ON.shape[1]))
        part, info = fit.steering(X, G, S, shrink=.01, weights=w)
        self.assertGreater(info['correlation'][0], .95)
        on, off = part.apply(XL), part.apply(XV)
        cos = lambda a: (a @ S[0]) / (np.linalg.norm(a, axis=1) * np.linalg.norm(S[0]) + 1e-30)
        self.assertGreater(np.median(cos(on)), .999)  # aggiunge proprio quel vettore
        self.assertGreater(np.median(np.linalg.norm(on, axis=1)), .8 * np.linalg.norm(S[0]))
        self.assertLess(np.median(np.linalg.norm(off, axis=1)), .2 * np.linalg.norm(S[0]))

    def test_constant(self):
        S = np.arange(64.).reshape(2, 32)
        part = fit.constant(16, S).padded()
        np.testing.assert_allclose(part.apply(np.random.default_rng(0).normal(size=(3, 16))), np.tile(S.sum(0), (3, 1)), rtol=1e-3)

    def test_kl(self):
        a = np.random.default_rng(0).normal(size=(5, 50))
        self.assertAlmostEqual(fit.kl(a, a + 3), 0, places=12)
        self.assertGreater(fit.kl(a, -a), .1)


class Regression(unittest.TestCase):
    def test_finds_a_planted_correction_and_its_shift(self):
        rng = np.random.default_rng(5)
        k, n, r, rows = 80, 64, 5, 6000
        X = rng.normal(size=(rows, 12)) @ rng.normal(size=(12, k)) + .3 * rng.normal(size=(rows, k)) + rng.normal(size=k)
        W = rng.normal(size=(k, r)) @ rng.normal(size=(r, n)) * .1
        shift = rng.normal(size=n)
        E = shift + (X - X.mean(0)) @ W + .05 * rng.normal(size=(rows, n))
        mu, eb = X.mean(0), E.mean(0)
        S, C = (X - mu).T @ (X - mu) / rows, (X - mu).T @ (E - eb) / rows
        (p5, i5), (p2, i2) = fit.regression(S, C, mu, eb, [5, 2], shrink=1e-4)
        self.assertEqual(p5.rank, 6)  # cinque direzioni e la costante
        Xn = rng.normal(size=(500, 12)) @ rng.normal(size=(12, k))  # altri ingressi, un'altra distribuzione
        want = shift + (Xn - mu) @ W
        left = lambda p: float(((p.apply(Xn) - want)**2).sum() / (want**2).sum())
        self.assertLess(left(p5), 2e-3)
        self.assertGreater(left(p2), left(p5) * 5)  # con meno direzioni resta piu' errore
        self.assertLess(i5['change'], i2['change'])
        total = float(((E - eb)**2).sum() / rows)
        self.assertLess(abs(-i5['change'] / total - 1), .02)  # spiega quasi tutto l'errore che non e' rumore
        plain, _ = fit.regression(S, C, mu, eb, 5, shrink=1e-4, constant=False)
        self.assertEqual(plain.rank, 5)
        self.assertLess(float(np.abs(plain.apply(Xn) + shift - p5.apply(Xn)).max()), .05)


if __name__ == '__main__':
    unittest.main()


class Restoration(unittest.TestCase):
    def test_undoes_a_planted_shift_and_spares_normal_text(self):
        """Nei loop gli ingressi si spostano lungo poche direzioni, in proporzione a una grandezza nascosta; l'uscita si sposta di
        conseguenza. La correzione deve togliere gran parte dello spostamento anche in loop mai visti e cambiare poco il resto."""
        rng = np.random.default_rng(5)
        k, n, hidden = 80, 64, 3
        A = rng.normal(size=(k, k)) * np.exp(rng.normal(0, .4, k)) / k**.5
        M = rng.normal(size=(k, n)) / k**.5
        P = np.linalg.qr(rng.normal(size=(k, hidden)))[0].T * 3
        mean = rng.normal(size=k)

        def data(rows):
            first = rng.normal(size=(rows, k)) @ A.T + mean          # la prima occorrenza: testo normale
            z = 1 + .3 * rng.normal(size=(rows, hidden))             # quanto e' "ripetizione"
            loop = first + z @ P + .05 * rng.normal(size=(rows, k))  # gli stessi token, alla terza ripetizione
            return first, loop, (loop - first) @ M

        XN = rng.normal(size=(8000, k)) @ A.T + mean
        first, loop, do = data(3000)
        mu, SN = fit.moments(XN)
        SLL = (loop - mu).T @ (loop - mu) / len(loop)
        CxD = (loop - mu).T @ do / len(loop)
        part, info = fit.restoration(SLL, SN, CxD, mu, rank=4, lam=3.)
        self.assertLess(info['loop_fit'], 0)
        first2, loop2, do2 = data(2000)  # loop nuovi
        left = do2 + part.apply(loop2)
        self.assertLess((left**2).sum() / (do2**2).sum(), .25)
        XV = rng.normal(size=(4000, k)) @ A.T + mean
        change = (part.apply(XV)**2).sum(1).mean()
        self.assertLess(change / ((XV @ M - (XV @ M).mean(0))**2).sum(1).mean(), .12)
        self.assertLess(abs(change - info['normal_change']) / info['normal_change'], .35)
        # piu' peso al testo normale: meno disturbo, meno ripristino
        careful, more = fit.restoration(SLL, SN, CxD, mu, rank=4, lam=300.)
        self.assertLess(more['normal_change'], info['normal_change'])
        self.assertGreater(((do2 + careful.apply(loop2))**2).sum(), (left**2).sum())
