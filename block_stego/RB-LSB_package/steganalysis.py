"""
Classical structural steganalysis used in the paper (Section 4.4):
RS analysis, sample pair analysis (SPA), weighted-stego (WS) analysis with
variance-based weights, and the AUC (Mann-Whitney) between two score sets.
Each estimator returns the estimated fraction of samples carrying message bits.
"""
import math

import numpy as np


def _f(G):
    return np.abs(np.diff(G, axis=1)).sum(1)


def rs_estimate(ch):
    """RS analysis (Fridrich, Goljan, Du 2001), mask [0 1 1 0], groups of 4 in rows"""
    x = ch.astype(np.int64)
    W4 = x.shape[1] - x.shape[1] % 4
    g = x[:, :W4].reshape(-1, 4)
    mask = np.array([False, True, True, False])

    def counts(G, flip):
        G2 = G.copy()
        G2[:, mask] = flip(G[:, mask])
        f0, f1 = _f(G), _f(G2)
        return np.mean(f1 > f0), np.mean(f1 < f0)

    def all4(G):
        rm, sm = counts(G, lambda v: v ^ 1)
        rn, sn = counts(G, lambda v: ((v + 1) ^ 1) - 1)
        return rm, sm, rn, sn

    rm0, sm0, rn0, sn0 = all4(g)
    rm1, sm1, rn1, sn1 = all4(g ^ 1)
    d0, d1, dn0, dn1 = rm0 - sm0, rm1 - sm1, rn0 - sn0, rn1 - sn1
    a, b, c = 2 * (d1 + d0), dn0 - dn1 - d1 - 3 * d0, d0 - dn0
    if abs(a) < 1e-12:
        xr = -c / b if b else 0.0
    else:
        disc = b * b - 4 * a * c
        if disc < 0:
            xr = -b / (2 * a)
        else:
            r1, r2 = (-b + math.sqrt(disc)) / (2 * a), (-b - math.sqrt(disc)) / (2 * a)
            xr = r1 if abs(r1) < abs(r2) else r2
    return xr / (xr - 0.5) if xr != 0.5 else 1.0


def ws_estimate(ch):
    """Weighted-stego analysis (Fridrich & Goljan 2004; weights of Ker & Boehme 2008)"""
    s = ch.astype(np.float64)
    c = s[1:-1, 1:-1]
    nb = np.stack([s[:-2, 1:-1], s[2:, 1:-1], s[1:-1, :-2], s[1:-1, 2:]])
    F = nb.mean(0)
    w = 1.0 / (5.0 + nb.var(0))
    w /= w.sum()
    sign = 2 * (c.astype(np.int64) & 1) - 1          # s - s_bar
    return float(2 * np.sum(w * sign * (c - F)))


def spa_estimate(ch):
    """Sample pair analysis (Dumitrescu, Wu, Wang 2003), horizontal and vertical pairs"""
    x = ch.astype(np.int64)
    u = np.concatenate([x[:, :-1].ravel(), x[:-1, :].ravel()])
    v = np.concatenate([x[:, 1:].ravel(), x[1:, :].ravel()])
    P = u.size
    ve = (v % 2) == 0
    X = np.count_nonzero((ve & (u < v)) | (~ve & (u > v)))
    Y = np.count_nonzero((ve & (u > v)) | (~ve & (u < v)))
    K = np.count_nonzero((u // 2) == (v // 2))
    a, b, c = 0.5 * K, 2 * X - P, Y - X
    if a == 0:
        return 0.0
    disc = b * b - 4 * a * c
    if disc < 0:
        return float(-b / (2 * a))
    r1, r2 = (-b + math.sqrt(disc)) / (2 * a), (-b - math.sqrt(disc)) / (2 * a)
    return float(r1 if abs(r1) < abs(r2) else r2)


def auc(cover, stego):
    c, s = np.asarray(cover), np.asarray(stego)
    return float((s[:, None] > c[None, :]).mean() + 0.5 * (s[:, None] == c[None, :]).mean())
