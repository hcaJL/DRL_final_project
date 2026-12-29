"""Traffic generators.

fgn():        exact fractional Gaussian noise via the Davies-Harte (circulant embedding) method.
regime_fgn(): arrival process whose Hurst exponent switches between regimes.
onoff():      aggregate of heavy-tailed (Pareto) ON/OFF sources; self-similar with H = (3 - alpha) / 2.
"""
import numpy as np


def fgn_autocov(k, H):
    k = np.abs(np.asarray(k, dtype=float))
    return 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))


def fgn(n, H, rng):
    """Exact fGn sample of length n with unit variance (Davies & Harte 1987)."""
    if abs(H - 0.5) < 1e-12:
        return rng.standard_normal(n)
    m = 1
    while m < 2 * (n - 1):
        m *= 2
    r = fgn_autocov(np.arange(m // 2 + 1), H)
    row = np.concatenate([r, r[-2:0:-1]])           # circulant first row, length m
    lam = np.fft.fft(row).real
    lam[lam < 0] = 0.0                               # numerical safety (exact for fGn)
    z = rng.standard_normal(m) + 1j * rng.standard_normal(m)
    w = np.fft.fft(np.sqrt(lam / m) * z)
    return w.real[:n]


def regime_fgn(T, rng, H_values=(0.5, 0.85), seg_range=(600, 1500), mu=10.0, sigma=3.0):
    """Arrivals per slot a_t = max(0, mu + sigma * fGn_H(t)), H switching between regimes.

    Returns arrivals (T,), true H per slot (T,).
    """
    a = np.empty(T)
    h = np.empty(T)
    t = 0
    H = rng.choice(H_values)
    while t < T:
        L = int(rng.integers(seg_range[0], seg_range[1] + 1))
        L = min(L, T - t)
        a[t:t + L] = mu + sigma * fgn(L, H, rng)
        h[t:t + L] = H
        t += L
        others = [x for x in H_values if x != H]
        H = rng.choice(others) if others else H
    return np.maximum(a, 0.0), h


def onoff(T, rng, alphas=(None, 1.3), n_src=50, rate=1.0, seg_range=(600, 1500), mu=10.0, sigma=3.0, mean_on=3.0):
    """Aggregate of n_src Pareto ON/OFF sources; alpha switches by regime.

    Each source sends `rate` per slot while ON. ON and OFF period lengths are Pareto(alpha) with
    mean `mean_on`. Theory (Taqqu, Willinger & Sherman 1997): H = (3 - alpha) / 2.
    alpha=None means memoryless sources (geometric periods, p = 1/2): no long-range dependence, H = 0.5.
    The aggregate is standardised per regime to mean mu and std sigma so only the correlation
    structure differs from the fGn traffic.
    Returns arrivals (T,), nominal H per slot (T,).
    """
    a = np.empty(T)
    h = np.empty(T)
    t = 0
    k = int(rng.integers(len(alphas)))
    while t < T:
        L = int(rng.integers(seg_range[0], seg_range[1] + 1))
        L = min(L, T - t)
        alpha = alphas[k]
        xm = mean_on * (alpha - 1) / alpha if alpha else None   # Pareto scale for the given mean
        burn = 2000                                  # warm-up so sources reach steady state
        total = np.zeros(L + burn)
        for _ in range(n_src):
            pos = 0
            on = rng.random() < 0.5
            while pos < L + burn:
                if alpha:
                    d = int(np.ceil(xm * (1 - rng.random()) ** (-1 / alpha)))
                else:
                    d = int(rng.geometric(0.5))      # memoryless: each slot ON w.p. 1/2
                if on:
                    total[pos:pos + d] += rate
                pos += d
                on = not on
        seg = total[burn:]
        seg = (seg - seg.mean()) / (seg.std() + 1e-9)
        a[t:t + L] = mu + sigma * seg
        h[t:t + L] = (3 - alpha) / 2 if alpha else 0.5
        t += L
        k = (k + 1) % len(alphas)
    return np.maximum(a, 0.0), h
