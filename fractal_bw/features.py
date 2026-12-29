"""Causal rolling features of the arrival series.

All features at slot t use only arrivals a[0..t-1] (what the agent has observed before deciding).
Features are recomputed every `stride` slots and held in between, like a periodically updated
traffic monitor.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def dfa_hurst_windows(X, scales=(4, 8, 16, 32, 64)):
    """DFA-1 Hurst estimate for each row of X (shape: n_windows x L). Vectorised."""
    X = np.asarray(X, dtype=float)
    nw, L = X.shape
    Y = np.cumsum(X - X.mean(axis=1, keepdims=True), axis=1)      # profile
    logF, logs = [], []
    for s in scales:
        nseg = L // s
        if nseg < 2:
            continue
        seg = Y[:, :nseg * s].reshape(nw, nseg, s)
        x = np.arange(s, dtype=float)
        xc = x - x.mean()
        slope = (seg * xc).sum(axis=2) / (xc ** 2).sum()
        inter = seg.mean(axis=2)
        resid = seg - inter[..., None] - slope[..., None] * xc
        F = np.sqrt((resid ** 2).mean(axis=(1, 2)))
        logF.append(np.log(F + 1e-12))
        logs.append(np.log(s))
    logF = np.stack(logF, axis=1)
    logs = np.array(logs)
    lc = logs - logs.mean()
    return ((logF - logF.mean(axis=1, keepdims=True)) * lc).sum(axis=1) / (lc ** 2).sum()


def rolling_features(a, L=256, stride=8, fill_H=0.5, mu=10.0, sigma=3.0):
    """Return dict of causal features (each shape (T,)):
    H_hat: DFA Hurst estimate on the last L arrivals
    rho1:  lag-1 autocorrelation on the last L arrivals
    cv:    std / mean on the last L arrivals
    Before L arrivals are available, defaults are used.
    """
    T = len(a)
    H_hat = np.full(T, fill_H)
    rho1 = np.zeros(T)
    cv = np.full(T, sigma / mu)
    if T <= L:
        return dict(H_hat=H_hat, rho1=rho1, cv=cv)
    W = sliding_window_view(a, L)                 # W[i] = a[i : i+L], usable from slot i+L
    idx = np.arange(0, W.shape[0], stride)
    Ws = W[idx]
    h = dfa_hurst_windows(Ws)
    m = Ws.mean(axis=1, keepdims=True)
    d = Ws - m
    r1 = (d[:, 1:] * d[:, :-1]).sum(axis=1) / ((d ** 2).sum(axis=1) + 1e-12)
    c = Ws.std(axis=1) / (m[:, 0] + 1e-9)
    for j, i in enumerate(idx):
        t0 = i + L                                # first slot at which this window is in the past
        t1 = min(t0 + stride, T)
        if t0 >= T:
            break
        H_hat[t0:t1] = h[j]
        rho1[t0:t1] = r1[j]
        cv[t0:t1] = c[j]
    # hold last value until the end
    last = min(idx[-1] + L + stride, T)
    if last < T:
        H_hat[last:] = h[-1]; rho1[last:] = r1[-1]; cv[last:] = c[-1]
    return dict(H_hat=H_hat, rho1=rho1, cv=cv)
