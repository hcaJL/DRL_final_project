"""Rule-based policies. Each policy is a function (env) -> action index; it may read the
arrivals observed so far (env.s['a'][:env.t]), the queue env.q and the causal features at env.t.
The 'oracle' rule additionally reads the true regime H (not available to a real controller).
"""
import numpy as np
from scipy.linalg import solve_toeplitz

from traffic import fgn_autocov
from env import MU, LEVELS

K_LAGS = 64
_phi_cache = {}


def lp_coeffs(H, k=K_LAGS):
    """Best linear one-step predictor coefficients for fGn with Hurst H (Yule-Walker)."""
    key = round(float(H), 3)
    if key not in _phi_cache:
        if abs(key - 0.5) < 1e-6:
            _phi_cache[key] = np.zeros(k)
        else:
            r = fgn_autocov(np.arange(k + 1), key)
            _phi_cache[key] = solve_toeplitz(r[:k], r[1:k + 1])
    return _phi_cache[key]


def lp_predict(a_past, H):
    phi = lp_coeffs(H)
    x = a_past[-K_LAGS:][::-1] - MU            # most recent first
    return MU + float(phi[:len(x)] @ x)


def allocate(pred, q, tau, margin, levels=LEVELS):
    """Smallest level that covers predicted arrivals + a share of the backlog + a safety margin."""
    target = pred + q / tau + margin
    idx = np.searchsorted(levels, target)
    return int(min(idx, len(levels) - 1))


def make_policy(kind, tau=2.0, margin=0.0, lam=0.3, W=8, fixed_level=2, H_split=None):
    def policy(env):
        a_past = env.s["a"][:env.t]
        q = env.q
        if kind == "random":
            return int(env.rng.integers(len(env.levels)))
        if kind == "fixed":
            return fixed_level
        if kind == "queue":                    # reactive threshold rule: only looks at the queue
            pred = MU
        elif kind == "movavg":                 # predict-then-allocate with a moving average
            pred = a_past[-W:].mean()
        elif kind == "ewma":                   # predict-then-allocate with an EWMA (state kept in env)
            if not hasattr(env, "_ewma") or env._ewma_t != env.t - 1:
                env._ewma = a_past[-W:].mean()
            env._ewma = lam * a_past[-1] + (1 - lam) * env._ewma
            env._ewma_t = env.t
            pred = env._ewma
        elif kind == "hhat_lp":                # hand-made fractal rule: fGn predictor with estimated H
            H = float(np.clip(env.s["H_hat"][env.t], 0.5, 0.95))
            if H_split is not None:            # optional: snap to the nearest regime
                H = 0.85 if H > H_split else 0.5
            pred = lp_predict(a_past, H)
        elif kind == "oracle_lp":              # same rule with the TRUE H (upper reference)
            pred = lp_predict(a_past, env.s["H"][env.t - 1])
        else:
            raise ValueError(kind)
        return allocate(pred, q, tau, margin)
    return policy


def run_policy(env, policy, n_episodes):
    """Run a policy for n_episodes; returns per-episode mean metrics."""
    out = []
    for _ in range(n_episodes):
        env.reset()
        done = False
        m = dict(cost=0.0, bw=0.0, queue=0.0, drop=0.0, n=0)
        while not done:
            act = policy(env)
            _, _, term, trunc, info = env.step(act)
            for k in ("cost", "bw", "queue", "drop"):
                m[k] += info[k]
            m["n"] += 1
            done = term or trunc
        out.append({k: m[k] / m["n"] for k in ("cost", "bw", "queue", "drop")})
    return out
