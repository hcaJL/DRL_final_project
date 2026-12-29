"""Single-queue bandwidth allocation environment (Gymnasium API).

Each slot t:
  1. the agent sees the state built from arrivals a[0..t-1] and the current queue q_t
  2. it chooses a bandwidth level c_t
  3. a_t packets arrive; up to c_t packets are served; overflow beyond buffer B is dropped
  4. cost_t = alpha * c_t + beta * q_{t+1} + gamma * drop_t, reward = -cost_t / reward_scale
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from traffic import regime_fgn, onoff
from features import rolling_features

MU, SIGMA = 10.0, 4.0
LEVELS = np.array([6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0])
OBS_MODES = ("raw", "raw_H", "raw_L", "raw_stats", "raw_trueH")


def make_bank(n_series, T, seed, kind="fgn", L=256, stride=8):
    """Pre-generate traffic series with their causal features."""
    rng = np.random.default_rng(seed)
    bank = []
    for _ in range(n_series):
        if kind == "fgn":
            a, h = regime_fgn(T, rng, mu=MU, sigma=SIGMA)
        elif kind == "onoff":
            a, h = onoff(T, rng, mu=MU, sigma=SIGMA)
        else:
            raise ValueError(kind)
        f = rolling_features(a, L=L, stride=stride, mu=MU, sigma=SIGMA)
        bank.append(dict(a=a, H=h, **f))
    return bank


class BandwidthEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, bank, obs_mode="raw", W=8, L=256, ep_len=1000, B=30.0,
                 alpha=1.0, beta=1.0, gamma_drop=5.0, reward_scale=10.0, levels=LEVELS,
                 full_episodes=False, seed=None):
        assert obs_mode in OBS_MODES
        self.bank, self.obs_mode, self.W, self.L = bank, obs_mode, W, L
        self.ep_len, self.B = ep_len, B
        self.alpha, self.beta, self.gamma_drop, self.reward_scale = alpha, beta, gamma_drop, reward_scale
        self.levels = np.asarray(levels, dtype=float)
        self.full_episodes = full_episodes          # evaluation: run each series from L to the end
        self.action_space = spaces.Discrete(len(self.levels))
        n_raw = L if obs_mode == "raw_L" else W
        n_extra = {"raw": 0, "raw_H": 1, "raw_L": 0, "raw_stats": 2, "raw_trueH": 1}[obs_mode]
        self.observation_space = spaces.Box(-10, 10, shape=(n_raw + 2 + n_extra,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)
        self._series_ptr = 0

    # ---------- helpers ----------
    def _obs(self):
        a = self.s["a"]
        t = self.t
        n_raw = self.L if self.obs_mode == "raw_L" else self.W
        past = (a[t - n_raw:t] - MU) / SIGMA
        o = [past, [self.q / self.B, (self.c_prev - 12.0) / 4.0]]
        if self.obs_mode == "raw_H":
            o.append([(self.s["H_hat"][t] - 0.5) / 0.25])
        elif self.obs_mode == "raw_stats":
            o.append([self.s["rho1"][t] / 0.5, (self.s["cv"][t] - SIGMA / MU) / 0.1])
        elif self.obs_mode == "raw_trueH":
            o.append([(self.s["H"][t - 1] - 0.5) / 0.25])   # regime in force when deciding
        return np.clip(np.concatenate(o), -10, 10).astype(np.float32)

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.full_episodes:
            self.s = self.bank[self._series_ptr % len(self.bank)]
            self._series_ptr += 1
            self.t = self.L
            self.t_end = len(self.s["a"])
        else:
            self.s = self.bank[self.rng.integers(len(self.bank))]
            T = len(self.s["a"])
            self.t = int(self.rng.integers(self.L, T - self.ep_len + 1))
            self.t_end = self.t + self.ep_len
        self.q = 0.0
        self.c_prev = 12.0
        return self._obs(), {}

    def step(self, action):
        c = float(self.levels[int(action)])
        a_t = float(self.s["a"][self.t])
        backlog = self.q + a_t
        served = min(backlog, c)
        q_new = backlog - served
        drop = max(0.0, q_new - self.B)
        q_new = min(q_new, self.B)
        cost = self.alpha * c + self.beta * q_new + self.gamma_drop * drop
        self.q, self.c_prev = q_new, c
        self.t += 1
        terminated = False
        truncated = self.t >= self.t_end
        info = dict(cost=cost, bw=c, queue=q_new, drop=drop, arrivals=a_t, H=self.s["H"][self.t - 1])
        obs = self._obs() if not truncated else np.zeros(self.observation_space.shape, np.float32)
        return obs, -cost / self.reward_scale, terminated, truncated, info
