"""Train one DQN agent for one observation mode (experiment group) and seed, then evaluate it.

usage: python train.py OBS_MODE SEED [TOTAL_STEPS]
writes results/<obs_mode>_s<seed>.json
"""
import json, os, sys, time
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from env import BandwidthEnv, MU
from data import load_banks

torch.set_num_threads(1)
CFG = dict(beta=2.0)
GAMMA = float(os.environ.get("GAMMA", 0.9))


def evaluate(model, bank, obs_mode):
    """Greedy policy on every series of a bank (full length). Returns overall and per-regime metrics."""
    env = BandwidthEnv(bank, obs_mode=obs_mode, full_episodes=True, **CFG)
    rows = []
    for _ in range(len(bank)):
        obs, _ = env.reset()
        done = False
        while not done:
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            rows.append((info["cost"], info["bw"], info["queue"], info["drop"], info["H"]))
            done = term or trunc
    r = np.array(rows)
    out = dict(cost=r[:, 0].mean(), bw=r[:, 1].mean(), queue=r[:, 2].mean(), drop=r[:, 3].mean())
    for name, mask in (("lowH", r[:, 4] < 0.6), ("highH", r[:, 4] >= 0.6)):
        out[f"cost_{name}"] = r[mask, 0].mean()
    return {k: float(v) for k, v in out.items()}


class CurveCallback(BaseCallback):
    """Every `every` steps, evaluate the greedy policy on a fixed validation set."""
    def __init__(self, val_bank, obs_mode, every=20_000):
        super().__init__()
        self.val_bank, self.obs_mode, self.every = val_bank, obs_mode, every
        self.curve = []

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            m = evaluate(self.model, self.val_bank, self.obs_mode)
            self.curve.append((self.num_timesteps, m["cost"]))
        return True


def main():
    obs_mode, seed = sys.argv[1], int(sys.argv[2])
    total = int(sys.argv[3]) if len(sys.argv) > 3 else 500_000
    banks = load_banks()
    env = BandwidthEnv(banks["train"], obs_mode=obs_mode, seed=seed, **CFG)
    if os.environ.get("CONFIG") == "v1":       # first-version settings (kept for the stability comparison)
        lr, gamma, batch, target, explore = 3e-4, 0.95, 128, 2_000, 0.3
    else:                                       # final settings
        lr = lambda progress: 1e-5 + (3e-4 - 1e-5) * progress          # linear decay 3e-4 -> 1e-5
        gamma, batch, target, explore = GAMMA, 256, 4_000, 0.2
    model = DQN("MlpPolicy", env, learning_rate=lr, buffer_size=200_000, learning_starts=10_000,
                batch_size=batch, gamma=gamma, train_freq=4, gradient_steps=1,
                target_update_interval=target, exploration_fraction=explore, exploration_final_eps=0.02,
                policy_kwargs=dict(net_arch=[128, 128]), seed=seed, verbose=0, device="cpu")
    cb = CurveCallback(banks["val"], obs_mode)
    t0 = time.time()
    model.learn(total_timesteps=total, callback=cb)
    train_time = time.time() - t0
    res = dict(obs_mode=obs_mode, seed=seed, total_steps=total, train_time=train_time,
               curve=cb.curve, test=evaluate(model, banks["test"], obs_mode),
               onoff=evaluate(model, banks["onoff"], obs_mode))
    outdir = os.environ.get("OUTDIR", "results")
    os.makedirs(outdir, exist_ok=True)
    with open(f"{outdir}/{obs_mode}_s{seed}.json", "w") as f:
        json.dump(res, f, indent=1)
    model.save(f"{outdir}/{obs_mode}_s{seed}")
    print(obs_mode, seed, f"{train_time:.0f}s", "test cost", round(res["test"]["cost"], 3),
          "onoff", round(res["onoff"]["cost"], 3), flush=True)


if __name__ == "__main__":
    main()
