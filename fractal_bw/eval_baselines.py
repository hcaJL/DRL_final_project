"""Tune each rule's (tau, margin) on training traffic, then evaluate on test and ON/OFF traffic."""
import json, itertools
import numpy as np
from data import load_banks
from env import BandwidthEnv
from baselines import make_policy
from train import CFG

def run(bank, pol):
    env = BandwidthEnv(bank, full_episodes=True, seed=0, **CFG)
    rows = []
    for _ in range(len(bank)):
        env.reset(); done = False
        while not done:
            _, _, te, tr, info = env.step(pol(env))
            rows.append((info["cost"], info["bw"], info["queue"], info["drop"], info["H"])); done = te or tr
    r = np.array(rows)
    out = dict(cost=r[:,0].mean(), bw=r[:,1].mean(), queue=r[:,2].mean(), drop=r[:,3].mean(),
               cost_lowH=r[r[:,4]<0.6,0].mean(), cost_highH=r[r[:,4]>=0.6,0].mean())
    return {k: float(v) for k, v in out.items()}

if __name__ == "__main__":
    b = load_banks(); tune = b["train"][:8]
    grid = list(itertools.product([1, 2, 4], [-2, -1, 0, 1, 2, 3]))
    res = {}
    for kind in ["queue", "movavg", "ewma", "hhat_lp", "oracle_lp"]:
        best = min(grid, key=lambda g: run(tune, make_policy(kind, tau=g[0], margin=g[1]))["cost"])
        pol = make_policy(kind, tau=best[0], margin=best[1])
        res[kind] = dict(params=best, test=run(b["test"], pol), onoff=run(b["onoff"], pol))
        print(kind, best, round(res[kind]["test"]["cost"], 3), round(res[kind]["onoff"]["cost"], 3), flush=True)
    bestfix = min(range(7), key=lambda l: run(tune, make_policy("fixed", fixed_level=l))["cost"])
    pol = make_policy("fixed", fixed_level=bestfix)
    res["fixed"] = dict(params=bestfix, test=run(b["test"], pol), onoff=run(b["onoff"], pol))
    pol = make_policy("random")
    res["random"] = dict(params=None, test=run(b["test"], pol), onoff=run(b["onoff"], pol))
    for k in ["fixed", "random"]:
        print(k, res[k]["params"], round(res[k]["test"]["cost"], 3), round(res[k]["onoff"]["cost"], 3))
    json.dump(res, open("results/baselines.json", "w"), indent=1)
