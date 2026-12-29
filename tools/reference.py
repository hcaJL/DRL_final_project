"""Average cost per slot of every policy on the web page's traffic, computed with the original Python code.
usage: python tools/reference.py /path/to/fractal_bw > reference.json"""
import json, os, re, sys, base64
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.abspath(sys.argv[1])
txt = open(os.path.join(here, "../data/traffic.js"), encoding="utf-8").read()
sys.path.insert(0, SRC); os.chdir(SRC)
import real_trace as rt                                                    # noqa: E402
from env import BandwidthEnv                                               # noqa: E402
from features import rolling_features                                      # noqa: E402
from baselines import make_policy, run_policy                              # noqa: E402
base = json.load(open("results/baselines.json")); out = {}
nets = {m: rt.load_qnets(m) for m in ("raw", "raw_H", "raw_stats", "raw_L")}
for key, seg, b in re.findall(r'addTraffic\("(\w+)",(.*?),"([^"]+)"\)', txt):
    a = np.frombuffer(base64.b64decode(b), "<f4").astype(float); H = np.full(len(a), np.nan)
    for s, h in json.loads(seg) or []:
        H[s:] = h
    s = dict(a=a, H=H, **rolling_features(a, L=256, stride=8)); c = {}
    for m, k in nets.items():
        for i, v in enumerate(rt.eval_dqn_lockstep(k, s, m, dict(beta=2.0))["cost"]):
            c[f"{m}#{i}"] = float(v)
    for r in ("fixed", "queue", "movavg", "ewma", "hhat_lp") + (("oracle_lp",) if seg != "null" else ()):
        p = base[r]["params"]
        pol = make_policy(r, fixed_level=p) if r == "fixed" else make_policy(r, tau=p[0], margin=p[1])
        c[r] = float(run_policy(BandwidthEnv([s], full_episodes=True, beta=2.0), pol, 1)[0]["cost"])
    if seg != "null":                                                      # group E through the original environment
        from stable_baselines3 import DQN
        from train import evaluate
        c["raw_trueH#0"] = evaluate(DQN.load("results/raw_trueH_s0.zip", device="cpu"), [s], "raw_trueH")["cost"]
    out[key] = dict(cost=c, Hhat=s["H_hat"][256::97].tolist())
json.dump(out, sys.stdout)
