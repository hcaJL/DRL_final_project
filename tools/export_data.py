"""Export everything the web page needs from the experiment folder (fractal_bw).

usage: python tools/export_data.py /path/to/fractal_bw
writes data/nets/*.js (Q-networks), data/traffic.js, data/bellcore.js, data/results.js
The files are plain <script> files with base64 payloads, so the page also works when index.html is opened from disk.
"""
import base64, json, os, sys
import numpy as np
from scipy import stats

SRC = os.path.abspath(sys.argv[1]); OUT = os.path.abspath("data")
sys.path.insert(0, SRC); os.chdir(SRC)
import real_trace as rt                      # noqa: E402
from data import load_banks                  # noqa: E402

b64 = lambda x, t: base64.b64encode(np.ascontiguousarray(x, dtype=t).tobytes()).decode()
MODES = ["raw", "raw_H", "raw_stats", "raw_L", "raw_trueH"]


def write(name, text):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(text)
    print(name, len(text) // 1024, "KB")


# ---------------------------------------------------------------- networks
for m in MODES:
    for k, net in enumerate(rt.load_qnets(m)):
        shapes = [list(W.shape) for W, _ in net]
        flat = np.concatenate([np.concatenate([W.ravel(), b]) for W, b in net])
        write(f"nets/{m}_{k}.js", f'DRL.addNet("{m}",{k},{json.dumps(shapes)},"{b64(flat, "<f4")}");\n')

# ---------------------------------------------------------------- traffic series (6000 slots each)
banks = load_banks()
rows = []


def add(key, a, H):
    seg = None
    if H is not None:                        # [[start, H], ...]
        cut = np.r_[0, np.flatnonzero(np.diff(H)) + 1]
        seg = [[int(i), float(H[i])] for i in cut]
    rows.append(f'DRL.addTraffic("{key}",{json.dumps(seg)},"{b64(a, "<f4")}");')


for i in range(3):
    add(f"fgn{i}", banks["test"][i]["a"], banks["test"][i]["H"])
for i in range(2):
    add(f"onoff{i}", banks["onoff"][i]["a"], banks["onoff"][i]["H"])
for key, name, dt in (("lan", "BC-pAug89", 0.1), ("wan", "BC-Oct89Ext4", 1.0)):
    s = rt.to_env_series(rt.counts(rt.read_trace(name), dt))
    n = len(s["a"])                          # three evenly spaced stretches (centred in each third), not hand-picked
    for i in range(3):
        start = int((i + .5) * n / 3) - 3000
        add(f"{key}{i}", s["a"][start:start + 6000], None)
write("traffic.js", "\n".join(rows) + "\n")

# ---------------------------------------------------------------- Bellcore packet counts per 0.01 s
c = rt.counts(rt.read_trace("BC-pAug89"), 0.01)
assert c.max() < 256
write("bellcore.js", f'DRL.bellcore="{b64(c, np.uint8)}";\n')

# ---------------------------------------------------------------- results of the report
summ = json.load(open("results/summary.json")); base = json.load(open("results/baselines.json")); real = json.load(open("results/real_summary.json"))
RULES = ["queue", "movavg", "ewma", "hhat_lp", "oracle_lp"]


def ci(v):
    return float(stats.t.ppf(.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v)))


def block(seed_costs, rules):
    A = np.array(seed_costs["raw"]); out = dict(dqn={}, rules=rules)
    for m, v in seed_costs.items():
        v = np.array(v); r = dict(mean=float(v.mean()), ci=ci(v))
        if m != "raw":
            d = v - A
            r.update(diff=float(d.mean()), dci=ci(d), p=float(stats.ttest_rel(v, A).pvalue))
        out["dqn"][m] = r
    return out


res = dict(
    fgn=block({m: summ["dqn"][m]["test_cost"]["values"] for m in MODES}, {r: base[r]["test"]["cost"] for r in RULES}),
    onoff=block({m: summ["dqn"][m]["onoff_cost"]["values"] for m in MODES}, {r: base[r]["onoff"]["cost"] for r in RULES}))
for key, pre in (("lan", "BC-p"), ("wan", "BC-Oct")):
    ks = [k for k in real["results"] if k.startswith(pre)]
    res[key] = block({m: np.mean([real["results"][k]["dqn"][m]["cost"] for k in ks], 0) for m in MODES[:4]},
                     {r: float(np.mean([real["results"][k]["rules"][r]["cost"] for k in ks])) for r in RULES[:4]})
write("results.js", "DRL.results=" + json.dumps(res) + ";\nDRL.ruleParams=" +
      json.dumps({r: base[r]["params"] for r in RULES + ["fixed"]}) + ";\n")
