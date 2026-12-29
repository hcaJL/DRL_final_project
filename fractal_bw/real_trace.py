"""Real-traffic check with the Bellcore Ethernet traces (Leland et al. 1994).

What it does
  1. reads the four Bellcore traces (real/BC-*.TL or .TL.Z), turns packet timestamps into
     packet counts per time slot (two slot lengths per trace)
  2. measures the properties that matter for this project: H (variance-time plot and DFA),
     how the rolling Ĥ moves over time, the shape of the arrival distribution
  3. rescales each count series to the simulator's mean 10 / std 4 and runs the already-trained
     DQN agents (groups A-D, all seeds) and the rule-based policies on it, without retraining

usage: python real_trace.py             (needs results/ from run_all.py and eval_baselines.py)
       python real_trace.py --figures   (only redraw the figures from results/real_summary.json)
writes results/real_summary.json, figures/fig10_real_traffic.png, figures/fig11_real_results.png
"""
import glob, json, os, shutil, subprocess, sys
import numpy as np
from scipy import stats

from env import BandwidthEnv, MU, SIGMA
from features import rolling_features, dfa_hurst_windows
from baselines import make_policy

# trace name -> (description, two slot lengths in seconds)
TRACES = {
    "BC-pAug89": ("區域網路 1989/08", (0.01, 0.1)),
    "BC-pOct89": ("區域網路 1989/10", (0.01, 0.1)),
    "BC-Oct89Ext": ("廣域網路 1989/10", (1.0, 10.0)),
    "BC-Oct89Ext4": ("廣域網路 1989/10（第 4 卷）", (1.0, 10.0)),
}
DQN_MODES = ["raw", "raw_H", "raw_stats", "raw_L"]     # E (true H) needs the true H, which real traffic does not have
RULES = ["fixed", "queue", "movavg", "ewma", "hhat_lp"]


# ---------------------------------------------------------------- reading
def read_trace(name, folder="real"):
    """Return packet timestamps (seconds from the first packet)."""
    for ext in (".TL", ".TL.Z"):
        p = os.path.join(folder, name + ext)
        if os.path.exists(p):
            break
    else:
        raise FileNotFoundError(f"put {name}.TL.Z (or .TL) into the folder '{folder}'")
    if p.endswith(".Z"):            # .Z = Unix compress format
        if shutil.which("gzip"):
            txt = subprocess.run(["gzip", "-dc", p], capture_output=True, check=True).stdout.decode()
        else:                       # e.g. Windows: pure-Python fallback (pip install unlzw3), or unpack with 7-Zip
            from unlzw3 import unlzw
            txt = unlzw(open(p, "rb").read()).decode()
    else:
        txt = open(p).read()
    t = np.array(txt.split(), dtype=float)[0::2]
    return t - t[0]


def counts(t, dt):
    n = int(np.floor(t[-1] / dt))                                   # complete slots only
    return np.bincount((t / dt).astype(np.int64), minlength=n)[:n].astype(float)


# ---------------------------------------------------------------- statistics
def variance_time_H(x, m_max=None):
    m_max = m_max or len(x) // 50
    ms = np.unique(np.logspace(0, np.log10(m_max), 15).astype(int))
    v = [x[:len(x) // m * m].reshape(-1, m).mean(1).var() for m in ms]
    slope = np.polyfit(np.log10(ms), np.log10(v), 1)[0]
    return 1 + slope / 2, ms, np.array(v) / x.var()


def dfa_H_long(x):
    scales = tuple(int(s) for s in np.unique(np.logspace(np.log10(8), np.log10(len(x) // 10), 10).astype(int)))
    return float(dfa_hurst_windows(x[None, :], scales=scales)[0])


def describe(x):
    xs = (x - x.mean()) / x.std()
    f = rolling_features(10 + 4 * xs, L=256, stride=8)
    hh = f["H_hat"][256:]
    H_vt, _, _ = variance_time_H(x)
    return dict(n_slots=len(x), mean=float(x.mean()), std=float(x.std()), cv=float(x.std() / x.mean()),
                skew=float(stats.skew(x)), zero_frac=float((x == 0).mean()),
                rho1=float(np.corrcoef(x[1:], x[:-1])[0, 1]), H_vt=float(H_vt), H_dfa=dfa_H_long(x),
                hhat_mean=float(hh.mean()), hhat_p10=float(np.percentile(hh, 10)), hhat_p90=float(np.percentile(hh, 90)),
                hhat_frac_below_06=float((hh < 0.6).mean()))


def to_env_series(x):
    """Rescale to the simulator's mean 10 / std 4 (only the correlation structure and shape are kept)."""
    a = np.maximum(0.0, MU + SIGMA * (x - x.mean()) / x.std())
    f = rolling_features(a, L=256, stride=8)
    return dict(a=a, H=np.full(len(a), np.nan), **f)


# ---------------------------------------------------------------- fast evaluation of many DQN agents
def load_qnets(mode, folder="results"):
    """Weights of every seed's Q-network for one group, as numpy arrays."""
    from stable_baselines3 import DQN
    nets = []
    for f in sorted(glob.glob(f"{folder}/{mode}_s[0-9]*.zip")):
        q = DQN.load(f, device="cpu").q_net.q_net
        lin = [m for m in q if hasattr(m, "weight")]
        nets.append([(l.weight.detach().numpy().astype(np.float64), l.bias.detach().numpy().astype(np.float64)) for l in lin])
    return nets


def eval_dqn_lockstep(nets, s, mode, env_kw):
    """Run all seeds of one group on one series at once (same arrivals, separate queues). Returns per-seed means (cost, bandwidth, queue, drop).
    Re-implements BandwidthEnv.step/_obs exactly, but with numpy forward passes, ~50x faster than SB3 predict."""
    env = BandwidthEnv([s], obs_mode=mode, full_episodes=True, **env_kw)
    W, L, B, lv = env.W, env.L, env.B, env.levels
    n_raw = L if mode == "raw_L" else W
    a = s["a"]; K = len(nets); T = len(a)
    q = np.zeros(K); c_prev = np.full(K, 12.0); tot = np.zeros((4, K))
    stdz = (a - MU) / SIGMA
    for t in range(L, T):
        past = np.broadcast_to(stdz[t - n_raw:t], (K, n_raw))
        extra = [q[:, None] / B, (c_prev[:, None] - 12.0) / 4.0]
        if mode == "raw_H":
            extra.append(np.full((K, 1), (s["H_hat"][t] - 0.5) / 0.25))
        elif mode == "raw_stats":
            extra += [np.full((K, 1), s["rho1"][t] / 0.5), np.full((K, 1), (s["cv"][t] - SIGMA / MU) / 0.1)]
        obs = np.clip(np.concatenate([past] + extra, axis=1), -10, 10).astype(np.float32).astype(np.float64)
        act = np.empty(K, dtype=int)
        for k, net in enumerate(nets):
            h = obs[k]
            for i, (Wt, b) in enumerate(net):
                h = Wt @ h + b
                if i < len(net) - 1:
                    h = np.maximum(h, 0)
            act[k] = int(np.argmax(h))
        c = lv[act]
        backlog = q + a[t]
        q_new = backlog - np.minimum(backlog, c)
        drop = np.maximum(0.0, q_new - B)
        q_new = np.minimum(q_new, B)
        tot += np.stack([env.alpha * c + env.beta * q_new + env.gamma_drop * drop, c, q_new, drop])
        q, c_prev = q_new, c
    return dict(zip(("cost", "bw", "queue", "drop"), tot / (T - L)))


def eval_rule(kind, params, s, env_kw):
    kw = dict(fixed_level=params) if kind == "fixed" else dict(tau=params[0], margin=params[1])
    pol = make_policy(kind, **kw)
    env = BandwidthEnv([s], full_episodes=True, seed=0, **env_kw)
    env.reset(); done = False; tot = np.zeros(4); n = 0
    while not done:
        _, _, te, tr, info = env.step(pol(env)); n += 1; done = te or tr
        tot += (info["cost"], info["bw"], info["queue"], info["drop"])
    return dict(zip(("cost", "bw", "queue", "drop"), (tot / n).tolist()))


# ---------------------------------------------------------------- figures
def figures():
    """Draw both figures from the traces and results/real_summary.json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analyze import COLOR, LABEL            # importing analyze also sets fonts and style
    from data import load_banks
    d = json.load(open("results/real_summary.json"))
    fine = [("BC-pAug89", 0.01, "#257de0", "-"), ("BC-pOct89", 0.01, "#257de0", "--"),
            ("BC-Oct89Ext", 1.0, "#f47230", "-"), ("BC-Oct89Ext4", 1.0, "#f47230", "--")]
    x = {n: counts(read_trace(n), dt) for n, dt, _, _ in fine}
    env_s = {n: to_env_series(v) for n, v in x.items()}
    test = load_banks()["test"]
    sim_h = np.concatenate([q["H_hat"][256:] for q in test]); sim_a = np.concatenate([q["a"] for q in test])

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.7))
    for n, dt, c, ls in fine:
        H, ms, v = variance_time_H(x[n])
        ax[0].plot(ms, v, color=c, ls=ls, lw=1.8, label=f"{n}（H ≈ {H:.2f}）")
    mm = np.array([1, 3000]); ax[0].plot(mm, mm ** -1.0, color="#666666", ls=":", lw=1.2, label="無記憶流量（斜率 −1）")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_ylim(1e-3, 1.6)
    ax[0].set_xlabel("聚合長度 m（時槽）"); ax[0].set_ylabel("聚合後變異數／原始變異數")
    ax[0].set_title("(a) 變異數–時間圖", loc="left", fontsize=10.5)
    bins = np.linspace(0.2, 1.4, 49); mid = (bins[1:] + bins[:-1]) / 2
    ax[1].hist(sim_h, bins=bins, density=True, color="#c9c9c9", label="模擬 fGn 測試流量")
    for n, dt, c, ls in fine:
        ax[1].plot(mid, np.histogram(env_s[n]["H_hat"][256:], bins=bins, density=True)[0], color=c, ls=ls, lw=1.8, label=n)
    ax[1].set_xlabel("滾動 Ĥ（最近 256 槽）"); ax[1].set_ylabel("密度")
    ax[1].set_title("(b) agent 看到的 Ĥ", loc="left", fontsize=10.5)
    bins = np.arange(0, 62, 2.0); mid = (bins[1:] + bins[:-1]) / 2
    ax[2].bar(mid, np.histogram(sim_a, bins=bins)[0] / len(sim_a), width=2, color="#c9c9c9", label="模擬 fGn 測試流量")
    for n, dt, c, ls in fine:
        f = np.histogram(env_s[n]["a"], bins=bins)[0] / len(x[n])
        ax[2].plot(mid, np.where(f > 0, f, np.nan), color=c, ls=ls, lw=1.8, label=n)
    ax[2].set_yscale("log"); ax[2].set_ylim(1e-5, 1.5)
    ax[2].set_xlabel("縮放後的每槽到達量"); ax[2].set_ylabel("時槽比例")
    ax[2].set_title("(c) 到達量的分布", loc="left", fontsize=10.5)
    ax[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=5, fontsize=8.5, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("figures/fig10_real_traffic.png", dpi=200); plt.close(fig)

    # cost difference vs group A, paired over seeds; group D is far off the scale on WAN traffic and is given in the table
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    for a_, pre, modes, title in ((ax[0], "BC-p", ["raw_H", "raw_stats", "raw_L"], "區域網路"),
                                  (ax[1], "BC-Oct", ["raw_H", "raw_stats"], "廣域網路（D 組高出 6 到 19，未畫出）")):
        keys = [k for k in d["paired"] if k.startswith(pre)]
        w = 0.8 / len(modes)
        for i, m in enumerate(modes):
            t = [d["paired"][k][m] for k in keys]
            a_.bar(np.arange(len(keys)) + (i - (len(modes) - 1) / 2) * w, [q["diff"] for q in t], w * 0.94,
                   yerr=[q["ci"] for q in t], capsize=3, color=COLOR[m], ecolor="#191919", label=LABEL[m])
        a_.axhline(0, color="#191919", lw=1)
        a_.set_xticks(range(len(keys))); a_.set_xticklabels([f"{k.split('|')[0][3:]}\n{float(k.split('|')[1]):g} 秒／槽" for k in keys], fontsize=9)
        a_.set_title(title, loc="left", fontsize=10.5); a_.grid(axis="x", visible=False)
    ax[0].set_ylabel("相對 A 組的成本變化（負值較好）")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, fontsize=9, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("figures/fig11_real_results.png", dpi=200); plt.close(fig)


def sim_reference():
    """The same statistics for the simulated test traffic, per regime (segments with constant H, >= 600 slots)."""
    from data import load_banks
    b = load_banks(); out = {}
    ms = np.array([1, 2, 4, 8, 16, 32, 64])
    for bank in ("test", "onoff"):
        for lo, name in ((True, "low"), (False, "high")):
            segs, hh = [], []
            for x in b[bank]:
                cut = np.flatnonzero(np.diff(x["H"])) + 1
                segs += [a for a, h in zip(np.split(x["a"], cut), np.split(x["H"], cut)) if len(a) >= 600 and (h[0] < 0.6) == lo]
                hh.append(x["H_hat"][256:][(x["H"][256:] < 0.6) == lo])
            lv = np.mean([[np.log10(a[:len(a) // m * m].reshape(-1, m).mean(1).var() / a.var()) for m in ms] for a in segs], axis=0)
            hh = np.concatenate(hh); allx = np.concatenate(segs)
            out[f"{bank}_{name}"] = dict(n_segments=len(segs), H_vt=float(1 + np.polyfit(np.log10(ms), lv, 1)[0] / 2),
                                         skew=float(stats.skew(allx)), hhat_mean=float(hh.mean()), hhat_p10=float(np.percentile(hh, 10)),
                                         hhat_p90=float(np.percentile(hh, 90)), hhat_frac_below_06=float((hh < 0.6).mean()))
    hh = np.concatenate([x["H_hat"][256:] for x in b["test"]])
    out["test_all"] = dict(hhat_mean=float(hh.mean()), hhat_p10=float(np.percentile(hh, 10)), hhat_p90=float(np.percentile(hh, 90)),
                           hhat_frac_below_06=float((hh < 0.6).mean()))
    return out


def run_series(job):
    """Statistics and evaluation for one trace at one slot length."""
    from train import CFG
    name, dt = job
    base = json.load(open("results/baselines.json"))
    x = counts(read_trace(name), dt)
    s = to_env_series(x)
    st = describe(x)
    st.update(a_min=float(s["a"].min()), a_p99=float(np.percentile(s["a"], 99)), a_max=float(s["a"].max()),
              cv_in_state_p10=float(np.percentile(s["cv"][256:], 10)), cv_in_state_p90=float(np.percentile(s["cv"][256:], 90)))
    dqn = {m: {k: v.tolist() for k, v in eval_dqn_lockstep(load_qnets(m), s, m, CFG).items()} for m in DQN_MODES}
    rules = {k: eval_rule(k, base[k]["params"], s, CFG) for k in RULES}
    return f"{name}|{dt:g}", x, st, dict(dqn=dqn, rules=rules)


def paired(x, y):
    d = np.asarray(x) - np.asarray(y)
    return dict(diff=float(d.mean()), ci=float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))),
                p=float(stats.ttest_rel(x, y).pvalue))


def main():
    from multiprocessing import Pool
    jobs = [(n, dt) for n, (_, dts) in TRACES.items() for dt in dts]
    with Pool(min(len(jobs), max(1, (os.cpu_count() or 2)))) as pool:
        done = pool.map(run_series, jobs, chunksize=1)
    series_stats = {d[0]: d[2] for d in done}
    res = {d[0]: d[3] for d in done}
    tests = {k: {m: paired(r["dqn"][m]["cost"], r["dqn"]["raw"]["cost"]) for m in DQN_MODES[1:]} for k, r in res.items()}
    pooled = {}                      # average over the series of one network type first, then pair over seeds
    for grp, pre in (("LAN", "BC-p"), ("WAN", "BC-Oct")):
        ks = [k for k in res if k.startswith(pre)]
        avg = {m: np.mean([res[k]["dqn"][m]["cost"] for k in ks], axis=0) for m in DQN_MODES}
        pooled[grp] = dict(mean={m: float(v.mean()) for m, v in avg.items()},
                           rules={r: float(np.mean([res[k]["rules"][r]["cost"] for k in ks])) for r in RULES},
                           tests={m: paired(avg[m], avg["raw"]) for m in DQN_MODES[1:]})
    json.dump(dict(series=series_stats, results=res, paired=tests, pooled=pooled, simulated=sim_reference()),
              open("results/real_summary.json", "w"), indent=1, ensure_ascii=False)
    figures()
    for k, st in series_stats.items():
        print(k, {a: round(b, 3) for a, b in st.items()})
        r = res[k]
        for m, v in r["dqn"].items():
            print("   ", m, {a: round(float(np.mean(b)), 3) for a, b in v.items()})
        for m, v in r["rules"].items():
            print("   ", m, {a: round(b, 3) for a, b in v.items()})
    print(json.dumps(pooled, indent=1))


if __name__ == "__main__":
    figures() if "--figures" in sys.argv else main()
