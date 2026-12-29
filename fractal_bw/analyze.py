"""Aggregate results and draw the report figures (results/*.json -> figures/*.png, results/summary.json)."""
import glob, json, logging, os, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy import stats

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silence "font not found" for fallback fonts

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f and "Regular" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "Microsoft JhengHei", "PingFang TC", "Heiti TC", "DejaVu Sans"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8})

MODES = ["raw", "raw_H", "raw_stats", "raw_L", "raw_trueH"]
LABEL = {"raw": "A 只看最近 8 槽", "raw_H": "B ＋Ĥ（碎形特徵）", "raw_stats": "C ＋自相關與變異係數",
         "raw_L": "D 直接看最近 256 槽", "raw_trueH": "E ＋真實 H（上限）"}
COLOR = {"raw": "#257de0", "raw_H": "#f47230", "raw_stats": "#00b894", "raw_L": "#f2a600", "raw_trueH": "#ee7fac"}
BLABEL = {"random": "隨機", "fixed": "固定頻寬", "queue": "依佇列門檻", "movavg": "移動平均預測",
          "ewma": "EWMA 預測", "hhat_lp": "Ĥ 線性預測（手寫碎形規則）", "oracle_lp": "真實 H 線性預測"}
os.makedirs("figures", exist_ok=True)


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def load_runs(prefix=""):
    runs = {}
    for m in MODES:
        files = sorted(glob.glob(f"results/{prefix}{m}_s[0-9]*.json"))
        runs[m] = [json.load(open(f)) for f in files]
    return runs


def summarize(runs, base):
    out = {"dqn": {}, "baselines": {}}
    for m, rs in runs.items():
        if not rs:
            continue
        d = {}
        for split in ("test", "onoff"):
            for k in rs[0][split]:
                v = [r[split][k] for r in rs]
                d[f"{split}_{k}"] = dict(mean=float(np.mean(v)), ci=ci95(v), values=v)
        d["n_seeds"] = len(rs)
        d["train_time_mean_s"] = float(np.mean([r["train_time"] for r in rs]))
        out["dqn"][m] = d
    for k, v in base.items():
        out["baselines"][k] = {f"{s}_{kk}": vv for s in ("test", "onoff") for kk, vv in v[s].items()}
        out["baselines"][k]["params"] = v["params"]
    # paired comparisons over seeds (same seeds for every mode)
    tests = {}
    for a, b in [("raw_H", "raw"), ("raw_H", "raw_stats"), ("raw_H", "raw_L"), ("raw_trueH", "raw_H")]:
        if runs.get(a) and runs.get(b) and len(runs[a]) == len(runs[b]) and len(runs[a]) > 1:
            x = np.array([r["test"]["cost"] for r in runs[a]]); y = np.array([r["test"]["cost"] for r in runs[b]])
            t, p = stats.ttest_rel(x, y)
            tests[f"{a}_vs_{b}"] = dict(diff=float((x - y).mean()), ci=ci95(x - y), p=float(p))
    out["paired_tests"] = tests
    return out


def fig_traffic(banks):
    s = banks["test"][0]
    t = np.arange(len(s["a"]))
    fig, ax = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    ax[0].plot(t, s["a"], color="#257de0", lw=0.5)
    ax[0].set_ylabel("到達封包數／槽")
    hi = s["H"] > 0.6
    for a_ in ax:
        starts = np.flatnonzero(np.diff(np.r_[0, hi.astype(int), 0]) == 1)
        ends = np.flatnonzero(np.diff(np.r_[0, hi.astype(int), 0]) == -1)
        for st, en in zip(starts, ends):
            a_.axvspan(st, en, color="#f47230", alpha=0.08, lw=0)
    ax[1].plot(t, s["H"], color="#191919", lw=1.5, label="真實 H")
    ax[1].plot(t[256:], s["H_hat"][256:], color="#f47230", lw=1.2, label="DFA 估計 Ĥ（L = 256）")
    ax[1].set_ylabel("Hurst 指數"); ax[1].set_xlabel("時槽")
    ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=2)
    ax[0].set_title("測試流量範例：淺橘底為 H = 0.85 的長記憶時段", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig("figures/fig1_traffic.png", dpi=200); plt.close(fig)


def fig_hhat_hist(banks):
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    for a_, name, title in zip(ax, ["test", "onoff"], ["fGn 流量", "Pareto ON/OFF 流量"]):
        hh = np.concatenate([s["H_hat"][256:] for s in banks[name]])
        ht = np.concatenate([s["H"][256:] for s in banks[name]])
        bins = np.linspace(0.2, 1.3, 45)
        a_.hist(hh[ht < 0.6], bins=bins, color="#257de0", alpha=0.75, label="H = 0.5 時段", density=True)
        a_.hist(hh[ht >= 0.6], bins=bins, color="#f47230", alpha=0.75, label="H = 0.85 時段", density=True)
        a_.set_title(title, loc="left", fontsize=11); a_.set_xlabel("Ĥ")
    ax[0].set_ylabel("密度"); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig("figures/fig2_hhat_hist.png", dpi=200); plt.close(fig)


def fig_curves(runs, base):
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in MODES:
        rs = runs[m]
        if not rs:
            continue
        steps = np.array([c[0] for c in rs[0]["curve"]])
        C = np.array([[c[1] for c in r["curve"]] for r in rs])
        mu, sd = C.mean(0), C.std(0)
        ax.plot(steps / 1000, mu, color=COLOR[m], lw=2, label=LABEL[m])
        ax.fill_between(steps / 1000, mu - sd, mu + sd, color=COLOR[m], alpha=0.12, lw=0)
    ax.set_ylim(13.2, 16.5)
    ax.set_xlabel("訓練步數（千步）"); ax.set_ylabel("驗證集平均成本／槽（越低越好）")
    ax.set_title("DQN 學習曲線（5 個 seed 平均，陰影為 ±1 標準差）", loc="left", fontsize=11)
    ax.legend(frameon=False, ncol=2, fontsize=9)
    fig.tight_layout(); fig.savefig("figures/fig3_curves.png", dpi=200); plt.close(fig)


def fig_bars(summ):
    items = []
    for k in ["fixed", "queue", "ewma", "hhat_lp", "oracle_lp"]:
        b = summ["baselines"][k]
        items.append((BLABEL[k], b["test_cost"], 0.0, "#b3b3b3"))
    for m in MODES:
        if m in summ["dqn"]:
            d = summ["dqn"][m]["test_cost"]
            items.append(("DQN " + LABEL[m], d["mean"], d["ci"], COLOR[m]))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    y = np.arange(len(items))[::-1]
    for yi, (lab, v, e, c) in zip(y, items):
        ax.barh(yi, v - 10.0, color=c, height=0.62, xerr=e if e else None, ecolor="#191919", capsize=3)
        ax.text(v - 10.0 + max(e, 0) + 0.04, yi, f"{v:.2f}", va="center", fontsize=9, color="#191919")
    ax.set_yticks(y); ax.set_yticklabels([i[0] for i in items], fontsize=9)
    ax.set_xlabel("測試集平均成本／槽 − 10（10 是平均流量，無法避免的部分）")
    ax.set_xlim(0, max(i[1] for i in items) - 10 + 0.8)
    ax.set_title("各方法在 fGn 測試流量的表現（越短越好，誤差線為 95% 信賴區間）", loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig("figures/fig4_bars.png", dpi=200); plt.close(fig)


def fig_regime(summ):
    """Paired cost difference vs group A (same seed), per regime."""
    others = [m for m in MODES if m != "raw" and m in summ["dqn"]]
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2), sharey=True)
    for a_, reg, title in zip(ax, ["lowH", "highH"], ["H = 0.5 時段（無記憶）", "H = 0.85 時段（長記憶）"]):
        base = np.array(summ["dqn"]["raw"][f"test_cost_{reg}"]["values"])
        for i, m in enumerate(others):   # B, C, D, E from top (axis inverted below)
            d = np.array(summ["dqn"][m][f"test_cost_{reg}"]["values"]) - base
            a_.barh(i, d.mean(), xerr=ci95(d), color=COLOR[m], height=0.6, capsize=3, ecolor="#191919")
            a_.text(d.mean() + (ci95(d) + 0.02) * np.sign(d.mean() or 1), i, f"{d.mean():+.3f}",
                    va="center", ha="left" if d.mean() > 0 else "right", fontsize=9)
        a_.axvline(0, color="#191919", lw=1)
        a_.set_yticks(range(len(others))); a_.set_yticklabels([LABEL[m] for m in others], fontsize=9)
        a_.set_xlim(-0.48, 0.62)
        a_.set_title(title, loc="left", fontsize=11); a_.grid(axis="y", visible=False)
        a_.set_xlabel("相對 A 組的成本變化（負值代表較好）")
    ax[0].invert_yaxis()                    # shared y axis: invert once so B is on top
    fig.tight_layout(); fig.savefig("figures/fig5_regime.png", dpi=200); plt.close(fig)


def _rollout(model, s, obs_mode, t_end):
    from env import BandwidthEnv
    from train import CFG
    env = BandwidthEnv([s], obs_mode=obs_mode, full_episodes=True, **CFG)
    obs, _ = env.reset(); bws = []
    while env.t < t_end:
        act, _ = model.predict(obs, deterministic=True)
        obs, _, te, tr, info = env.step(act); bws.append(info["bw"])
    return np.array(bws)          # bws[i] is the bandwidth used in slot 256 + i


def fig_behavior(banks):
    """Seed-0 agents A and B on one test series: a long-memory window and a memoryless window."""
    from stable_baselines3 import DQN
    s = banks["test"][0]
    wins = [((2230, 2430), "H = 0.85 時段（長記憶）"), ((1300, 1500), "H = 0.5 時段（無記憶）")]
    t_end = max(w[0][1] for w in wins)
    bw = {m: _rollout(DQN.load(f"results/{m}_s0.zip", device="cpu"), s, m, t_end) for m in ["raw", "raw_H"]}
    fig, ax = plt.subplots(2, 2, figsize=(9, 4.6), sharey=True)
    for col, ((t0, t1), title) in enumerate(wins):
        t = np.arange(t0, t1)
        for row, m in enumerate(["raw", "raw_H"]):
            a_ = ax[row, col]
            a_.plot(t, s["a"][t0:t1], color="#9c9c9c", lw=0.9, label="到達量")
            a_.step(t, bw[m][t0 - 256:t1 - 256], where="post", color=COLOR[m], lw=1.3, label="分配頻寬")
            a_.set_title(f"{title}　DQN {LABEL[m]}", loc="left", fontsize=9.5)
            if col == 0:
                a_.set_ylabel("封包數／槽")
    h_, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax[1, 0].set_xlabel("時槽"); ax[1, 1].set_xlabel("時槽")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("figures/fig6_behavior.png", dpi=200); plt.close(fig)


def behavior_stats(banks, n_series=4):
    """Per group and regime: correlation between allocated bandwidth and actual arrivals (all seeds)."""
    from stable_baselines3 import DQN
    out = {}
    for m in MODES:
        vals = {"lowH": [], "highH": [], "switch": []}
        for f in sorted(glob.glob(f"results/{m}_s[0-9]*.zip")):
            model = DQN.load(f, device="cpu")
            for s in banks["test"][:n_series]:
                bw = _rollout(model, s, m, len(s["a"]))
                a = s["a"][256:256 + len(bw)]; h = s["H"][256:256 + len(bw)]
                for name, mask in (("lowH", h < 0.6), ("highH", h >= 0.6)):
                    vals[name].append(np.corrcoef(bw[mask], a[mask])[0, 1])
                vals["switch"].append(np.abs(np.diff(bw)).mean())
        out[m] = {k: float(np.mean(v)) for k, v in vals.items()}
    return out


def fig_stability():
    """First-version vs final DQN settings for group B: same 500k steps, same 20k evaluation interval, seeds 0-2."""
    cfgs = [("results/v1_500k/raw_H_s{}.json", "第一版：固定學習率、γ = 0.95", "#9c9c9c"),
            ("results/raw_H_s{}.json", "最終版：學習率遞減、γ = 0.9", "#f47230")]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    stats_out = {}
    for pat, lab, c in cfgs:
        curves = [json.load(open(pat.format(sd)))["curve"] for sd in range(3) if os.path.exists(pat.format(sd))]
        if not curves:
            continue
        steps = np.array([x[0] for x in curves[0]]) / 1000
        C = np.array([[x[1] for x in cu] for cu in curves])
        for row in C:
            ax.plot(steps, row, color=c, lw=0.8, alpha=0.35)
        ax.plot(steps, C.mean(0), color=c, lw=2.2, label=lab + "（粗線為 3 個種子平均）")
        jump = np.abs(np.diff(C, axis=1))
        late = steps[1:] > 300
        stats_out[lab] = dict(jump_early=float(jump[:, ~late].mean()), jump_late=float(jump[:, late].mean()),
                              final_val=float(C[:, -1].mean()))
    ax.set_ylim(13.7, 14.8)
    ax.axvspan(300, 500, color="#e6e6e6", alpha=0.5, lw=0)
    ax.set_xlabel("訓練步數（千步）"); ax.set_ylabel("驗證集平均成本／槽")
    ax.set_title("B 組在兩種訓練設定下的學習曲線（同樣 50 萬步、每 2 萬步評估一次）", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); fig.savefig("figures/fig7_stability.png", dpi=200); plt.close(fig)
    return stats_out


if __name__ == "__main__":
    banks = pickle.load(open("results/banks.pkl", "rb"))
    base = json.load(open("results/baselines.json"))
    runs = load_runs()
    summ = summarize(runs, base)
    json.dump(summ, open("results/summary.json", "w"), indent=1)
    fig_traffic(banks); fig_hhat_hist(banks); fig_curves(runs, base); fig_bars(summ); fig_regime(summ); fig_behavior(banks); fig_stability()
    for m, d in summ["dqn"].items():
        print(f"{m:10s} n={d['n_seeds']} test {d['test_cost']['mean']:.3f}±{d['test_cost']['ci']:.3f} "
              f"low {d['test_cost_lowH']['mean']:.3f} high {d['test_cost_highH']['mean']:.3f} "
              f"onoff {d['onoff_cost']['mean']:.3f}±{d['onoff_cost']['ci']:.3f}")
    for k, v in summ["baselines"].items():
        print(f"{k:10s} test {v['test_cost']:.3f} low {v['test_cost_lowH']:.3f} high {v['test_cost_highH']:.3f} onoff {v['onoff_cost']:.3f}")
    print(json.dumps(summ["paired_tests"], indent=1))
    bs = behavior_stats(banks)
    summ["behavior"] = bs
    json.dump(summ, open("results/summary.json", "w"), indent=1)
    for m, v in bs.items():
        print(m, {k: round(x, 3) for k, x in v.items()})
