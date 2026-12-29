"""Train every experiment group with several seeds, a few runs in parallel (works on Windows, macOS and Linux).

examples
  python run_all.py                                   # main experiment: 5 groups x 5 seeds, 500k steps each
  python run_all.py --jobs 4                          # 4 runs at a time (one CPU core per run)
  python run_all.py --modes raw_H --seeds 0 1 2 --config v1 --outdir results/v1_500k
                                                      # first-version settings, for the stability comparison (Fig. 7)
Runs whose result file already exists are skipped, so an interrupted sweep can simply be restarted.
"""
import argparse, itertools, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

MODES = ["raw", "raw_H", "raw_stats", "raw_L", "raw_trueH"]


def run_one(mode, seed, steps, outdir, config, log):
    if os.path.exists(os.path.join(outdir, f"{mode}_s{seed}.json")):
        return f"skip {mode} seed {seed} (already done)"
    env = dict(os.environ, OUTDIR=outdir)
    if config:
        env["CONFIG"] = config
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run([sys.executable, "train.py", mode, str(seed), str(steps)], env=env, stdout=f, stderr=subprocess.STDOUT)
    return f"{'done' if r.returncode == 0 else 'FAILED'} {mode} seed {seed}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--jobs", type=int, default=2, help="runs in parallel (about one CPU core each)")
    p.add_argument("--outdir", default="results")
    p.add_argument("--config", default=None, choices=[None, "v1"], help="v1 = first-version DQN settings")
    a = p.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(a.outdir, exist_ok=True)
    log = os.path.join(a.outdir, "train.log")
    jobs = [(m, s) for s, m in itertools.product(a.seeds, a.modes)]       # seed-major: partial results stay balanced
    print(f"{len(jobs)} runs, {a.jobs} at a time, log: {log}", flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for msg in ex.map(lambda j: run_one(j[0], j[1], a.steps, a.outdir, a.config, log), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
