"""Generate (once) and load the fixed traffic banks used by every experiment."""
import os, pickle
from env import make_bank

PATH = "results/banks.pkl"
T = 6000


def load_banks():
    if os.path.exists(PATH):
        with open(PATH, "rb") as f:
            return pickle.load(f)
    banks = dict(
        train=make_bank(64, T, seed=1),               # fGn, H switches 0.5 <-> 0.85
        val=make_bank(2, 2000, seed=4),               # small set for learning curves
        test=make_bank(32, T, seed=2),                # held-out fGn traffic
        onoff=make_bank(16, T, seed=3, kind="onoff"),  # Pareto ON/OFF traffic (generalisation)
    )
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, "wb") as f:
        pickle.dump(banks, f)
    return banks


if __name__ == "__main__":
    import time
    t0 = time.time()
    b = load_banks()
    print({k: len(v) for k, v in b.items()}, f"{time.time() - t0:.1f}s")
