"""End-to-end: how many directions does a *test* need?

Everything else in the paper is a variance.  This script closes the loop to a
decision.  It runs the two-sample energy permutation test at a fixed alternative
and a fixed sample size, and asks the only question a user has:

    how many directions ``n`` before the projected test is as powerful as the
    exact ``O(m^2)`` test -- and how many more does that take with random
    directions than with a certified design?

The theory predicts the answer.  The variance of the projected statistic is
``Var_iid / Var_design ~ (pi - 2)/(pi - 3) = 8.06`` times smaller at ``n = p``,
so random directions should need roughly eight times as many to buy the same
power.  That constant is derived from a spherical harmonic expansion and has
nothing to do with testing; if it shows up in a power curve, the chain from
kernel energy to decision holds.

The alternative is a scale mixture with **matched mean and covariance**:

    Y = S Z,   Z ~ N(0, I_p),   S^2 = 1 +- c  with probability 1/2 each,

so ``E Y = 0`` and ``Cov Y = I_p`` exactly, for every ``c``.  A test built on the
first two moments has no power against it at any sample size; an omnibus
distance-based test does.  That is the regime the method is for.

Outputs ``results/power_table.csv`` and ``results/figures/power_vs_n.pdf``;
``summarize_power.py`` then derives ``results/power_summary.csv`` from the table.
"""

from __future__ import annotations

import csv
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib                                             # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                               # noqa: E402

from projdesign.core import randomized_variance, randomized_variance_iid  # noqa: E402
from projdesign.designs import iid_uniform                    # noqa: E402
from projdesign.library import best_design, load              # noqa: E402
from projdesign.testing import permutation_test               # noqa: E402

P = 20
M = 250                      # per group
N_PERM = 199
ALPHA = 0.05
N_REP = 500
N_GRID = [5, 10, 20, 40, 80, 160]
RNG_SEED = 20260806


# ---------------------------------------------------------------------------

def sampler_factory(p: int, m: int, c: float):
    """X ~ N(0, I); Y = S Z with S^2 = 1 +- c.  Matched mean and covariance."""
    def sample(rng):
        X = rng.normal(size=(m, p))
        Z = rng.normal(size=(m, p))
        S = np.sqrt(1.0 + c * rng.choice([-1.0, 1.0], size=(m, 1)))
        return X, S * Z
    return sample


@lru_cache(maxsize=None)
def get_design(n: int, p: int):
    """Library entry if we ship one, otherwise built on demand.  Cached: a design
    is a fixed asset, and rebuilding it inside a replication loop would confound
    the timings the experiment is there to measure."""
    try:
        return load(n, p)
    except FileNotFoundError:
        return best_design(n, p, n_restarts=4, n_iter=1800)[0]


def run(method: str, n: int, p: int, c: float, n_rep: int, seed: int) -> tuple[float, float]:
    """Rejection rate and mean wall-clock seconds per test."""
    rng = np.random.default_rng(seed)
    sample = sampler_factory(p, M, c)
    U = get_design(n, p) if method == "design" else None
    hits, t0 = 0, time.time()
    for _ in range(n_rep):
        X, Y = sample(rng)
        if method == "exact":
            res = permutation_test(X, Y, rng, U=None, n_perm=N_PERM, alpha=ALPHA)
        elif method == "design":
            res = permutation_test(X, Y, rng, U=U, n_perm=N_PERM, alpha=ALPHA)
        else:                                    # fresh i.i.d. directions each replication
            Ui = iid_uniform(p, n, seed=int(rng.integers(2 ** 62)))
            res = permutation_test(X, Y, rng, U=Ui, n_perm=N_PERM, alpha=ALPHA)
        hits += res["reject"]
    return hits / n_rep, (time.time() - t0) / n_rep


def calibrate(p: int, target: float = 0.80, seed: int = 1) -> float:
    """Pick ``c`` so the exact test has power near ``target`` -- the informative regime.

    Too easy and every method saturates at 1; too hard and every method sits at
    the nominal level.  Either way the comparison would say nothing.
    """
    lo, hi = 0.05, 0.95
    for _ in range(6):
        mid = 0.5 * (lo + hi)
        pw, _ = run("exact", 0, p, mid, 150, seed)
        print(f"    calibrate c={mid:.3f} -> exact power {pw:.3f}")
        if pw < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    print(f"p = {P}, m = {M} per group, {N_PERM} permutations, alpha = {ALPHA}, "
          f"{N_REP} replications")
    print("  calibrating the alternative so the exact test sits near power 0.80")
    c = calibrate(P)
    print(f"  using c = {c:.4f}\n")

    rows = []

    size, _ = run("exact", 0, P, 0.0, N_REP, RNG_SEED + 99)
    print(f"  size check (c = 0): exact test rejects {size:.3f} at alpha {ALPHA}")
    rows.append({"method": "exact", "n": 0, "c": 0.0, "power": size, "sec_per_test": 0.0,
                 "var_ratio_theory": np.nan})

    pw_exact, t_exact = run("exact", 0, P, c, N_REP, RNG_SEED)
    print(f"  exact test: power {pw_exact:.3f}, {1e3 * t_exact:.1f} ms/test\n")
    rows.append({"method": "exact", "n": 0, "c": c, "power": pw_exact,
                 "sec_per_test": t_exact, "var_ratio_theory": np.nan})

    for n in N_GRID:
        for method in ("design", "iid"):
            pw, t = run(method, n, P, c, N_REP, RNG_SEED + n)
            U = get_design(n, P)
            vr = randomized_variance_iid(n, P) / randomized_variance(U)
            rows.append({"method": method, "n": n, "c": c, "power": pw,
                         "sec_per_test": t,
                         "var_ratio_theory": vr if method == "design" else 1.0})
            tag = f"   (theory Var gain {vr:.2f})" if method == "design" else ""
            print(f"  n = {n:4d}  {method:7s}  power {pw:.3f}  "
                  f"{1e3 * t:6.1f} ms/test{tag}")
        # size, once per n, on the design -- validity must not depend on it
        s_d, _ = run("design", n, P, 0.0, 300, RNG_SEED + 500 + n)
        rows.append({"method": "design-size", "n": n, "c": 0.0, "power": s_d,
                     "sec_per_test": 0.0, "var_ratio_theory": np.nan})
        print(f"           size at c = 0: {s_d:.3f}")

    with open(ROOT / "results" / "power_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # --- how many directions to reach 95% of the exact test's power ------------
    def n_needed(method: str, frac: float = 0.95) -> float:
        """Smallest ``n`` reaching ``frac`` of the exact test's power, log-interpolated.

        The power curve is estimated, so it need not be exactly monotone; the
        running maximum is used so that a single downward wiggle cannot push the
        crossing to the right.  Returns nan if the grid never reaches the target,
        which is itself a reportable outcome.
        """
        pts = sorted([(r["n"], r["power"]) for r in rows if r["method"] == method])
        ys, run = [], 0.0
        for n0, y0 in pts:
            run = max(run, y0)
            ys.append((n0, run))
        target = frac * pw_exact
        if ys[0][1] >= target:
            return float(ys[0][0])
        for (n0, y0), (n1, y1) in zip(ys, ys[1:]):
            if y0 < target <= y1:
                w = (target - y0) / (y1 - y0)
                return float(np.exp(np.log(n0) + w * (np.log(n1) - np.log(n0))))
        return float("nan")

    def n_iid_matching(power_target: float) -> float:
        """Smallest i.i.d. ``n`` reaching a given power, log-interpolated."""
        pts = sorted([(r["n"], r["power"]) for r in rows if r["method"] == "iid"])
        ys, run = [], 0.0
        for n0, y0 in pts:
            run = max(run, y0)
            ys.append((n0, run))
        if ys[0][1] >= power_target:
            return float(ys[0][0])
        for (n0, y0), (n1, y1) in zip(ys, ys[1:]):
            if y0 < power_target <= y1:
                w = (power_target - y0) / (y1 - y0)
                return float(np.exp(np.log(n0) + w * (np.log(n1) - np.log(n0))))
        return float("nan")

    nd, ni = n_needed("design"), n_needed("iid")
    vr = randomized_variance_iid(P, P) / randomized_variance(get_design(P, P))
    print(f"\n  directions needed for 95% of the exact test's power:")
    print(f"    certified design : {nd:.1f}")
    print(f"    i.i.d. directions: {ni:.1f}")
    print(f"    ratio            : {ni / nd:.2f}   (variance theory predicts {vr:.2f})")

    # The cleaner statistic: how many random directions match the design at n = p?
    pw_at_p = next((r["power"] for r in rows
                    if r["method"] == "design" and r["n"] == P), float("nan"))
    n_match = n_iid_matching(pw_at_p)
    print(f"\n  design at n = p = {P} has power {pw_at_p:.3f};")
    print(f"  i.i.d. directions reach it at n = {n_match:.0f}, "
          f"a ratio of {n_match / P:.2f} against a variance ratio of {vr:.2f}")

    # results/power_summary.csv is written by scripts/summarize_power.py, which
    # recomputes these statistics from power_table.csv in milliseconds.  Keeping
    # one producer avoids the two files disagreeing about what was measured.
    print("\n  run scripts/summarize_power.py for results/power_summary.csv")

    # --- figure ---------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for method, style in (("design", dict(marker="o", color="C0")),
                          ("iid", dict(marker="s", color="C1"))):
        pts = sorted([(r["n"], r["power"]) for r in rows if r["method"] == method])
        ax.plot([q[0] for q in pts], [q[1] for q in pts],
                label="certified design" if method == "design" else "i.i.d. directions",
                **style)
    ax.axhline(pw_exact, ls="--", color="k", lw=1,
               label=f"exact $O(m^2)$ test ({pw_exact:.2f})")
    ax.axhline(ALPHA, ls=":", color="grey", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("number of directions $n$")
    ax.set_ylabel(f"power at $\\alpha={ALPHA}$")
    ax.set_title(f"$p={P}$, $m={M}$ per group, matched mean and covariance")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "results" / "figures" / "power_vs_n.pdf")
    print("\n  wrote results/power_table.csv, results/figures/power_vs_n.pdf")


if __name__ == "__main__":
    main()
