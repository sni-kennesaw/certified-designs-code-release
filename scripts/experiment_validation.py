"""Simulation model validation: does the model's output match the system's?

The setting is the one a simulation analyst is actually in.  A ``J``-station
tandem queue stands for the real system; a candidate simulation model gets one
service rate wrong by a factor ``1 + eps``.  Each replication yields a vector of
per-station sojourn times, so validation is a multivariate two-sample problem
with heavy tails, strong cross-station dependence and no parametric form -- and
the analyst must run it for many candidate models, each by permutation.

The comparison is between four ways to run that test:

    exact      the Euclidean energy statistic, O(m^2 p) to build and O(m^2) per
               permutation -- the gold standard, and the thing being replaced
    design     n directions from the certified library, freshly rotated
    iid        n i.i.d. uniform directions -- the standard practice
    iid x k    i.i.d. directions at k = 2, 4 and 8 times the budget; eight is
               the count the variance theory says is needed to match the design

What is reported is power against ``eps`` -- the probability the analyst
correctly rejects a mis-specified model -- together with the wall clock.  Size at
``eps = 0`` is reported too: it must sit at the nominal level for every method,
because a permutation test is exact for any design.

Outputs ``results/validation_{table,cost}.csv`` and ``results/figures/validation_power.pdf``.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib                                             # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                               # noqa: E402

from projdesign.designs import iid_uniform                    # noqa: E402
from projdesign.library import best_design, load              # noqa: E402
from projdesign.queueing import tandem_shifts, utilisation    # noqa: E402
from projdesign.testing import permutation_test               # noqa: E402

J = 10                       # stations  ->  p = 10
LAM = 1.0
MU0 = 1.25                   # rho = 0.8 at every station
SHIFT = 60                   # jobs per terminating shift
M = 200                      # independent shifts per group
N_PERM = 199
ALPHA = 0.05
N_REP = 300
EPS_GRID = [0.0, 0.03, 0.06, 0.09, 0.12, 0.16]
N_DIRS = J                   # n = p, the recommended budget
SEED = 20260806


def get_design(n: int, p: int):
    try:
        return load(n, p)
    except FileNotFoundError:
        return best_design(n, p, n_restarts=4, n_iter=1800)[0]


def make_pair(rng: np.random.Generator, eps: float):
    """One replication: `real system` output and `candidate model` output.

    Each group is ``M`` independent terminating shifts, so the pooled sample is
    exchangeable under ``eps = 0`` and the permutation null is exactly correct.
    """
    mu_true = np.full(J, MU0)
    mu_model = mu_true.copy()
    mu_model[0] = MU0 * (1.0 + eps)          # first-station rate mis-specified
    X = tandem_shifts(M, SHIFT, LAM, mu_true, rng)
    Y = tandem_shifts(M, SHIFT, LAM, mu_model, rng)
    return X, Y


IID_MULTIPLES = {"iid": 1, "iid2": 2, "iid4": 4, "iid8": 8}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--power-only", action="store_true",
                    help="rerun the power table only; leave the timing study "
                         "(validation_cost.csv) as it is")
    args = ap.parse_args()
    print(f"tandem queue: J = {J} stations, lambda = {LAM}, mu = {MU0} "
          f"(rho = {utilisation(LAM, np.full(J, MU0))[0]:.2f})")
    print(f"m = {M} vectors per group, {N_PERM} permutations, alpha = {ALPHA}, "
          f"{N_REP} replications\n")

    U_des = get_design(N_DIRS, J)
    methods = [("exact", None), ("design", U_des),
               ("iid", None), ("iid2", None), ("iid4", None), ("iid8", None)]
    rows = []

    for eps in EPS_GRID:
        line = {"eps": eps}
        for name, U in methods:
            rng = np.random.default_rng(SEED + int(1000 * eps))
            hits, t0 = 0, time.time()
            for _ in range(N_REP):
                X, Y = make_pair(rng, eps)
                if name == "exact":
                    res = permutation_test(X, Y, rng, U=None, n_perm=N_PERM, alpha=ALPHA)
                elif name == "design":
                    res = permutation_test(X, Y, rng, U=U, n_perm=N_PERM, alpha=ALPHA)
                else:
                    k = IID_MULTIPLES[name] * N_DIRS
                    Ui = iid_uniform(J, k, seed=int(rng.integers(2 ** 62)))
                    res = permutation_test(X, Y, rng, U=Ui, n_perm=N_PERM, alpha=ALPHA)
                hits += res["reject"]
            line[name] = hits / N_REP
            line[f"{name}_ms"] = 1e3 * (time.time() - t0) / N_REP
        rows.append(line)
        print(f"  eps = {eps:.2f}:  exact {line['exact']:.3f}  "
              f"design {line['design']:.3f}  iid {line['iid']:.3f}  "
              f"iid x2 {line['iid2']:.3f}  iid x4 {line['iid4']:.3f}  "
              f"iid x8 {line['iid8']:.3f}")

    with open(ROOT / "results" / "validation_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    plot_power(rows)
    if args.power_only:
        print("\nwrote results/validation_table.csv, "
              "results/figures/validation_power.pdf (timing study skipped)")
        return

    # --- what the substitution costs, as the study grows ----------------------
    # A validation study is not one test.  It is one test per candidate model,
    # and the per-test cost is what decides how many candidates can be screened.
    print("\n  cost of one permutation test as the sample grows "
          f"({N_PERM} permutations):")
    print(f"   {'m/group':>9} {'exact (ms)':>12} {'design (ms)':>13} {'speed-up':>10}")
    cost = []
    for m in (200, 1000, 4000):
        rng = np.random.default_rng(SEED)
        mu_t = np.full(J, MU0)
        X = tandem_shifts(m, SHIFT, LAM, mu_t, rng)
        Y = tandem_shifts(m, SHIFT, LAM, mu_t, rng)
        reps = 5 if m <= 1000 else 2
        t0 = time.time()
        for _ in range(reps):
            permutation_test(X, Y, rng, U=None, n_perm=N_PERM, alpha=ALPHA)
        te = 1e3 * (time.time() - t0) / reps
        t0 = time.time()
        for _ in range(reps):
            permutation_test(X, Y, rng, U=U_des, n_perm=N_PERM, alpha=ALPHA)
        td = 1e3 * (time.time() - t0) / reps
        print(f"   {m:9d} {te:12.0f} {td:13.1f} {te / td:9.1f}x")
        cost.append({"m_per_group": m, "exact_ms": te, "design_ms": td,
                     "speedup": te / td})
    with open(ROOT / "results" / "validation_cost.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cost[0].keys()))
        w.writeheader()
        w.writerows(cost)
    print("\nwrote results/validation_table.csv, results/validation_cost.csv, "
          "results/figures/validation_power.pdf")


def plot_power(rows: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    styles = {"exact": ("k--", "exact $O(m^2)$ statistic"),
              "design": ("C0-o", f"certified design, $n={N_DIRS}$"),
              "iid": ("C1-s", f"i.i.d. directions, $n={N_DIRS}$"),
              "iid2": ("C3-v", f"i.i.d. directions, $n={2 * N_DIRS}$"),
              "iid4": ("C4-d", f"i.i.d. directions, $n={4 * N_DIRS}$"),
              "iid8": ("C2-^", f"i.i.d. directions, $n={8 * N_DIRS}$")}
    for key, (st, lab) in styles.items():
        ax.plot([r["eps"] for r in rows], [r[key] for r in rows], st, label=lab, lw=1.4)
    ax.axhline(ALPHA, ls=":", color="grey", lw=1)
    ax.set_xlabel(r"service-rate mis-specification $\varepsilon$")
    ax.set_ylabel(f"power at $\\alpha={ALPHA}$")
    ax.set_title(f"validating a {J}-station tandem queue, $m={M}$ per group")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "results" / "figures" / "validation_power.pdf")


if __name__ == "__main__":
    main()
