"""Why the direction ratio is not always the variance ratio.

The variance identity says a certified design at ``n = p`` has ``8.06`` times
less variance than ``n`` i.i.d. directions.  It does *not* say a test needs eight
times fewer directions, and in general it will not, because the statistic
carries two independent sources of noise:

    Var(projected statistic) = Var_sampling  +  Var_design ,

and a design only touches the second.  When sampling noise dominates -- large
``m``, weak alternative -- even a perfect design changes the total very little and
the direction ratio collapses towards one.  When design noise dominates, the
ratio approaches the variance ratio.  Everything between is the honest answer,
and which regime a user is in is measurable.

This script measures it.  For each ``n`` it separates

    Var_design    : fixed data, fresh Haar rotations
    Var_sampling  : fresh data, one fixed rotation  (minus the design part)

by direct simulation, and reports the fraction of total variance the design is
in a position to remove.  That fraction is what turns a variance ratio into a
direction ratio, and it explains the difference between the two end-to-end
studies in Sections 5.2 and 5.3 without appeal to anything but arithmetic.

Outputs ``results/decomposition.csv``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from projdesign.core import C_unbiased, randomized_variance, randomized_variance_iid  # noqa: E402
from projdesign.designs import iid_uniform                            # noqa: E402
from projdesign.estimators import energy_distance_exact, random_rotation  # noqa: E402
from projdesign.library import best_design, load                      # noqa: E402
from projdesign.testing import projected_energy_permutations          # noqa: E402

SETTINGS = [
    ("two-sample test", 20, 250, 0.6477),
    ("queue validation", 10, 200, None),
]
N_GRID = [10, 20, 40, 80]
N_DATA = 120          # independent data sets
N_ROT = 300           # rotations per data set


def get_design(n: int, p: int):
    try:
        return load(n, p)
    except FileNotFoundError:
        return best_design(n, p, n_restarts=4, n_iter=1500)[0]


def scale_mixture(rng, m, p, c):
    X = rng.normal(size=(m, p))
    Z = rng.normal(size=(m, p))
    S = np.sqrt(1.0 + c * rng.choice([-1.0, 1.0], size=(m, 1)))
    return X, S * Z


def queue_pair(rng, m, p):
    from projdesign.queueing import tandem_shifts
    mu = np.full(p, 1.25)
    return (tandem_shifts(m, 60, 1.0, mu, rng),
            tandem_shifts(m, 60, 1.0, mu * np.array([1.09] + [1.0] * (p - 1)), rng))


def stat_values(X, Y, U, rots, rng):
    """Projected statistic under ``rots`` fresh rotations, on fixed data."""
    m1, m2 = X.shape[0], Y.shape[0]
    Z = np.vstack([X, Y])
    L = np.zeros((1, m1 + m2))
    L[0, :m1] = 1.0
    p, n = U.shape
    out = np.empty(rots)
    for t in range(rots):
        UU = random_rotation(p, rng) @ U
        out[t] = projected_energy_permutations(Z @ UU, L, m1, m2, C=C_unbiased(n, p))[0]
    return out


def stat_values_iid(X, Y, n, p, rots, rng):
    """The same statistic with ``rots`` independent draws of ``n`` random directions."""
    m1, m2 = X.shape[0], Y.shape[0]
    Z = np.vstack([X, Y])
    L = np.zeros((1, m1 + m2))
    L[0, :m1] = 1.0
    out = np.empty(rots)
    for t in range(rots):
        Ui = iid_uniform(p, n, seed=int(rng.integers(2 ** 62)))
        out[t] = projected_energy_permutations(Z @ Ui, L, m1, m2, C=C_unbiased(n, p))[0]
    return out


def main() -> None:
    rows = []
    for label, p, m, c in SETTINGS:
        print(f"\n{label}:  p = {p}, m = {m} per group")
        print(f"   {'n':>5} {'sd total':>11} {'sd design':>11} {'sd sampling':>12} "
              f"{'design share':>13} {'realised':>10} {'norm theory':>11}")
        for n in N_GRID:
            U = get_design(n, p)
            rng = np.random.default_rng(4242 + n)
            per_set_var, per_set_var_iid, means = [], [], []
            for k in range(N_DATA):
                X, Y = (scale_mixture(rng, m, p, c) if c is not None
                        else queue_pair(rng, m, p))
                v = stat_values(X, Y, U, N_ROT, rng)
                per_set_var.append(np.var(v, ddof=1))
                means.append(v.mean())
                # Same data, the same number of *random* directions: this is the
                # variance ratio the statistic actually inherits, as opposed to
                # the one the surrogate norm has.
                vi = stat_values_iid(X, Y, n, p, N_ROT, rng)
                per_set_var_iid.append(np.var(vi, ddof=1))
            var_design = float(np.mean(per_set_var))          # within data set
            var_iid = float(np.mean(per_set_var_iid))
            # Between data sets.  A mean over N_ROT rotations carries the within
            # variance / N_ROT on top of Var_D(E_Q[S | D]); subtract it so the
            # estimate is unbiased.
            var_sampling = float(np.var(means, ddof=1)) - var_design / N_ROT
            total = var_design + var_sampling
            share = var_design / total
            realised = var_iid / var_design
            vratio = randomized_variance_iid(n, p) / randomized_variance(U)
            print(f"   {n:5d} {np.sqrt(total):11.4e} {np.sqrt(var_design):11.4e} "
                  f"{np.sqrt(var_sampling):12.4e} {share:12.1%} {realised:10.2f} "
                  f"{vratio:10.2f}")
            rows.append({"setting": label, "p": p, "m": m, "n": n,
                         "var_total": total, "var_design": var_design,
                         "var_iid_directions": var_iid,
                         "var_sampling": var_sampling, "design_share": share,
                         "variance_ratio_realised": realised,
                         "variance_ratio_norm_theory": vratio})
    with open(ROOT / "results" / "decomposition.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nwrote results/decomposition.csv")
    print("\nReading. 'realised' is the variance ratio the *statistic* actually")
    print("inherits; 'norm theory' is the ratio for the surrogate norm.  They")
    print("differ because the statistic is a signed combination of norms whose")
    print("own kernel depends on the data, so which harmonics carry the signal")
    print("-- and therefore how much a low-degree-optimal design helps -- is a")
    print("property of the alternative.  'design share' then converts a variance")
    print("ratio into a power difference: when it is small, even a large ratio")
    print("moves the total variance little.")


if __name__ == "__main__":
    main()
