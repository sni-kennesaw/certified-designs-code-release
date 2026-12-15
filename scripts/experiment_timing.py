"""Cost of the projected statistic against the exact one.

The design is computed once and offline; what matters at use time is evaluating
the statistic.  This benchmarks both on synthetic Gaussian data so that the
numbers in the manuscript are reproducible from this repository alone.

Run:  python scripts/experiment_timing.py   ->  results/timing_table.csv
"""

from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from projdesign import energy_minimising, orthonormal, design_energy  # noqa: E402
from projdesign.core import C_unbiased  # noqa: E402

P, N, W = 52, 64, 100
SEED = 0
RES = os.path.join(os.path.dirname(__file__), "..", "results")


def design(p: int, n: int) -> np.ndarray:
    U = energy_minimising(p, n, n_restarts=4, n_iter=2500, seed=SEED)
    if n <= p:
        Uo = orthonormal(p)[:, :n]
        if design_energy(Uo) < design_energy(U):
            return Uo
    return U


def exact_update(X0: np.ndarray, W_: np.ndarray) -> float:
    """The per-update term of the exact statistic: cross distances."""
    return float(cdist(X0, W_).sum())


class Cached:
    """Projected statistic with the reference projections sorted once."""

    def __init__(self, X0, U):
        self.U, self.m0 = U, X0.shape[0]
        self.n = U.shape[1]
        self.C = C_unbiased(self.n, U.shape[0])
        Pm = X0 @ U
        self.srt = np.sort(Pm, axis=0)
        self.cum = np.vstack([np.zeros(self.n), np.cumsum(self.srt, 0)])

    def statistic(self, Wm):
        PW = Wm @ self.U
        tot = 0.0
        for i in range(self.n):
            y, s, cs = PW[:, i], self.srt[:, i], self.cum[:, i]
            k = np.searchsorted(s, y, side="right")
            tot += np.sum(k * y - cs[k] + (cs[self.m0] - cs[k]) - (self.m0 - k) * y)
        return self.C * tot


rng = np.random.default_rng(SEED)
U = design(P, N)
Wm = rng.normal(size=(W, P))

rows = []
print(f"p = {P}, n = {N}, w = {W}")
print(f"{'m0':>9} {'exact':>11} {'projected':>11} {'speed-up':>9} {'setup':>9}")
for m0 in (10 ** 3, 10 ** 4, 10 ** 5, 5 * 10 ** 5, 10 ** 6):
    X0 = rng.normal(size=(m0, P))

    reps = 5 if m0 <= 10 ** 5 else 2
    t0 = time.perf_counter()
    for _ in range(reps):
        exact_update(X0, Wm)
    t_ex = (time.perf_counter() - t0) / reps

    t0 = time.perf_counter()
    c = Cached(X0, U)
    t_setup = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(reps):
        c.statistic(Wm)
    t_pr = (time.perf_counter() - t0) / reps

    rows.append({"m0": m0, "exact_s": t_ex, "projected_s": t_pr,
                 "speedup": t_ex / t_pr, "setup_s": t_setup})
    print(f"{m0:9d} {t_ex*1e3:9.1f} ms {t_pr*1e3:9.2f} ms {t_ex/t_pr:8.1f}x "
          f"{t_setup*1e3:7.0f} ms")
    del X0

print("\nThe exact chart also needs E||X - X'|| over the reference, an O(m0^2 p)")
print("one-off.  Extrapolating the per-update rate above:")
for r in rows:
    pairs = r["m0"] ** 2
    est = r["exact_s"] * pairs / (r["m0"] * W)
    print(f"  m0 = {r['m0']:8d}:  {est:12.1f} s  ({est/3600:7.2f} h)")

os.makedirs(RES, exist_ok=True)
with open(os.path.join(RES, "timing_table.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nwrote results/timing_table.csv")
