"""Table S2 of the supplement: the design gain depends on n/p, not on p.

Where the library holds a design at ``(n, p)`` that design is used, so the table
reports the shipped artefact and agrees with ``library/manifest.csv`` and with
``experiment_decomposition.py`` to every digit.  Descent is run only where the
library has no entry (``n < p``, and ``p > 50``).

Run:  python scripts/experiment_ratio.py   ->  results/ratio_table.csv
"""

from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from projdesign import (  # noqa: E402
    design_energy, energy_minimising, kappa, orthonormal, randomized_variance,
    randomized_variance_iid,
)
from projdesign.certify import efficiency_limit  # noqa: E402
from projdesign.library import load  # noqa: E402

RATIOS = (0.5, 1.0, 2.0, 4.0)
DIMS = (10, 20, 50, 100, 200)
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def best_design(p: int, n: int) -> np.ndarray:
    """The library design; failing that Algorithm 1, never worse than orthonormal when n <= p."""
    try:
        return load(n, p)
    except FileNotFoundError:
        pass
    U = energy_minimising(p, n, n_restarts=3, n_iter=2500 if n <= 128 else 1200, seed=0)
    if n <= p:
        Uo = orthonormal(p)[:, :n]
        if design_energy(Uo) < design_energy(U):
            return Uo
    return U


rows = []
print(f"{'p':>5} {'n':>5} {'n/p':>5} {'Var':>12} {'Var_iid':>12} {'gain':>8}   time")
for p in DIMS:
    for r in RATIOS:
        n = int(round(r * p))
        if n < 2 or n > 420:
            continue
        t0 = time.time()
        U = best_design(p, n)
        v, vi = randomized_variance(U), randomized_variance_iid(n, p)
        rows.append({"p": p, "n": n, "ratio": r, "var": v, "var_iid": vi,
                     "gain": vi / v})
        print(f"{p:5d} {n:5d} {r:5.1f} {v:12.4e} {vi:12.4e} {vi/v:8.2f}"
              f"   {time.time()-t0:.0f}s")

print("\ngain at fixed n/p, across p:")
for r in RATIOS:
    sel = [x for x in rows if x["ratio"] == r]
    if sel:
        print(f"  n/p = {r:>3}: " + "  ".join(f"p={x['p']}:{x['gain']:.2f}" for x in sel))

print(f"\npredicted limit at n = p:  (pi-2)/(pi-3) = {efficiency_limit():.6f}")
print("exact closed form for the orthonormal design at n = p:")
for p in (50, 100, 1000, 10 ** 5):
    n = p
    k2 = kappa(p) ** 2
    v = (n / p + 2 * n * (n - 1) / (np.pi * p)) / (n * n * k2) - 1
    print(f"  p = {p:7d}:  gain = {randomized_variance_iid(n, p) / v:.4f}")

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "ratio_table.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nwrote results/ratio_table.csv")
