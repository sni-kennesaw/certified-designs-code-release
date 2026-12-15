"""Experiment 1: how much variance does a good design buy?

Produces
  results/variance_table.csv
  results/figures/variance_vs_n.pdf
  results/figures/efficiency_vs_p.pdf  (both drawn by plot_variance.py)
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from projdesign import (  # noqa: E402
    energy_minimising, equispaced_2d, iid_uniform, randomized_variance,
    randomized_variance_iid, repeated_orthonormal, simplex_frame,
)

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIGS = os.path.join(ROOT, "results", "figures")
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

PS = [2, 3, 5, 8, 12, 20, 50]
NS = [4, 8, 12, 16, 24, 32, 48, 64]

rows = []
cache = {}
for p in PS:
    for n in NS:
        if n < p:
            continue
        key = (p, n)
        if p == 2:
            U = equispaced_2d(n)
            kind = "optimal(equispaced)"
        else:
            U = energy_minimising(p, n, n_restarts=4, n_iter=2500, seed=17)
            kind = "energy-minimising"
        v_des = randomized_variance(U)
        v_iid = randomized_variance_iid(n, p)
        v_tf = (randomized_variance(repeated_orthonormal(p, n // p, seed=3))
                if n % p == 0 else np.nan)
        cache[key] = (U, v_des, v_iid, v_tf)
        rows.append((p, n, kind, v_des, v_iid, v_iid / v_des, v_tf))
        print(f"p={p:3d} n={n:3d}  Var_design={v_des:.4e}  Var_iid={v_iid:.4e}  "
              f"gain={v_iid/v_des:8.2f}x  Var_tightframe={v_tf:.4e}")

with open("results/variance_table.csv", "w", encoding="utf-8") as fh:
    fh.write("p,n,design,var_design,var_iid,efficiency_gain,var_tight_frame\n")
    for r in rows:
        fh.write(",".join(str(x) for x in r) + "\n")

# ---------------------------------------------------------------- figures
# Drawn from the CSV just written, so they can be restyled without rerunning.
import runpy  # noqa: E402
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "plot_variance.py"))
