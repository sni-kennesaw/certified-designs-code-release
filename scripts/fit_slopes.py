"""Fit log-log slopes of Var_Q against n and compare with the
Bourgain-Lindenstrauss exponent squared, -(p+2)/(p-1).

Reads results/variance_table.csv, writes results/variance_slopes.csv and a
LaTeX fragment results/tab_slopes.tex.
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict

import numpy as np

rows = list(csv.DictReader(open("results/variance_table.csv", encoding="utf-8")))
by_p = defaultdict(list)
for r in rows:
    by_p[int(r["p"])].append((int(r["n"]), float(r["var_design"])))

out = []
for p in sorted(by_p):
    pts = sorted(by_p[p])
    if len(pts) < 3:
        continue
    # use the largest half of the n-values: the asymptotic regime
    pts = pts[len(pts) // 2:]
    x = np.log([n for n, _ in pts])
    y = np.log([v for _, v in pts])
    slope = float(np.polyfit(x, y, 1)[0])
    pred = -(p + 2) / (p - 1)
    out.append((p, len(pts), slope, pred))
    print(f"p={p:3d}  fitted slope = {slope:7.3f}   -(p+2)/(p-1) = {pred:7.3f}   "
          f"(n = {[n for n,_ in pts]})")

with open("results/variance_slopes.csv", "w", encoding="utf-8") as fh:
    fh.write("p,n_points,fitted_slope,BL_predicted_slope\n")
    for r in out:
        fh.write(",".join(str(x) for x in r) + "\n")

ps = [r[0] for r in out]
with open("results/tab_slopes.tex", "w", encoding="utf-8") as fh:
    fh.write("\\begin{tabular}{l" + "r" * len(ps) + "}\n\\toprule\n")
    fh.write("$p$ & " + " & ".join(str(p) for p in ps) + " \\\\\n\\midrule\n")
    fh.write("fitted slope & " + " & ".join(f"${r[2]:.2f}$" for r in out) + " \\\\\n")
    fh.write("$-(p+2)/(p-1)$ & " + " & ".join(f"${r[3]:.2f}$" for r in out) + " \\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")
print("\nwrote results/variance_slopes.csv and results/tab_slopes.tex")
