"""Draw the figures of Experiment 1 from its committed output.

Reads results/variance_table.csv (written by experiment_variance.py) and
produces
  results/figures/variance_vs_n.pdf    (Figure S1 of the supplement)
  results/figures/efficiency_vs_p.pdf

No computation is repeated, so the figures can be restyled without rerunning
the experiment.  Figure S1 is drawn at the width it is printed at (half the
text width of the supplement), so its fonts appear at their nominal size.
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from projdesign import randomized_variance_iid  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIGS = os.path.join(ROOT, "results", "figures")
os.makedirs(FIGS, exist_ok=True)

rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "variance_table.csv"),
                                encoding="utf-8")))
var = defaultdict(dict)
gain = defaultdict(dict)
for r in rows:
    p, n = int(r["p"]), int(r["n"])
    var[p][n] = float(r["var_design"])
    gain[p][n] = float(r["efficiency_gain"])
PS = sorted(var)
NS = sorted({n for p in PS for n in var[p]})

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})

# ---------------------------------------------------------------- figure S1
fig, ax = plt.subplots(figsize=(3.2, 2.2))
colors = plt.cm.viridis(np.linspace(0, 0.88, len(PS)))
for c, p in zip(colors, PS):
    ns = sorted(var[p])
    ax.loglog(ns, [var[p][n] for n in ns], "o-", color=c, ms=2.5, lw=1, label=f"$p={p}$")
ax.loglog(NS, [randomized_variance_iid(n, 50) for n in NS], "k--", lw=1,
          label="i.i.d.")
ax.set_xticks([4, 8, 16, 32, 64])
ax.set_xticklabels(["4", "8", "16", "32", "64"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlabel("number of directions $n$")
ax.set_ylabel(r"$\mathrm{Var}_Q$")
ax.legend(ncol=2, loc="lower left", frameon=False, handlelength=1.6,
          columnspacing=0.8, labelspacing=0.25, borderaxespad=0.2)
ax.grid(alpha=0.3, which="major")
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(FIGS, "variance_vs_n.pdf"))
print("wrote results/figures/variance_vs_n.pdf")

# ---------------------------------------------------------------- figure 2
fig, ax = plt.subplots(figsize=(6.0, 4.0))
for n in [8, 16, 32, 64]:
    ps = [p for p in PS if n in gain[p]]
    ax.semilogy(ps, [gain[p][n] for p in ps], "o-", ms=4, label=f"$n={n}$")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set_xlabel("dimension $p$")
ax.set_ylabel("variance reduction over i.i.d. directions")
ax.set_title("The design advantage decays with dimension")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "efficiency_vs_p.pdf"))
print("wrote results/figures/efficiency_vs_p.pdf")
