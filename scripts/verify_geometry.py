"""Numerical verification of the worst-case criterion that the paper replaces (Section 1.3).

Covers the claims of a worst-case section since cut from the supplement, which `verify_certificate.py` does not touch: the
closed form at p = 2, the universal bound, the simplex frame, the corrected mean
squared error, and the polynomial-time bracket for V_max.

Run:  python scripts/verify_geometry.py   ->  results/verify_geometry.txt
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from projdesign import (  # noqa: E402
    V_max_sdp_bound, V_max_V_min, equispaced_2d, rho_2d_closed_form,
    simplex_frame, simplex_rho_closed_form,
)

OUT, FAILS = [], []


def report(name, ok, detail=""):
    line = f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else "")
    print(line)
    OUT.append(line)
    if not ok:
        FAILS.append(name)


def sec(s):
    print("\n" + s)
    OUT.append("\n" + s)


# ---------------------------------------------------------------------------
sec("== Theorem 'p = 2, all n':  Vmax = csc(pi/2n), Vmin = cot(pi/2n)")
worst = 0.0
for n in range(1, 25):
    a = np.linspace(0, np.pi, 2_000_001)
    f = np.abs(np.cos(a[:, None] - (np.arange(n) * np.pi / n)[None, :])).sum(1)
    cf = rho_2d_closed_form(n)
    worst = max(worst, abs(f.max() - cf["V_max"]), abs(f.min() - cf["V_min"]))
report("p=2 closed form for n = 1..24", worst < 1e-6, f"max abs err {worst:.2e}")


sec("== Theorem 'universal bound':  rho(U) <= cos(pi/2n) in every dimension")
rng = np.random.default_rng(7)
viol = -np.inf
for _ in range(250):
    p = int(rng.integers(2, 6))
    n = int(rng.integers(p, 9))
    V = rng.normal(size=(p, n))
    U = V / np.linalg.norm(V, axis=0)
    vmax, vmin = V_max_V_min(U)
    viol = max(viol, (vmin / vmax) - math.cos(math.pi / (2 * n)))
report("no random design exceeds cos(pi/2n)", viol < 1e-9,
       f"worst excess {max(viol, 0.0):.2e}")
worst2 = max(abs(V_max_V_min(equispaced_2d(n))[1] / V_max_V_min(equispaced_2d(n))[0]
                 - math.cos(math.pi / (2 * n))) for n in range(2, 13))
report("equispaced p=2 attains it", worst2 < 1e-9, f"max dev {worst2:.2e}")


sec("== Theorem 'simplex frame':  closed forms for Vmin, Vmax, rho at n = p+1")
worst3 = 0.0
for p in range(2, 9):
    U = simplex_frame(p)
    vmax, vmin = V_max_V_min(U)
    cf = simplex_rho_closed_form(p)
    worst3 = max(worst3, abs(vmax - cf["V_max"]), abs(vmin - cf["V_min"]))
    G = U.T @ U
    off = G[~np.eye(p + 1, dtype=bool)]
    worst3 = max(worst3, float(np.max(np.abs(off + 1.0 / p))))
report("simplex closed forms and Gram = -1/p, p = 2..8", worst3 < 1e-9,
       f"max abs err {worst3:.2e}")


sec("== Proposition 'corrected MSE at p = 2':  Theta(n^-4), not Theta(n^-2)")
worst4 = 0.0
for n in (2, 4, 8, 16, 32):
    x = math.pi / (4 * n)
    T = math.tan(x)
    closed = 1.5 + T ** 2 + T ** 4 / 2 - T * (3 + T ** 2) / (2 * x)
    a = np.linspace(0, np.pi, 4_000_001)
    f = np.abs(np.cos(a[:, None] - (np.arange(n) * np.pi / n)[None, :])).sum(1)
    direct = float(np.mean((2 * T * f - 1) ** 2))
    worst4 = max(worst4, abs(closed - direct) / max(direct, 1e-300))
report("closed form matches direct integration", worst4 < 1e-5,
       f"max rel err {worst4:.2e}")
n = 64
x = math.pi / (4 * n)
T = math.tan(x)
val = 1.5 + T ** 2 + T ** 4 / 2 - T * (3 + T ** 2) / (2 * x)
report("minimax constant: n^4 * MSE -> 7 pi^4 / 3840",
       abs(val * n ** 4 - 7 * math.pi ** 4 / 3840) < 1e-3,
       f"{val*n**4:.6f} vs {7*math.pi**4/3840:.6f}")
unb = 2 * sum((4 * m * m * n * n - 1) ** -2.0 for m in range(1, 4000))
# the series is exactly zeta(4)/8 n^-4 + zeta(6)/16 n^-6 + O(n^-8)
z4, z6 = math.pi ** 4 / 90, math.pi ** 6 / 945
report("unbiased constant: n^4 * MSE -> pi^4 / 720",
       abs(unb * n ** 4 - z4 / 8) < 2e-5,
       f"{unb*n**4:.8f} vs {z4/8:.8f}")
report("and its n^-6 correction is zeta(6)/16",
       abs((unb * n ** 4 - z4 / 8) * n ** 2 - z6 / 16) < 1e-4,
       f"{(unb*n**4 - z4/8)*n**2:.8f} vs {z6/16:.8f}")


sec("== Polynomial-time bracket for Vmax")
det = []
for p, n in ((3, 8), (4, 10), (5, 12)):
    U = np.random.default_rng(p * n).normal(size=(p, n))
    U /= np.linalg.norm(U, axis=0)
    lo, hi = V_max_sdp_bound(U)
    true = V_max_V_min(U)[0]
    det.append(f"(p={p},n={n}): {lo:.4f} <= {true:.4f} <= {hi:.4f}")
    if not (lo <= true + 1e-9 and true <= hi + 1e-9):
        FAILS.append("bracket")
report("bracket contains the exact value", "bracket" not in FAILS, "; ".join(det))


summary = "\n" + ("ALL CLAIMS VERIFIED" if not FAILS else f"FAILURES: {FAILS}")
print(summary)
OUT.append(summary)
res = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(res, exist_ok=True)
with open(os.path.join(res, "verify_geometry.txt"), "w") as fh:
    fh.write("\n".join(OUT) + "\n")
sys.exit(1 if FAILS else 0)
