"""Numerical verification of the Delsarte--Yudin certificate (Sections 3.4, 3.5, 4.3, 4.4 and 4.6).
Same conventions as verify_framework.py.

Run:  python scripts/verify_certificate.py
Writes results/verify_certificate.txt and results/certified_gaps.csv.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from projdesign import (  # noqa: E402
    Phi, certify_design, design_energy, energy_from_harmonics, energy_minimising,
    equispaced_2d, etf_certificate, funk_hecke_lambda, gegenbauer, harmonic_dim,
    harmonic_moments, hermite_certificate, kappa, lp_certificate, orthonormal,
    phi_coefficient, phi_taylor_coefficient, simplex_frame, variance_from_energy,
    welch_bound,
)
from projdesign import randomized_variance_iid  # noqa: E402
from projdesign.certify import (  # noqa: E402
    efficiency_limit, min_energy_orthonormal, orthonormal_certificate,
)
from projdesign.library import manifest  # noqa: E402

HERE = os.path.dirname(__file__)
RESULTS = os.path.join(HERE, "..", "results")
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
sec("== Claim A.  lambda_k closed form == quadrature, and lambda_2 = kappa_p/(p+1)")
worst_q, worst_2 = 0.0, 0.0
for p in (2, 3, 4, 5, 8, 13):
    c = np.exp(gammaln(p / 2) - 0.5 * np.log(np.pi) - gammaln((p - 1) / 2))
    for k in (0, 2, 4, 6, 8, 10):
        f = lambda t: abs(t) * gegenbauer(k, t, p)[k][0] * c * (1 - t * t) ** ((p - 3) / 2)
        num, _ = quad(f, -1, 1, limit=400, points=[0.0])
        worst_q = max(worst_q, abs(num - funk_hecke_lambda(k, p)))
    worst_2 = max(worst_2, abs(funk_hecke_lambda(2, p) - kappa(p) / (p + 1)))
report("lambda_k closed form vs numerical quadrature", worst_q < 1e-9, f"max err {worst_q:.2e}")
report("lambda_2 = kappa_p/(p+1)", worst_2 < 1e-14, f"max err {worst_2:.2e}")


# ---------------------------------------------------------------------------
sec("== Claim B.  Phi is positive definite: Phi = sum_k phi_k P_k with phi_k = d_k lambda_k^2 >= 0")
KMAX, worst_pt, worst_par = 3000, 0.0, 0.0
for p in (2, 3, 5, 9, 20):
    ts = np.linspace(-1, 1, 41)
    P = gegenbauer(KMAX, ts, p)
    ser = sum(phi_coefficient(k, p) * P[k] for k in range(0, KMAX + 1, 2))
    worst_pt = max(worst_pt, float(np.max(np.abs(ser - np.asarray(Phi(ts, p), float)))))
    tot = sum(phi_coefficient(k, p) for k in range(0, KMAX + 1, 2))
    worst_par = max(worst_par, abs(tot - 1.0 / p) * p)
mins = min(phi_coefficient(k, p) for p in (2, 3, 5, 9, 20) for k in range(0, 200, 2))
report("sum_k phi_k P_k(t) = Phi(t) pointwise", worst_pt < 1e-8, f"max err {worst_pt:.2e}")
report("Parseval sum_k phi_k = 1/p", worst_par < 1e-8, f"max rel err {worst_par:.2e}")
report("phi_k >= 0 for all k (Phi positive definite)", mins >= 0.0, f"min phi_k {mins:.2e}")
report("phi_0 = kappa_p^2", all(abs(phi_coefficient(0, p) - kappa(p) ** 2) < 1e-15
                               for p in (2, 3, 5, 9, 20)))


# ---------------------------------------------------------------------------
sec("== Claim C.  Absolute monotonicity: Phi(r) = (2/(pi p))[1 + sum_m e_m r^{2m}], e_m > 0")
MMAX = 4000
e = np.array([phi_taylor_coefficient(m) for m in range(1, MMAX + 1)])
report("e_m > 0 for m = 1..4000", bool(np.all(e > 0)), f"min {e.min():.2e}")
worst_s = 0.0
for p in (2, 3, 7):
    for r in (0.0, 0.25, 0.6, 0.9, 0.999, 1.0):
        ser = (2.0 / (np.pi * p)) * (1.0 + float(np.sum(e * r ** (2 * np.arange(1, MMAX + 1)))))
        worst_s = max(worst_s, abs(ser - float(Phi(r, p))))
report("Taylor series in r^2 reproduces Phi", worst_s < 1e-5, f"max err {worst_s:.2e}")
report("sum_m e_m = pi/2 - 1  (i.e. Phi(1) = 1/p)", abs(e.sum() - (np.pi / 2 - 1)) < 1e-5,
       f"{e.sum():.8f} vs {np.pi/2-1:.8f}")


# ---------------------------------------------------------------------------
sec("== Claim D.  Harmonic decomposition K(U) = n^2 kappa_p^2 - n/p + sum_{k>=2} phi_k M_k")
worst_d, worst_m = 0.0, np.inf
rng = np.random.default_rng(0)
for p, n in ((2, 5), (3, 7), (4, 4), (5, 6), (7, 9)):
    V = rng.normal(size=(p, n))
    U = V / np.linalg.norm(V, axis=0)
    worst_d = max(worst_d, abs(design_energy(U) - energy_from_harmonics(U, kmax=3000)))
    worst_m = min(worst_m, float(harmonic_moments(U, 40).min()))
report("K(U) matches its harmonic decomposition", worst_d < 1e-8, f"max err {worst_d:.2e}")
report("M_k >= 0 for every k", worst_m > -1e-9, f"min M_k {worst_m:.2e}")
tf = simplex_frame(6)
report("tight frame => M_2 = 0", abs(harmonic_moments(tf, 2)[2]) < 1e-10,
       f"M_2 = {harmonic_moments(tf, 2)[2]:.2e}")


# ---------------------------------------------------------------------------
sec("== Claim E.  DY bound is valid: K(U) >= bound for random and designed U")
viol = -np.inf
for p, n in ((2, 6), (3, 5), (3, 8), (4, 7), (5, 9)):
    lb, _ = lp_certificate(n, p, degrees=(1, 2, 4, 8, 16))
    for seed in range(12):
        V = rng.normal(size=(p, n))
        U = V / np.linalg.norm(V, axis=0)
        viol = max(viol, lb - design_energy(U))
    U = energy_minimising(p, n, n_restarts=6, n_iter=3000, seed=1)
    viol = max(viol, lb - design_energy(U))
report("no design falls below the certified bound", viol < 1e-9,
       f"worst violation {max(viol, 0.0):.2e}")


# ---------------------------------------------------------------------------
sec("== Claim F.  Orthonormal (n = p) and simplex (n = p+1) are certified optimal")
worst_o = 0.0
for p in (2, 3, 5, 8, 16, 30):
    U = orthonormal(p)
    K = design_energy(U)
    lb, _ = etf_certificate(p, p, 0.0)
    lh, _ = hermite_certificate(U)
    worst_o = max(worst_o, abs(K - lb) / K, abs(K - lh) / K)
    U = simplex_frame(p)
    K = design_energy(U)
    lb, _ = etf_certificate(p + 1, p, 1.0 / p)
    lh, _ = hermite_certificate(U)
    worst_o = max(worst_o, abs(K - lb) / K, abs(K - lh) / K)
report("ETF and Hermite certificates are tight at n = p and n = p+1",
       worst_o < 1e-12, f"max rel gap {worst_o:.2e}")


# ---------------------------------------------------------------------------
sec("== Claim G.  Real ETFs are global minimisers (icosahedron and Paley)")
def paley_etf(q):
    chi = np.zeros(q, int)
    sq = {(i * i) % q for i in range(1, q)}
    for i in range(1, q):
        chi[i] = 1 if i in sq else -1
    Q = np.array([[chi[(j - i) % q] for j in range(q)] for i in range(q)], float)
    C = np.zeros((q + 1, q + 1))
    C[0, 1:] = 1.0
    C[1:, 0] = 1.0
    C[1:, 1:] = Q
    n = q + 1
    Gram = np.eye(n) + C / np.sqrt(n - 1)
    w, V = np.linalg.eigh(Gram)
    p = int(round(np.sum(w > 1e-8)))
    U = np.sqrt(w[-p:])[:, None] * V[:, -p:].T
    return U / np.linalg.norm(U, axis=0)


phi_g = (1 + np.sqrt(5)) / 2
ICO = np.array([[0, 1, phi_g], [0, -1, phi_g], [1, phi_g, 0],
                [-1, phi_g, 0], [phi_g, 0, 1], [-phi_g, 0, 1]], float).T
ICO = ICO / np.linalg.norm(ICO, axis=0)

worst_e = 0.0
for tag, U in [("icosahedron (6,3)", ICO), ("Paley (6,3)", paley_etf(5)),
               ("Paley (14,7)", paley_etf(13)), ("Paley (18,9)", paley_etf(17))]:
    p, n = U.shape
    off = np.abs(U.T @ U)[~np.eye(n, dtype=bool)]
    K = design_energy(U)
    lb, _ = etf_certificate(n, p, float(off.mean()))
    worst_e = max(worst_e, abs(K - lb) / K, abs(off.mean() - welch_bound(n, p)))
report("real ETFs attain the DY bound (Theorem: ETF => optimal)", worst_e < 1e-12,
       f"max rel gap {worst_e:.2e}")

U = energy_minimising(3, 6, n_restarts=10, n_iter=6000, seed=2)
off = np.abs(U.T @ U)[~np.eye(6, dtype=bool)]
report("Algorithm 1 recovers the (6,3) ETF and is certified optimal",
       abs(design_energy(U) - design_energy(ICO)) < 1e-8,
       f"|t| spread {off.max()-off.min():.1e}, K gap {design_energy(U)-design_energy(ICO):.2e}")


# ---------------------------------------------------------------------------
sec("== Claim H.  p = 2 equispaced lines are certified optimal for every n tested")
worst_p2 = 0.0
for n in (2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
    U = equispaced_2d(n)
    K = design_energy(U)
    lb, info = hermite_certificate(U)
    worst_p2 = max(worst_p2, abs(K - lb) / K)
    if info["min_coeff"] < 0:
        FAILS.append(f"negative g_k at n={n}")
report("equispaced 2-D design attains the DY bound, n = 2..128",
       worst_p2 < 1e-10, f"max rel gap {worst_p2:.2e}")


# ---------------------------------------------------------------------------
sec("== Claim I.  Orthonormal sets are optimal for every n <= p")
worst_o2 = 0.0
for p in (3, 5, 10, 40, 100, 400):
    for n in (2, 3, max(2, p // 3), max(2, p // 2), p):
        if n > p:
            continue
        U = orthonormal(p)[:, :n]
        K = design_energy(U)
        lb, _ = orthonormal_certificate(n, p)
        worst_o2 = max(worst_o2, abs(K - lb) / max(K, 1e-12),
                       abs(K - min_energy_orthonormal(n, p)) / max(K, 1e-12))
report("K = 2n(n-1)/(pi p) attained by orthonormal sets, n <= p",
       worst_o2 < 1e-12, f"max rel gap {worst_o2:.2e}")
viol2 = -np.inf
rng2 = np.random.default_rng(11)
for p, n in ((5, 3), (10, 6), (40, 25), (100, 64)):
    lb, _ = orthonormal_certificate(n, p)
    for _ in range(40):
        V = rng2.normal(size=(p, n))
        viol2 = max(viol2, lb - design_energy(V / np.linalg.norm(V, axis=0)))
report("no design beats the n <= p bound", viol2 < 1e-9,
       f"worst violation {max(viol2, 0.0):.2e}")


sec("== Claim J.  Efficiency at n = p tends to (pi-2)/(pi-3) = 8.0625")
lim = efficiency_limit()
gains = []
for p in (100, 1000, 10 ** 4):   # 1e5 is past float64 resolution here
    n = p
    v = (n / p + min_energy_orthonormal(n, p)) / (n * kappa(p)) ** 2 - 1
    gains.append(randomized_variance_iid(n, p) / v)
pred = [lim * (1 + 0.8894 / q) for q in (100, 1000, 10 ** 4)]
report("gain converges to (pi-2)/(pi-3) from above",
       all(g > lim for g in gains) and abs(gains[-1] - lim) < 1e-2,
       f"p=1e4 gives {gains[-1]:.6f} vs limit {lim:.6f}")
report("gain matches lim*(1 + 0.8894/p) to first order",
       max(abs(g - q) for g, q in zip(gains, pred)) < 5e-4,
       "max dev " + f"{max(abs(g - q) for g, q in zip(gains, pred)):.2e}")
report("gain is monotone decreasing in p at n = p",
       all(gains[i] > gains[i + 1] for i in range(len(gains) - 1)),
       " > ".join(f"{g:.4f}" for g in gains))


sec("== Claim K.  At (n, p) = (6, 4) no energy minimizer is a tight frame")
# Supplement, Section S4.7.  Every unit-norm tight frame of six vectors in R^4
# has Naimark complement a unit-norm tight frame w_1..w_6 in R^2 with
# u_i.u_j = -w_i.w_j / 2, so its energy is at least that of six equispaced
# lines: 12 Phi(sqrt3/4) + 12 Phi(1/4) + 6 Phi(0).  The library entry is below.
from projdesign.library import load  # noqa: E402
U64 = load(6, 4)
U64 = U64 / np.linalg.norm(U64, axis=0)
G64 = U64.T @ U64
K64 = float(sum(Phi(G64[i, j], 4) for i in range(6) for j in range(6) if i != j))
KTF = float(12 * Phi(np.sqrt(3) / 4, 4) + 12 * Phi(0.25, 4) + 6 * Phi(0.0, 4))
report("library (6,4) lies below every tight frame by far more than rounding",
       KTF - K64 > 1e-6,
       f"K = {K64:.10f}, tight-frame minimum {KTF:.10f}, gap {KTF - K64:.2e}")
# The tight-frame minimum is attained: the best tight frame found numerically
# (Table S5) has this energy.
tf_csv = os.path.join(RESULTS, "tightframe_table.csv")
if os.path.exists(tf_csv):
    with open(tf_csv) as fh:
        r64 = [r for r in csv.DictReader(fh) if (r["n"], r["p"]) == ("6", "4")]
    if r64:
        ktf_num = float(r64[0]["K_tight_frame"])
        report("numerical best tight frame attains the closed-form minimum",
               abs(ktf_num - KTF) < 1e-9, f"{ktf_num:.12f} vs {KTF:.12f}")


sec("== Certified optimality gaps for Algorithm 1")
rows = []
header = f"{'p':>3} {'n':>4} {'K(alg)':>13} {'DY bound':>13} {'rel gap':>10} " \
         f"{'Var':>11} {'Var lower':>11} {'ratio':>7}  cert"
print(header)
OUT.append(header)
for p, n in [(2, 8), (2, 16), (2, 64), (3, 4), (3, 5), (3, 6), (3, 8), (3, 16),
             (3, 64), (4, 6), (5, 10), (5, 64), (10, 64), (20, 64), (50, 64)]:
    U = energy_minimising(p, n, n_restarts=6, n_iter=3000, seed=0)
    r = certify_design(U)
    line = (f"{p:3d} {n:4d} {r['K']:13.6f} {r['K_lower']:13.6f} {r['rel_gap']:10.2e} "
            f"{r['variance']:11.4e} {r['variance_lower']:11.4e} "
            f"{r['variance_ratio']:7.3f}  {'YES' if r['certified_optimal'] else 'no'}")
    print(line)
    OUT.append(line)
    # Semidefinite relaxation: G = U^T U with G >= 0, diag G = 1 and the rank
    # constraint rank G <= p dropped.  Phi is convex and smallest at 0, so the
    # relaxation is minimised by G = I, giving n(n-1) Phi(0).
    K_sdp = n * (n - 1) * float(Phi(0.0, p))
    rows.append({"p": p, "n": n, "K": r["K"], "K_lower": r["K_lower"],
                 "rel_gap": r["rel_gap"], "variance": r["variance"],
                 "variance_lower": r["variance_lower"],
                 "variance_ratio": r["variance_ratio"],
                 "method": r["method"], "certified_optimal": r["certified_optimal"],
                 "K_sdp": K_sdp, "rel_gap_sdp": (r["K"] - K_sdp) / r["K"],
                 "variance_lower_sdp": variance_from_energy(K_sdp, n, p)})

report("semidefinite relaxation bound is below the DY bound at every size",
       all(r["K_sdp"] <= r["K_lower"] + 1e-12 for r in rows),
       "SDP rel gap " + f"{min(r['rel_gap_sdp'] for r in rows):.3f}"
       + f" to {max(r['rel_gap_sdp'] for r in rows):.3f}")
report("semidefinite relaxation gives a vacuous variance bound at every size",
       all(r["variance_lower_sdp"] < 0 for r in rows),
       "max implied variance bound "
       + f"{max(r['variance_lower_sdp'] for r in rows):.2e}")

# A grid MIP: choose n of M candidate lines covering the projective space to
# within angle delta.  |Phi'| <= 1/p and snapping a line moves each inner
# product by at most delta, so min_U K >= (grid optimum) - 2 n(n-1) delta / p.
# To match the DY gap at (n, p) = (5, 3) the margin must be below K - DY; a
# cap of angular radius delta has area 2 pi (1 - cos delta) <= pi delta^2 and
# the projective plane has area 2 pi, so M >= 2 / delta^2.
r53 = next(r for r in rows if (r["p"], r["n"]) == (3, 5))
delta = (r53["K"] - r53["K_lower"]) * 3 / (2 * 5 * 4)
report("a grid MIP matching the DY gap at (5, 3) needs > 3e7 candidate lines",
       2 / delta ** 2 > 3e7, f"delta = {delta:.2e} rad, M >= {2 / delta ** 2:.2e}")

# The library is the shipped artefact, so it must not be beaten by the single
# run of Algorithm 1 tabulated above.  p = 2 is excluded: there the library holds
# the equispaced design, which the Hermite route certifies and the LP cannot.
lib = {(r["n"], r["p"]): r["K"] for r in manifest()}
behind = [(r["n"], r["p"]) for r in rows
          if r["p"] > 2 and (r["n"], r["p"]) in lib
          and lib[(r["n"], r["p"])] > r["K"] * (1 + 1e-12)]
report("library entries are at least as good as the runs tabulated above",
       not behind, f"library worse at (n, p) = {behind}" if behind else
       f"{sum((r['n'], r['p']) in lib for r in rows if r['p'] > 2)} shared entries")

os.makedirs(RESULTS, exist_ok=True)
with open(os.path.join(RESULTS, "certified_gaps.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

summary = (f"\n{len(OUT)} lines. "
           + ("ALL CHECKS PASSED" if not FAILS else f"FAILURES: {FAILS}"))
print(summary)
OUT.append(summary)
with open(os.path.join(RESULTS, "verify_certificate.txt"), "w") as fh:
    fh.write("\n".join(OUT) + "\n")
sys.exit(1 if FAILS else 0)
