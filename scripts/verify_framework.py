"""Verify the claims of Sections 3.1, 4.1, 4.2 and 4.5 (the general framework and the sliced kernels).

Every assertion in the paper that is not proved on the page is checked here.
Run time under two minutes.  Writes ``results/verify_framework.txt``.

    python scripts/verify_framework.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from projdesign.certify import harmonic_moments, phi_coefficient          # noqa: E402
from projdesign.core import (Phi, design_energy, kappa,                    # noqa: E402
                             randomized_variance, randomized_variance_iid)
from projdesign.designs import (equispaced_2d, iid_uniform, orthonormal,   # noqa: E402
                                repeated_orthonormal, simplex_frame)
from projdesign.framework import (centred_kernel, energy_kernel,           # noqa: E402
                                  design_energy_general, exactness_degree,
                                  kernel_coefficients, polynomial_certificate,
                                  simulate_variance, variance_centred,
                                  variance_general, variance_iid_general)
from projdesign.sliced import (sliced_wasserstein, sw2_iid_relative_rmse,   # noqa: E402
                               sw2_translation_kernel, sw2_translation_target,
                               random_rotation, wasserstein_1d)

OUT: list[str] = []
FAILED = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global FAILED
    tag = "PASS" if ok else "FAIL"
    if not ok:
        FAILED += 1
    line = f"[{tag}] {name}" + (f"   {detail}" if detail else "")
    print(line)
    OUT.append(line)


# ---------------------------------------------------------------------------
# Theorem: harmonic transfer -- the kernel's coefficients are the integrand's
# ---------------------------------------------------------------------------

def sec_transfer() -> None:
    print("\n-- Theorem (harmonic transfer): kernel coefficients by quadrature --")
    worst = 0.0
    for p in (2, 3, 5, 10, 20):
        num = energy_kernel(p).coefficients(12)
        exact = np.array([phi_coefficient(k, p) for k in range(13)])
        worst = max(worst, float(np.abs(num - exact).max()))
    check("quadrature reproduces the closed-form Gegenbauer coefficients of Phi",
          worst < 1e-11, f"max abs error {worst:.2e}")

    # Phi is positive definite: all coefficients nonnegative
    mins = [float(energy_kernel(p).coefficients(24).min()) for p in (2, 3, 5, 10)]
    check("all Gegenbauer coefficients of Phi are nonnegative (Schoenberg)",
          min(mins) >= -1e-14, f"min coefficient {min(mins):.2e}")


# ---------------------------------------------------------------------------
# Theorem: the general variance identity specialises to the Phi theory
# ---------------------------------------------------------------------------

def sec_variance() -> None:
    print("\n-- Theorem (variance identity): general form vs the Phi form --")
    worst = 0.0
    for p, n, U in [(3, 4, simplex_frame(3)), (2, 8, equispaced_2d(8)),
                    (5, 5, orthonormal(5)), (4, 12, repeated_orthonormal(4, 3)),
                    (6, 10, iid_uniform(6, 10, seed=2))]:
        kp = kappa(p)
        K = energy_kernel(p)
        scaled = type(K)(fn=lambda r, p=p, kp=kp: Phi(r, p) / kp ** 2, p=p,
                         lipschitz=1.0 / (p * kp ** 2))
        worst = max(worst, abs(variance_general(U, scaled, 1.0) - randomized_variance(U)))
    check("general identity equals the Phi identity on five designs",
          worst < 1e-12, f"max abs difference {worst:.2e}")

    # i.i.d. baseline, general form vs closed form
    worst = 0.0
    for p, n in [(3, 6), (10, 10), (20, 40)]:
        kp = kappa(p)
        K = type(energy_kernel(p))(fn=lambda r, p=p, kp=kp: Phi(r, p) / kp ** 2, p=p)
        worst = max(worst, abs(variance_iid_general(n, K, 1.0)
                               - randomized_variance_iid(n, p)))
    check("general i.i.d. baseline equals the closed form", worst < 1e-12,
          f"max abs difference {worst:.2e}")

    # And the identity predicts a *simulated* variance
    rng = np.random.default_rng(0)
    p, n = 6, 6
    U = orthonormal(p)
    v = np.zeros(p)
    v[0] = 1.0
    kp = kappa(p)
    sim, se = simulate_variance(lambda W: np.abs(W @ v) / kp, U, 40_000, rng)
    theory = randomized_variance(U)
    check("simulated variance matches the identity (p=6, n=6)",
          abs(sim - theory) < 4 * se, f"sim {sim:.5f} +/- {se:.5f}, theory {theory:.5f}")


# ---------------------------------------------------------------------------
# Corollary: exactness for t-designs, and instance I-3
# ---------------------------------------------------------------------------

def sec_exactness() -> None:
    print("\n-- Corollary (exactness): tight frames are exact for quadratic integrands --")
    worst_v, worst_gap = 0.0, 0.0
    for p, n in [(3, 3), (5, 5), (10, 10), (4, 12), (20, 20), (10, 30)]:
        U = orthonormal(p) if n == p else repeated_orthonormal(p, n // p, seed=0)
        K = sw2_translation_kernel(p)
        T = sw2_translation_target(np.eye(p)[0])
        worst_v = max(worst_v, abs(variance_general(U, K, T)))
        bound, info = polynomial_certificate(n, K, degree=2)
        worst_gap = max(worst_gap, abs(design_energy_general(U, K) - bound))
        assert info["active_degrees"] == [2]
    check("tight frames give exactly zero variance for the sliced-W2 kernel",
          worst_v < 1e-15, f"max |Var| {worst_v:.2e}")
    check("the exact polynomial certificate is attained by tight frames",
          worst_gap < 1e-11, f"max gap {worst_gap:.2e}")

    # strength: a tight frame is a 3-design; equispaced lines climb much higher
    check("orthonormal set has strength 3", exactness_degree(orthonormal(7)) == 3)
    check("equispaced lines at p=2, n=8 have strength 15",
          exactness_degree(equispaced_2d(8)) == 15)

    # i.i.d. relative RMSE formula
    rng = np.random.default_rng(1)
    worst = 0.0
    for p, n in [(5, 10), (20, 40)]:
        d = np.zeros(p)
        d[0] = 1.0
        est = [np.mean((iid_uniform(p, n, seed=int(rng.integers(2 ** 62))).T @ d) ** 2)
               for _ in range(6000)]
        emp = float(np.std(est)) / (1.0 / p)
        worst = max(worst, abs(emp / sw2_iid_relative_rmse(n, p) - 1.0))
    check("i.i.d. relative RMSE formula sqrt(2(p-1)/((p+2)n))", worst < 0.05,
          f"max relative deviation {worst:.3f}")


# ---------------------------------------------------------------------------
# Instance I-2: sliced W_1 on a translation family IS the Phi problem
# ---------------------------------------------------------------------------

def sec_sliced_w1() -> None:
    print("\n-- Instance I-2: sliced W_1 on a translation family --")
    rng = np.random.default_rng(4)
    for p in (3, 10):
        n = p
        U = orthonormal(p)
        delta = np.zeros(p)
        delta[0] = 1.0
        base = rng.normal(size=(30_000, p))
        est = [sliced_wasserstein(base, base + delta, random_rotation(p, rng) @ U, q=1.0)
               for _ in range(500)]
        sim = float(np.var(est, ddof=1))
        theory = randomized_variance(U) * kappa(p) ** 2
        check(f"SW_1 estimator variance matches the Phi identity (p={p})",
              0.75 < sim / theory < 1.35, f"ratio {sim / theory:.3f}")
    # and the 1-D Wasserstein primitive itself
    x = rng.normal(size=500)
    check("W_1 of a sample against its own translate equals the shift",
          abs(wasserstein_1d(x, x + 0.7, q=1.0) - 0.7) < 1e-10)


# ---------------------------------------------------------------------------
# Centring: why the uncentred variance loses its digits
# ---------------------------------------------------------------------------

def sec_centring() -> None:
    print("\n-- Centred kernels: conditioning of the variance evaluation --")
    worst = 0.0
    for p, n in [(5, 5), (10, 20), (20, 20)]:
        U = repeated_orthonormal(p, n // p, seed=0) if n % p == 0 else orthonormal(p)
        K = sw2_translation_kernel(p)
        T = sw2_translation_target(np.eye(p)[0])
        worst = max(worst, abs(variance_centred(U, centred_kernel(K, T))
                               - variance_general(U, K, T)))
    check("centred and uncentred variance agree when the kernel is exact",
          worst < 1e-15, f"max abs difference {worst:.2e}")


if __name__ == "__main__":
    sec_transfer()
    sec_variance()
    sec_exactness()
    sec_sliced_w1()
    sec_centring()
    summary = (f"\n{len(OUT) - FAILED}/{len(OUT)} checks passed"
               + ("" if FAILED == 0 else f"  ({FAILED} FAILED)"))
    print(summary)
    OUT.append(summary)
    (ROOT / "results" / "verify_framework.txt").write_text("\n".join(OUT), encoding="utf-8")
    sys.exit(1 if FAILED else 0)
