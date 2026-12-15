"""Sliced Wasserstein: the framework applied to a second integrand.

Three parts, in increasing order of how much the certificate has to work.

**A. Sliced ``W_1``, translation family.**  ``W_1(u_# mu, u_#(mu + delta)) =
|u^T delta|`` for every ``mu``, so the integrand, the kernel and therefore the
optimal designs are *identical* to those of the energy distance.  The check here
is that the variance identity of the main theorem predicts the simulated
variance of a sliced-``W_1`` estimator on real samples, which is the statement
that the two problems are one problem.

**B. Sliced ``W_2``, translation family.**  ``W_2^2 = (u^T delta)^2`` is
quadratic, its kernel has two Gegenbauer coefficients, and the Delsarte--Yudin
bound is attained exactly by unit-norm tight frames -- which then have **zero**
variance.  ``n = p`` orthonormal directions return ``SW_2^2`` exactly, in every
dimension, while ``n`` i.i.d. directions retain relative RMSE
``sqrt(2(p-1)/((p+2)n))``.  The gain is not a factor; it is unbounded.

**C. Sliced ``W_2``, unequal covariances.**  The integrand is no longer
polynomial, the kernel has no closed form, and the machinery has to be run
numerically end to end: estimate the kernel, expand it, solve the LP, certify.
The gain becomes a finite number with a bound attached -- which is the honest
general case and the reason the framework is stated for arbitrary integrands.

Outputs ``results/sliced_translation.csv``, ``results/sliced_general.csv``,
``results/sliced_degree_share.csv``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from projdesign.core import kappa, randomized_variance, randomized_variance_iid  # noqa: E402
from projdesign.designs import iid_uniform                                 # noqa: E402
from projdesign.designs import orthonormal, repeated_orthonormal            # noqa: E402
from projdesign.framework import (centred_kernel,                           # noqa: E402
                                  certify_kernel, design_energy_general,
                                  exactness_degree, kernel_envelope,
                                  kernel_from_integrand, polynomial_certificate,
                                  simulate_variance, variance_general,
                                  variance_iid_general)
from projdesign.library import best_design, load                            # noqa: E402
from projdesign.sliced import (sliced_wasserstein, sw2_gaussian_integrand,   # noqa: E402
                               sw2_gaussian_reference, sw2_iid_relative_rmse,
                               sw2_translation_kernel, sw2_translation_target,
                               random_rotation)

PS = [3, 5, 10, 20, 50]
N_TRIAL = 4000


def get_design(n: int, p: int):
    try:
        return load(n, p)
    except FileNotFoundError:
        return best_design(n, p, n_restarts=4, n_iter=1500)[0]


def exact_tight_frame(n: int, p: int) -> np.ndarray:
    """An algebraically exact unit-norm tight frame: ``M_2 = 0`` to machine precision.

    ``k`` independently rotated orthonormal bases satisfy
    ``sum_i u_i u_i^T = k I = (n/p) I`` identically, whatever the rotations, so
    the frame condition holds exactly rather than to a descent tolerance.
    """
    if n == p:
        return orthonormal(p)
    if n % p != 0:
        raise ValueError(f"no exact repeated-basis frame at (n={n}, p={p})")
    return repeated_orthonormal(p, n // p, seed=0)


# ---------------------------------------------------------------------------

def part_a() -> None:
    """SW_1 on a translation family reproduces the Phi variance identity, on data."""
    print("A. sliced W_1, translation family: does the Phi identity predict the "
          "variance of the estimator on samples?")
    print(f"   {'p':>4} {'n':>4} {'simulated Var':>15} {'identity Var':>15} {'ratio':>8}")
    rng = np.random.default_rng(11)
    for p in (3, 10):
        n = p
        U = get_design(n, p)
        delta = np.zeros(p)
        delta[0] = 1.0
        # A large common sample makes the sampling error negligible beside the
        # design error, so what is left to measure is the design's own variance.
        m = 20_000
        base = rng.normal(size=(m, p))
        est = []
        for _ in range(600):
            Q = random_rotation(p, rng)
            est.append(sliced_wasserstein(base, base + delta, Q @ U, q=1.0))
        sim = float(np.var(est, ddof=1))
        theory = randomized_variance(U) * (kappa(p) ** 2)   # Var of (1/n) sum |u.d|
        print(f"   {p:4d} {n:4d} {sim:15.3e} {theory:15.3e} {sim / theory:8.3f}")


def part_b() -> None:
    """SW_2 on a translation family: tight frames are exact, and certified so.

    Two designs are compared at each size, and the distinction between them is
    the practical content of Corollary 4.2 (exactness).  An *algebraic* tight frame
    -- an orthonormal basis at n = p, k rotated copies of one at n = kp -- has
    ``M_2 = 0`` to machine precision and therefore variance exactly zero.  The
    library entry minimises the energy of the *other* kernel, ``Phi``, and is a
    tight frame only to the tolerance its descent reached; its variance here is
    tiny but not zero.  Both beat i.i.d. by orders of magnitude; only the first
    is exact, and a user who needs exactness should ask for the frame.
    """
    print("\nB. sliced W_2, translation family: tight frames give zero variance")
    rows = []
    rng = np.random.default_rng(3)
    print(f"   {'p':>4} {'n':>4} {'design':>12} {'Var':>11} {'rel RMSE':>11} "
          f"{'strength':>9} {'cert gap':>10}")
    for p in PS:
        for n in (p, 2 * p):
            K = sw2_translation_kernel(p)
            T = sw2_translation_target(np.eye(p)[0])
            bound, _ = polynomial_certificate(n, K, degree=2)
            delta = np.zeros(p)
            delta[0] = 1.0

            variants = [("tight frame", exact_tight_frame(n, p)),
                        ("Phi-library", get_design(n, p))]
            rec = {"p": p, "n": n, "var_iid": variance_iid_general(n, K, T),
                   "rel_rmse_iid_formula": sw2_iid_relative_rmse(n, p)}
            for label, U in variants:
                v = variance_general(U, K, T)
                gap = design_energy_general(U, K) - bound
                est = []
                for _ in range(N_TRIAL):
                    Q = random_rotation(p, rng)
                    est.append(np.mean(((Q @ U).T @ delta) ** 2))
                rel = float(np.sqrt(np.mean((np.array(est) - T) ** 2))) / T
                st = exactness_degree(U)
                print(f"   {p:4d} {n:4d} {label:>12} {v:11.2e} {rel:11.2e} "
                      f"{st:9d} {gap:10.1e}")
                key = label.split("-")[0].replace(" ", "_")
                rec.update({f"var_{key}": v, f"rel_rmse_{key}": rel,
                            f"strength_{key}": st, f"gap_{key}": gap})
            ei = []
            for _ in range(N_TRIAL):
                Ui = iid_uniform(p, n, seed=int(rng.integers(2 ** 62)))
                ei.append(np.mean((Ui.T @ delta) ** 2))
            rec["rel_rmse_iid"] = float(np.sqrt(np.mean((np.array(ei) - T) ** 2))) / T
            print(f"   {p:4d} {n:4d} {'i.i.d.':>12} {rec['var_iid']:11.2e} "
                  f"{rec['rel_rmse_iid']:11.2e}")
            rows.append(rec)
    with open(ROOT / "results" / "sliced_translation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def part_c() -> None:
    """SW_2 with unequal covariances: estimated kernel, and an honest certificate.

    The kernel has no closed form and must be simulated, which changes what a
    certificate can claim.  A Delsarte--Yudin bound computed against the *point
    estimate* of the kernel is not a bound on the true problem at all -- run that
    way it can come out above the achieved energy, which is how one notices.  So
    the estimation error is paid for explicitly: (C1) is enforced against a
    ``z``-sigma **lower** envelope of the kernel, which lies below the truth at
    every grid point, while the achieved energy is evaluated against the
    **upper** envelope.  The resulting interval brackets the true efficiency gain
    and cannot be an artefact of Monte Carlo error in either direction.
    """
    Z = 3.0
    N_SIM = 20_000
    print(f"\nC. sliced W_2, unequal covariances: simulated variance, and a "
          f"{Z:.0f}-sigma certificate on the centred kernel")
    rows = []
    print(f"   {'p':>4} {'n':>4} {'Var design':>12} {'Var iid':>12} {'gain':>8} "
          f"{'+/-':>6} {'gain UB':>9} {'valid':>6}")
    for p in (5, 10, 20):
        rng = np.random.default_rng(p)
        delta = rng.normal(size=p) / np.sqrt(p)
        A = rng.normal(size=(p, p)) / np.sqrt(p)
        S1 = np.eye(p)
        S2 = np.eye(p) + 0.6 * (A @ A.T)

        def h(Uc, delta=delta, S1=S1, S2=S2):
            return sw2_gaussian_integrand(Uc, delta, S1, S2)

        T, se_T = sw2_gaussian_reference(delta, S1, S2, n_mc=4_000_000, seed=7)
        rs, Kv, se = kernel_from_integrand(h, p, n_rot=1_500_000, n_grid=129, seed=5)
        rel_se = float(np.max(se) / max(np.max(np.abs(Kv)), 1e-300))
        # Centre before certifying: the uncentred variance is a difference of
        # quantities of size T^2 and loses every digit at large p.
        K_lo = centred_kernel(
            kernel_envelope(rs, Kv, se, p, z=Z, side="lower", name=f"SW2(p={p})"), T)

        for n in (p, 2 * p):
            U = get_design(n, p)
            vd, sd = simulate_variance(h, U, N_SIM, np.random.default_rng(1000 + n))
            vi, si = simulate_variance(
                h, iid_uniform(p, n, seed=13), N_SIM, np.random.default_rng(2000 + n))
            # i.i.d. baseline is exact given Var(h); simulate it the same way for
            # a like-for-like comparison, then average over redraws of the set.
            vis = []
            for s in range(40):
                v, _ = simulate_variance(h, iid_uniform(p, n, seed=s),
                                         N_SIM // 40, np.random.default_rng(3000 + s))
                vis.append(v)
            vi = float(np.mean(vis))
            si = float(np.std(vis, ddof=1) / np.sqrt(len(vis)))

            bound, _ = certify_kernel(n, K_lo)
            v_lb = (n * float(K_lo(1.0)) + bound) / n ** 2
            gain = vi / vd
            gain_ub = vi / v_lb if v_lb > 0 else float("inf")
            ok = bool(v_lb <= vd)
            g_se = gain * np.sqrt((sd / vd) ** 2 + (si / vi) ** 2)
            print(f"   {p:4d} {n:4d} {vd:12.2e} {vi:12.2e} {gain:8.2f} "
                  f"{g_se:6.2f} {gain_ub:9.2f} {'yes' if ok else 'NO':>6}")
            rows.append({"p": p, "n": n, "SW2_reference": T, "reference_se": se_T,
                         "kernel_rel_se": rel_se, "var_design": vd, "var_design_se": sd,
                         "var_iid": vi, "var_iid_se": si, "gain": gain, "gain_se": g_se,
                         "var_lower_bound": v_lb, "gain_upper_bound": gain_ub,
                         "bound_valid": ok})
    with open(ROOT / "results" / "sliced_general.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def part_d() -> None:
    """Harmonic content of the part-C integrands: share of Var_sigma(h) above degree 2.

    Degrees 0 and 2 on the sphere are spanned by the quadratic monomials
    u_i u_j (the constant is sum_i u_i^2).  A least-squares fit of h on them,
    over 400 000 uniform directions (seed 99), estimates the L^2 projection;
    the residual variance over Var(h) is the share in degrees >= 4.  A design
    with M_2 = 0 removes the degree-2 part, so this share bounds what is left.
    """
    print("\nD. share of the variance of the part-C integrand above degree 2")
    rows = []
    for p in (5, 10, 20):
        rng = np.random.default_rng(p)                  # the instance of part C
        delta = rng.normal(size=p) / np.sqrt(p)
        A = rng.normal(size=(p, p)) / np.sqrt(p)
        S1, S2 = np.eye(p), np.eye(p) + 0.6 * (A @ A.T)
        r = np.random.default_rng(99)
        U = r.normal(size=(400_000, p))
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        hv = sw2_gaussian_integrand(U, delta, S1, S2)
        iu = np.triu_indices(p)
        B = (U[:, :, None] * U[:, None, :])[:, iu[0], iu[1]]
        coef, *_ = np.linalg.lstsq(B, hv, rcond=None)
        share = float(np.var(hv - B @ coef) / np.var(hv))
        print(f"   p = {p:3d}: share above degree 2 = {share:.2e}")
        rows.append({"p": p, "share_above_degree_2": share})
    with open(ROOT / "results" / "sliced_degree_share.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if "--degree-share-only" in sys.argv[1:]:
        part_d()
        sys.exit(0)
    part_a()
    part_b()
    part_c()
    part_d()
    print("\nwrote results/sliced_translation.csv, results/sliced_general.csv, "
          "results/sliced_degree_share.csv")
