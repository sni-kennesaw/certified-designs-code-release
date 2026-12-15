"""Sliced Wasserstein distances: a second instance of the framework.

The sliced Wasserstein distance of order ``q``,

    SW_q^q(mu, nu) = int_{S^{p-1}} W_q^q( u_# mu , u_# nu ) dsigma(u) ,

replaces an intractable ``p``-dimensional optimal-transport problem by an average
of one-dimensional ones, each solved by sorting.  It is the same device as the
projected energy statistic, applied to a different integrand, and it is used
throughout operations research wherever a Wasserstein distance must be evaluated
at scale -- distributionally robust optimisation, simulation output comparison,
and generative model fitting among them.

``framework.py`` says the design problem is the same problem: the estimator is
unbiased under a Haar rotation, its variance is a kernel energy, and the kernel
is positive definite.  What changes is the kernel, and with it which designs are
optimal.  Three cases are separated here.

``q = 1``, translation family.  If ``nu`` is ``mu`` shifted by ``delta``, then
    ``W_1(u_# mu, u_# nu) = |u^T delta|`` for **every** ``mu``.  The integrand is
    exactly the one behind the energy distance, so the kernel is ``Phi`` and the
    optimal designs are the certified designs of the main theory, unchanged.
    Sliced ``W_1`` on a translation family and the energy distance are the same
    design problem (``sw1_translation_is_phi``).

``q = 2``, translation family.  ``W_2^2(u_# mu, u_# nu) = (u^T delta)^2`` is a
    *quadratic* in ``u``.  Its kernel has exactly two nonzero Gegenbauer
    coefficients, and every unit-norm tight frame with ``n >= p`` directions
    drives the variance to **exactly zero** (``Theorem: tight frames are exact``).
    The estimator is not approximate -- it returns ``||delta||^2 / p`` with no
    error, from ``p`` directions, while ``n`` i.i.d. directions retain relative
    RMSE ``sqrt(2(p-1)/((p+2) n))``.  ``sw2_translation_kernel`` gives the kernel
    and ``sw2_iid_relative_rmse`` the baseline.

``q = 2``, general.  For unequal covariances the integrand is not polynomial and
    the kernel has no closed form; it is estimated by
    ``framework.kernel_from_integrand`` and certified by
    ``framework.certify_kernel``.  The variance reduction is then a finite
    number, reported with a certificate, rather than infinite.
"""

from __future__ import annotations

import numpy as np

from .certify import gegenbauer
from .framework import SphericalKernel
from .core import kappa

__all__ = [
    "wasserstein_1d",
    "sliced_wasserstein",
    "sliced_wasserstein_randomised",
    "sw2_gaussian_integrand",
    "sw2_gaussian_reference",
    "sw2_translation_kernel",
    "sw2_translation_target",
    "sw2_iid_relative_rmse",
    "sw1_translation_is_phi",
    "random_rotation",
]


# ---------------------------------------------------------------------------
# One-dimensional Wasserstein by sorting
# ---------------------------------------------------------------------------

def wasserstein_1d(x: np.ndarray, y: np.ndarray, q: float = 2.0) -> float:
    """``W_q^q`` between two univariate empirical measures, ``O(m log m)``.

    Equal sample sizes use the order-statistic identity
    ``W_q^q = (1/m) sum_r |x_(r) - y_(r)|^q``.  Unequal sizes integrate the
    quantile difference over the merged grid of breakpoints, which is exact for
    empirical measures because both quantile functions are then piecewise
    constant on that grid.
    """
    x = np.sort(np.asarray(x, dtype=float))
    y = np.sort(np.asarray(y, dtype=float))
    m1, m2 = x.size, y.size
    if m1 == m2:
        return float(np.mean(np.abs(x - y) ** q))
    cuts = np.union1d(np.arange(1, m1 + 1) / m1, np.arange(1, m2 + 1) / m2)
    widths = np.diff(np.concatenate([[0.0], cuts]))
    probe = cuts - widths / 2.0
    ix = np.clip((probe * m1).astype(int), 0, m1 - 1)
    iy = np.clip((probe * m2).astype(int), 0, m2 - 1)
    return float(np.sum(widths * np.abs(x[ix] - y[iy]) ** q))


def sliced_wasserstein(X: np.ndarray, Y: np.ndarray, U: np.ndarray,
                       q: float = 2.0) -> float:
    """``(1/n) sum_i W_q^q(u_i^T X, u_i^T Y)`` -- the design estimator of ``SW_q^q``.

    Cost ``O(n m (p + log m))``: one projection and one sort per direction.
    """
    PX = np.asarray(X) @ U
    PY = np.asarray(Y) @ U
    n = U.shape[1]
    return float(np.mean([wasserstein_1d(PX[:, i], PY[:, i], q) for i in range(n)]))


def random_rotation(p: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-random ``Q`` in ``O(p^3)`` via sign-corrected QR of a Gaussian matrix."""
    A = rng.normal(size=(p, p))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


def sliced_wasserstein_randomised(X, Y, U, rng, q: float = 2.0, n_rot: int = 1) -> float:
    """Randomly rotated design estimator of ``SW_q^q``: unbiased for every ``U``."""
    p = U.shape[0]
    return float(np.mean([sliced_wasserstein(X, Y, random_rotation(p, rng) @ U, q)
                          for _ in range(n_rot)]))


# ---------------------------------------------------------------------------
# Gaussian closed forms
# ---------------------------------------------------------------------------

def sw2_gaussian_integrand(Uc: np.ndarray, delta: np.ndarray,
                           S1: np.ndarray, S2: np.ndarray) -> np.ndarray:
    """``h(u) = W_2^2(u_# N(m1,S1), u_# N(m2,S2))`` for directions in the rows of ``Uc``.

    A univariate projection of a Gaussian is Gaussian, and
    ``W_2^2(N(a, s^2), N(b, t^2)) = (a-b)^2 + (s-t)^2``, so

        h(u) = (u^T delta)^2 + ( sqrt(u^T S1 u) - sqrt(u^T S2 u) )^2 ,
        delta = m1 - m2 .

    The first term is quadratic in ``u``; the second is not, and vanishes exactly
    when ``S1 = S2``.
    """
    Uc = np.atleast_2d(np.asarray(Uc, dtype=float))
    a = Uc @ np.asarray(delta, dtype=float)
    s1 = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Uc, S1, Uc), 0.0))
    s2 = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", Uc, S2, Uc), 0.0))
    return a ** 2 + (s1 - s2) ** 2


def sw2_gaussian_reference(delta: np.ndarray, S1: np.ndarray, S2: np.ndarray,
                           n_mc: int = 4_000_000, seed: int = 0) -> tuple[float, float]:
    """High-accuracy ``(SW_2^2, standard error)`` for two Gaussians, by Monte Carlo.

    Used only as ground truth against which design estimators are scored, so its
    own error is reported and kept an order of magnitude below the errors being
    measured.
    """
    rng = np.random.default_rng(seed)
    p = len(delta)
    acc, acc2, done = 0.0, 0.0, 0
    block = 200_000
    while done < n_mc:
        b = min(block, n_mc - done)
        W = rng.normal(size=(b, p))
        W /= np.linalg.norm(W, axis=1, keepdims=True)
        v = sw2_gaussian_integrand(W, delta, S1, S2)
        acc += v.sum()
        acc2 += (v ** 2).sum()
        done += b
    mean = acc / n_mc
    var = max(acc2 / n_mc - mean ** 2, 0.0)
    return float(mean), float(np.sqrt(var / n_mc))


# ---------------------------------------------------------------------------
# The translation family: a kernel with two coefficients, and exact designs
# ---------------------------------------------------------------------------

def sw2_translation_target(delta: np.ndarray, p: int | None = None) -> float:
    """``SW_2^2(mu, mu + delta) = ||delta||^2 / p``, for every ``mu``.

    Because ``u_#(mu + delta)`` is ``u_# mu`` translated by ``u^T delta``, so
    ``W_2^2 = (u^T delta)^2``, whose spherical mean is ``||delta||^2 / p``.
    """
    delta = np.asarray(delta, dtype=float)
    p = len(delta) if p is None else p
    return float(delta @ delta) / p


def sw2_translation_kernel(p: int, delta_norm: float = 1.0) -> SphericalKernel:
    """Kernel of the integrand ``h(u) = (u^T delta)^2``.

    Writing ``t = u^T delta / ||delta||`` and using ``P^{(p)}_2(t) = (p t^2 - 1)/(p-1)``,
    the integrand has harmonic content only in degrees 0 and 2, so by the
    harmonic-transfer theorem the kernel is the two-term expansion

        K(r) = ||delta||^4 [ 1/p^2 + 2(p-1)/(p^2 (p+2)) * P^{(p)}_2(r) ] ,

    whose coefficients are ``(E h)^2`` and ``Var(h)``.  ``K`` is a quadratic
    polynomial in ``r``, so the Delsarte--Yudin program is solved exactly by
    ``g = K`` and the bound it returns is attained precisely when ``M_2 = 0``,
    i.e. by unit-norm tight frames -- which then have **zero** variance.
    """
    c0 = 1.0 / p ** 2
    c2 = 2.0 * (p - 1) / (p ** 2 * (p + 2))
    s = float(delta_norm) ** 4

    def fn(r):
        r = np.clip(np.asarray(r, dtype=float), -1.0, 1.0)
        P2 = (p * r ** 2 - 1.0) / (p - 1.0)
        return s * (c0 + c2 * P2)

    # |K'(r)| = s c2 |dP2/dr| = s c2 * 2 p |r| / (p-1) <= 2 s c2 p / (p-1)
    lip = s * c2 * 2.0 * p / (p - 1.0)
    return SphericalKernel(fn=fn, p=p, lipschitz=lip, mean=s * c0,
                           name=f"SW2-translation(p={p})")


def sw2_iid_relative_rmse(n: int, p: int) -> float:
    """Relative RMSE of the i.i.d.-direction estimator of ``SW_2^2`` on a translation family.

    ``Var((u^T d)^2) / (E (u^T d)^2)^2 = 2(p-1)/(p+2)``, so ``n`` independent
    directions give relative RMSE ``sqrt( 2(p-1) / ((p+2) n) )`` -- against zero
    for any tight frame.  The efficiency gain is not large; it is infinite.
    """
    return float(np.sqrt(2.0 * (p - 1) / ((p + 2.0) * n)))


def sw1_translation_is_phi(p: int) -> dict:
    """The identification ``SW_1`` on a translation family == the energy-distance design problem.

    ``W_1(u_# mu, u_# (mu + delta)) = |u^T delta|`` for every ``mu``, so the
    integrand is ``h(u) = |u^T delta|``, the spherical mean is
    ``SW_1 = kappa_p ||delta||``, and the kernel is ``||delta||^2 Phi`` -- the
    kernel of the main theory.  Hence every design certified in this paper for
    the energy distance is certified, with the same constant, for sliced ``W_1``.
    """
    return {"p": p, "target_coeff": kappa(p), "kernel": "Phi",
            "note": "SW_1 translation family and the energy distance share a design problem"}
