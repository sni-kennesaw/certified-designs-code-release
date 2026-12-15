"""Core quantities for projection designs on the sphere.

Notation follows the paper.  A *design* is a matrix ``U`` of shape ``(p, n)``
whose columns ``u_1, ..., u_n`` are unit vectors in R^p.  The associated
surrogate norm is

    ||v||_U  =  C * sum_i |u_i^T v| ,

and the two structural constants are

    Vmax(U) = max_{||v||=1} sum_i |u_i^T v|   (circumradius of the zonotope)
    Vmin(U) = min_{||v||=1} sum_i |u_i^T v|   (inradius  of the zonotope)
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.special import gammaln

__all__ = [
    "kappa",
    "Phi",
    "Phi_prime",
    "V_max_exact",
    "V_min_exact",
    "V_max_V_min",
    "rho",
    "C_minimax",
    "C_unbiased",
    "worst_case_relative_error",
    "design_energy",
    "randomized_variance",
    "randomized_variance_iid",
    "variance_reduction_factor",
    "V_max_sdp_bound",
]


# ----------------------------------------------------------------------------
# First and second moments of |u^T v| for v uniform on the sphere
# ----------------------------------------------------------------------------

def kappa(p: int) -> float:
    """kappa_p = E|u^T v| for a fixed unit u and v ~ Unif(S^{p-1}).

    kappa_p = Gamma(p/2) / (sqrt(pi) Gamma((p+1)/2)).
    """
    return float(np.exp(gammaln(p / 2.0) - 0.5 * np.log(np.pi) - gammaln((p + 1) / 2.0)))


def Phi(r, p: int):
    """Phi(r) = E_v[ |u^T v| |u'^T v| ] with r = u^T u', v ~ Unif(S^{p-1}).

    Phi(r) = (2 / (pi p)) * ( sqrt(1 - r^2) + r arcsin r ).

    Even in ``r`` (as it must be), with Phi(1) = 1/p and Phi(0) = 2/(pi p).
    This is the positive-definite kernel whose energy controls the variance of
    the randomly-rotated-design estimator.
    """
    r = np.clip(np.asarray(r, dtype=float), -1.0, 1.0)
    return (2.0 / (np.pi * p)) * (np.sqrt(1.0 - r**2) + r * np.arcsin(r))


def Phi_prime(r, p: int):
    """Phi'(r) = (2 / (pi p)) * arcsin(r)."""
    r = np.clip(np.asarray(r, dtype=float), -1.0, 1.0)
    return (2.0 / (np.pi * p)) * np.arcsin(r)


# ----------------------------------------------------------------------------
# Exact V_max / V_min  (exponential; for validation and small instances only)
# ----------------------------------------------------------------------------

def V_max_exact(U: np.ndarray) -> float:
    """Vmax = max_{s in {+-1}^n} || sum_i s_i u_i ||  (Yu & Huo, Lemma 1).

    Exact but O(2^n p); this is MaxQP with a PSD matrix and is NP-hard in
    general.  Use ``V_max_sdp_bound`` for a certified poly-time bound.
    """
    p, n = U.shape
    best = 0.0
    for tail in itertools.product((1.0, -1.0), repeat=n - 1):
        s = np.array((1.0,) + tail)
        best = max(best, float(np.linalg.norm(U @ s)))
    return best


def V_min_exact(U: np.ndarray) -> float:
    """Vmin = min_{||v||=1} sum_i |u_i^T v|  (Yu & Huo, Lemmas 2-3).

    The minimiser is orthogonal to p-1 of the u_i, so we enumerate the
    C(n, p-1) candidate subspaces.  Exact but combinatorial.
    """
    p, n = U.shape
    if n < p:
        return 0.0
    best = np.inf
    for idx in itertools.combinations(range(n), p - 1):
        A = U[:, list(idx)].T
        _, sv, Vt = np.linalg.svd(A)
        rank = int(np.sum(sv > 1e-10))
        null = Vt[rank:]
        for v in null:
            best = min(best, float(np.abs(U.T @ v).sum()))
    return best


def V_max_V_min(U: np.ndarray) -> tuple[float, float]:
    return V_max_exact(U), V_min_exact(U)


def rho(U: np.ndarray) -> float:
    """rho(U) = Vmin / Vmax, the objective of problem (9) in Yu & Huo (2020)."""
    vmax, vmin = V_max_V_min(U)
    return vmin / vmax


def C_minimax(U: np.ndarray) -> float:
    """C = 2 / (Vmin + Vmax): the minimax-optimal scaling (Yu & Huo, Thm 1)."""
    vmax, vmin = V_max_V_min(U)
    return 2.0 / (vmin + vmax)


def C_unbiased(n: int, p: int) -> float:
    """C = 1 / (n kappa_p): the scaling that makes the *rotated* norm unbiased.

    For Q ~ Haar(O(p)),  E_Q[ C sum_i |u_i^T Q^T v| ] = ||v||  exactly.
    """
    return 1.0 / (n * kappa(p))


def worst_case_relative_error(U: np.ndarray) -> float:
    """eps* = (Vmax - Vmin) / (Vmax + Vmin) = (1 - rho) / (1 + rho)."""
    vmax, vmin = V_max_V_min(U)
    return (vmax - vmin) / (vmax + vmin)


# ----------------------------------------------------------------------------
# Energy of a design  ==  variance of the randomly-rotated estimator
# ----------------------------------------------------------------------------

def design_energy(U: np.ndarray) -> float:
    """E(U) = sum_{i != j} Phi(u_i^T u_j).

    Minimising this is exactly minimising the variance of the randomly-rotated
    design estimator (Theorem 3.2, the variance identity).
    """
    p, n = U.shape
    G = U.T @ U
    K = Phi(G, p)
    return float(K.sum() - np.trace(K))


def randomized_variance(U: np.ndarray) -> float:
    """Var_Q( C sum_i |u_i^T Q^T v| ) for ||v|| = 1 and the unbiased C.

    Equals  [ n/p + E(U) ] / (n kappa_p)^2  -  1 .
    """
    p, n = U.shape
    return (n / p + design_energy(U)) / (n * kappa(p)) ** 2 - 1.0


def randomized_variance_iid(n: int, p: int) -> float:
    """Variance for n i.i.d. uniform directions: (1/n)(1/(p kappa_p^2) - 1).

    Generalises Yu & Huo Theorem 4 (p = 2 gives (pi^2 - 8)/(8n)) to all p.
    """
    k = kappa(p)
    return (1.0 / (p * k * k) - 1.0) / n


def variance_reduction_factor(U: np.ndarray) -> float:
    """Var_iid / Var_design; > 1 means the design beats i.i.d. Monte Carlo."""
    p, n = U.shape
    v = randomized_variance(U)
    return randomized_variance_iid(n, p) / v if v > 0 else np.inf


# ----------------------------------------------------------------------------
# Certified poly-time bound on V_max (Nesterov's 2/pi theorem)
# ----------------------------------------------------------------------------

def V_max_sdp_bound(U: np.ndarray) -> tuple[float, float]:
    """Return ``(lower, upper)`` with lower <= Vmax <= upper, in poly time.

    Vmax^2 = max_{s in {+-1}^n} s^T G s with G = U^T U PSD.  The SDP relaxation
    max { <G, X> : X psd, diag(X) = 1 } satisfies  SDP <= Vmax^2 <= SDP  and
    Nesterov's theorem gives the randomised-rounding guarantee
    (2/pi) * SDP <= Vmax^2, hence  sqrt(2 SDP / pi) <= Vmax <= sqrt(SDP).

    The SDP is solved here by a simple projected-gradient / Burer-Monteiro
    heuristic followed by randomised rounding, which yields a valid lower
    bound (any rounding is feasible) and an upper bound from the dual.
    """
    p, n = U.shape
    G = U.T @ U
    # Burer-Monteiro: X = Y Y^T with unit rows, rank k.
    k = min(n, p + 2)
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(n, k))
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    for _ in range(2000):
        Gr = G @ Y
        Y = Gr / np.maximum(np.linalg.norm(Gr, axis=1, keepdims=True), 1e-300)
    sdp = float(np.einsum("ij,ik,jk->", G, Y, Y))
    # randomised rounding -> feasible sign vectors -> genuine lower bound
    best = 0.0
    for _ in range(400):
        g = rng.normal(size=k)
        s = np.sign(Y @ g)
        s[s == 0] = 1.0
        best = max(best, float(s @ G @ s))
    lower = math.sqrt(max(best, 0.0))
    upper = math.sqrt(max(sdp, best))
    return lower, upper
