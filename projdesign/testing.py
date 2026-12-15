"""Permutation tests built on the projected energy statistic.

This is where a design stops being a variance and becomes a decision.  The
two-sample energy test rejects when

    Ecal(X, Y)  >  q_{1-alpha}( permutation null ) ,

and the projected statistic can be substituted for ``Ecal`` throughout.  Two
facts organise the module.

**Validity is free.**  Under ``H_0`` the pooled sample is exchangeable, so for
*any* design ``U`` -- good, bad, random, or adversarial, fixed before seeing the
data -- the permutation distribution of the projected statistic is its exact
null distribution.  The test has exactly its nominal level whatever the design.
A design can therefore only be judged on **power**, which is what makes the
variance criterion of the paper the right one and not merely a convenient one.

**Cost is the point.**  A permutation test needs ``B + 1`` evaluations of the
statistic.  The exact statistic costs ``O(m^2 p)`` to build a distance matrix
once and ``O(m^2)`` per permutation; the projected statistic costs
``O(n m (p + log m))`` once and ``O(n m)`` per permutation, because *the
projections and their sort order do not change when labels are permuted*.  Both
are implemented that way here, so the timings compare algorithms rather than
implementations.

``permutation_test`` is the entry point; ``rejection_rate`` repeats it.
"""

from __future__ import annotations

import numpy as np

from .core import C_unbiased
from .estimators import random_rotation

__all__ = [
    "label_matrix",
    "projected_energy_permutations",
    "exact_energy_permutations",
    "permutation_test",
    "rejection_rate",
]


def label_matrix(m1: int, m2: int, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """``(n_perm + 1, m)`` 0/1 matrix; row 0 is the observed labelling.

    Row ``b > 0`` is a uniformly random relabelling, which is what makes the
    resulting test exact rather than asymptotic.
    """
    m = m1 + m2
    L = np.zeros((n_perm + 1, m), dtype=np.float64)
    L[0, :m1] = 1.0
    for b in range(1, n_perm + 1):
        L[b, rng.permutation(m)[:m1]] = 1.0
    return L


def projected_energy_permutations(P: np.ndarray, L: np.ndarray, m1: int, m2: int,
                                  C: float | None = None) -> np.ndarray:
    """Projected energy statistic for every row of ``L``, in ``O(n m (log m + B))``.

    ``P`` is ``(m, n)``, the pooled sample already projected onto the design.
    For each direction the pooled values are sorted **once**; a permutation then
    only changes which sorted positions carry which label, and the three sums

        S_XX = 2 sum_r 1[r in X] (2 c_r - m1 - 1) z_(r) ,     c_r = rank within X
        S_YY  likewise,        S_XY = (T - S_XX - S_YY) / 2

    follow from cumulative counts.  ``T``, the pooled sum of all pairwise
    distances, is permutation invariant and computed once per direction.
    """
    m, n = P.shape
    out = np.zeros(L.shape[0], dtype=float)
    ranks = 2.0 * np.arange(1, m + 1) - m - 1
    for i in range(n):
        order = np.argsort(P[:, i], kind="stable")
        z = P[order, i]
        T = 2.0 * float(ranks @ z)
        A = L[:, order]
        cA = np.cumsum(A, axis=1)
        Sxx = 2.0 * ((A * (2.0 * cA - m1 - 1.0)) @ z)
        Bm = 1.0 - A
        cB = np.cumsum(Bm, axis=1)
        Syy = 2.0 * ((Bm * (2.0 * cB - m2 - 1.0)) @ z)
        Sxy = 0.5 * (T - Sxx - Syy)
        out += 2.0 * Sxy / (m1 * m2) - Sxx / m1 ** 2 - Syy / m2 ** 2
    if C is None:
        C = 1.0
    return C * out


def exact_energy_permutations(D: np.ndarray, L: np.ndarray, m1: int, m2: int) -> np.ndarray:
    """Euclidean energy statistic for every row of ``L``, from a prebuilt distance matrix.

    ``D`` is the ``(m, m)`` matrix of Euclidean interpoint distances, built once
    in ``O(m^2 p)``.  Each permutation then costs ``O(m^2)``, which is what makes
    the exact test expensive relative to the projected one and is the cost the
    method exists to avoid.
    """
    A = L
    Bm = 1.0 - L
    AD = A @ D
    BD = Bm @ D
    Sxx = np.einsum("bi,bi->b", AD, A)
    Syy = np.einsum("bi,bi->b", BD, Bm)
    Sxy = np.einsum("bi,bi->b", AD, Bm)
    return 2.0 * Sxy / (m1 * m2) - Sxx / m1 ** 2 - Syy / m2 ** 2


def permutation_test(X: np.ndarray, Y: np.ndarray, rng: np.random.Generator,
                     U: np.ndarray | None = None, n_perm: int = 199,
                     alpha: float = 0.05, rotate: bool = True,
                     D: np.ndarray | None = None) -> dict:
    """One permutation test.  ``U = None`` runs the exact Euclidean statistic.

    When ``U`` is given and ``rotate`` is True a fresh Haar rotation is drawn and
    applied to the design before projecting -- the estimator of the paper.  The
    *same* rotated design is then used for the observed statistic and for every
    permutation, which is what keeps the test exact: conditionally on the design,
    the statistic is a fixed function of the labelled pooled sample.

    Returns the statistic, the p-value and the reject flag.  ``D`` may be passed
    to reuse a distance matrix across designs on identical data.
    """
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    m1, m2 = X.shape[0], Y.shape[0]
    L = label_matrix(m1, m2, n_perm, rng)
    Z = np.vstack([X, Y])

    if U is None:
        if D is None:
            D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
        stats = exact_energy_permutations(D, L, m1, m2)
    else:
        p, n = U.shape
        UU = (random_rotation(p, rng) @ U) if rotate else U
        stats = projected_energy_permutations(Z @ UU, L, m1, m2, C=C_unbiased(n, p))

    obs = stats[0]
    # p-value with the observed statistic included, so the test is exact.
    pval = float((1.0 + np.sum(stats[1:] >= obs)) / (n_perm + 1.0))
    return {"stat": float(obs), "pvalue": pval, "reject": bool(pval <= alpha)}


def rejection_rate(sampler, rng: np.random.Generator, n_rep: int, **kw) -> float:
    """Fraction of ``n_rep`` independent replications in which the test rejects.

    ``sampler(rng)`` returns a fresh ``(X, Y)`` pair; remaining keyword arguments
    go to :func:`permutation_test`.  Under ``H_0`` this estimates the size, which
    should sit at the nominal level for every design; under an alternative it
    estimates the power, which should not.
    """
    hits = 0
    for _ in range(n_rep):
        X, Y = sampler(rng)
        hits += permutation_test(X, Y, rng, **kw)["reject"]
    return hits / n_rep
