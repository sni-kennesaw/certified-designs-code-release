"""Distance-based statistics computed through projection designs.

The central structural fact (Proposition: exact decomposition) is that the
surrogate norm ||v||_U = C sum_i |u_i^T v| makes the *multivariate* energy
statistic collapse into a weighted sum of *univariate* energy statistics along
the design directions:

    E_U(F, G) = C * sum_i  E_1( u_i^T X , u_i^T Y ).

So the projected statistic is not an approximation of a multivariate object --
it is an exact statistic for a different (polyhedral) norm.
"""

from __future__ import annotations

import numpy as np

from .core import C_unbiased, kappa

__all__ = [
    "pairwise_abs_sum_within",
    "pairwise_abs_sum_cross",
    "energy_distance_1d",
    "energy_distance_exact",
    "energy_distance_projected",
    "random_rotation",
    "energy_distance_randomised",
    "dcov2_exact",
    "dcov2_projected",
]


# ----------------------------------------------------------------------------
# O(m log m) univariate primitives
# ----------------------------------------------------------------------------

def pairwise_abs_sum_within(x: np.ndarray) -> float:
    """sum_{k,l} |x_k - x_l| in O(m log m)."""
    x = np.sort(np.asarray(x, dtype=float))
    m = x.size
    i = np.arange(1, m + 1)
    return float(2.0 * np.sum((2 * i - m - 1) * x))


def pairwise_abs_sum_cross(x: np.ndarray, y: np.ndarray) -> float:
    """sum_{k,l} |x_k - y_l| in O((m1 + m2) log(m1 + m2))."""
    x = np.asarray(x, dtype=float)
    ys = np.sort(np.asarray(y, dtype=float))
    m2 = ys.size
    cs = np.concatenate([[0.0], np.cumsum(ys)])
    k = np.searchsorted(ys, x, side="right")
    below = k * x - cs[k]
    above = (cs[m2] - cs[k]) - (m2 - k) * x
    return float(np.sum(below + above))


def energy_distance_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sample energy distance for univariate samples, O(m log m).

    E_1 = 2/(m1 m2) sum|x-y| - 1/m1^2 sum|x-x'| - 1/m2^2 sum|y-y'|  >= 0.
    """
    m1, m2 = len(x), len(y)
    cross = pairwise_abs_sum_cross(x, y)
    wx = pairwise_abs_sum_within(x)
    wy = pairwise_abs_sum_within(y)
    return 2.0 * cross / (m1 * m2) - wx / m1**2 - wy / m2**2


def energy_distance_exact(X: np.ndarray, Y: np.ndarray) -> float:
    """Two-sample energy distance under the Euclidean norm, O((m1+m2)^2 p)."""
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    m1, m2 = X.shape[0], Y.shape[0]
    d_xy = np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=2).sum()
    d_xx = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2).sum()
    d_yy = np.linalg.norm(Y[:, None, :] - Y[None, :, :], axis=2).sum()
    return 2.0 * d_xy / (m1 * m2) - d_xx / m1**2 - d_yy / m2**2


def energy_distance_projected(X: np.ndarray, Y: np.ndarray, U: np.ndarray,
                              C: float | None = None) -> float:
    """Projected energy statistic  C * sum_i E_1(u_i^T X, u_i^T Y).

    Total cost O(n (m1 + m2) log(m1 + m2)) after the O(n m p) projection.
    """
    p, n = U.shape
    if C is None:
        C = C_unbiased(n, p)
    PX = X @ U            # (m1, n)
    PY = Y @ U            # (m2, n)
    return C * sum(energy_distance_1d(PX[:, i], PY[:, i]) for i in range(n))


def random_rotation(p: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-random Q in O(p^3) via QR of a Gaussian matrix (sign-corrected)."""
    A = rng.normal(size=(p, p))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


def energy_distance_randomised(X, Y, U, rng, n_rot: int = 1):
    """Randomly-rotated-design estimator: average over ``n_rot`` Haar rotations.

    Unbiased for the Euclidean energy distance (Theorem: unbiasedness), hence
    the resulting test is consistent, unlike a fixed design.
    """
    p, n = U.shape
    C = C_unbiased(n, p)
    vals = []
    for _ in range(n_rot):
        Q = random_rotation(p, rng)
        vals.append(energy_distance_projected(X, Y, Q @ U, C=C))
    return float(np.mean(vals))


# ----------------------------------------------------------------------------
# Distance covariance (the decomposition carries over with a double sum)
# ----------------------------------------------------------------------------

def _double_centre(D: np.ndarray) -> np.ndarray:
    return D - D.mean(0, keepdims=True) - D.mean(1, keepdims=True) + D.mean()


def dcov2_exact(X: np.ndarray, Y: np.ndarray) -> float:
    """V-statistic distance covariance^2 under Euclidean norms, O(m^2)."""
    A = _double_centre(np.linalg.norm(X[:, None] - X[None, :], axis=2))
    B = _double_centre(np.linalg.norm(Y[:, None] - Y[None, :], axis=2))
    return float((A * B).mean())


def dcov2_projected(X, Y, UX, UY) -> float:
    """dCov^2 under the two surrogate norms.

    Because the surrogate norms are linear in the univariate distance matrices,

        dCov^2_{U,W}(X, Y) = C_X C_Y sum_{i,j} dCov^2( u_i^T X , w_j^T Y ),

    i.e. n_X n_Y univariate distance covariances.
    """
    px, nx = UX.shape
    py, ny = UY.shape
    CX, CY = C_unbiased(nx, px), C_unbiased(ny, py)
    A = _double_centre(np.abs((X @ UX)[:, None, :] - (X @ UX)[None, :, :]).sum(2))
    B = _double_centre(np.abs((Y @ UY)[:, None, :] - (Y @ UY)[None, :, :]).sum(2))
    return float(CX * CY * (A * B).mean())
