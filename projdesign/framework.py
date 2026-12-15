"""The general randomised-design framework.

Everything in ``core.py`` is one instance of the following.  Let ``h`` be a
function on the sphere -- an *integrand* -- and let the quantity of interest be
its spherical mean

    T = int_{S^{p-1}} h(u) dsigma(u) .

Given a design ``U`` (unit columns) and a Haar rotation ``Q``, the *randomly
rotated design estimator* is

    That(U, Q) = (1/n) sum_i h(Q u_i) .

Two facts hold for every ``h``, with no structure assumed beyond square
integrability:

1.  ``That`` is exactly unbiased for ``T``, because ``Q u_i ~ sigma`` marginally.

2.  Its variance is a *kernel energy* of the design,

        Var_Q(That) = [ n K(1) + Kcal_K(U) ] / n^2  -  T^2,
        Kcal_K(U)   = sum_{i != j} K(u_i^T u_j),
        K(r)        = E_Q[ h(Qu) h(Qu') ]   for  r = u^T u',

    and ``K`` is *always* positive definite on the sphere, because it is the
    Gram kernel of the family ``{Q -> h(Qu)}`` in ``L^2(O(p))``.

Positive definiteness is the only hypothesis the Delsarte--Yudin certificate of
``certify.py`` needs.  So the certificate is not special to the energy distance:
it applies verbatim to *any* projection estimator of this form, once the
Gegenbauer coefficients of its kernel are known, and those are computed here by
quadrature for an arbitrary ``K`` (``kernel_coefficients``).

The harmonic content of ``K`` is exactly the harmonic content of ``h``:

    K = sum_k ||h_k||^2 P^{(p)}_k ,       h = sum_k h_k  (harmonic decomposition)

(``Theorem: harmonic transfer``).  Two consequences drive the applications:

*   A design whose degree-``k`` moment ``M_k`` vanishes annihilates the degree-``k``
    contribution to the variance **for every integrand simultaneously**.  Good
    designs are therefore reusable across problems; they are not tuned to one.

*   If ``h`` is a polynomial of degree ``<= t`` in ``u`` and ``{+-u_i}`` is a
    spherical ``t``-design, the estimator has **zero variance** -- it is exact
    from ``n`` directions.  ``exactness_degree`` reports how far up that
    hierarchy a given design climbs.

The instance ``h(u) = |u^T v| / kappa_p`` recovers ``Phi`` and the energy-distance
theory of ``core.py``; ``sliced.py`` supplies two more.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import roots_jacobi

from .certify import gegenbauer, harmonic_dim, harmonic_moments, phi_coefficient
from .core import Phi, kappa

__all__ = [
    "SphericalKernel",
    "kernel_coefficients",
    "kernel_from_integrand",
    "kernel_envelope",
    "empirical_kernel",
    "energy_kernel",
    "design_energy_general",
    "variance_general",
    "variance_iid_general",
    "centred_kernel",
    "variance_centred",
    "simulate_variance",
    "exactness_degree",
    "polynomial_certificate",
    "certify_kernel",
]


# ---------------------------------------------------------------------------
# Gegenbauer analysis of an arbitrary kernel
# ---------------------------------------------------------------------------

def _jacobi_rule(p: int, nodes: int):
    """Gauss--Jacobi nodes/weights for the law of t = u^T v, v ~ Unif(S^{p-1}).

    That law has density ``c_p (1 - t^2)^{(p-3)/2}`` on ``[-1, 1]`` with
    ``c_p = Gamma(p/2) / (sqrt(pi) Gamma((p-1)/2))``.  Weights are normalised to
    sum to one, so ``w @ f(t)`` is ``E[f(t)]``.
    """
    a = (p - 3) / 2.0
    t, w = roots_jacobi(nodes, a, a)
    return t, w / w.sum()


def kernel_coefficients(K: Callable[[np.ndarray], np.ndarray], kmax: int, p: int,
                        nodes: int | None = None) -> np.ndarray:
    """Gegenbauer coefficients ``K_hat_0..K_hat_kmax`` of ``K = sum_k K_hat_k P^{(p)}_k``.

    Uses ``K_hat_k = d_k E[ K(t) P^{(p)}_k(t) ]`` -- the reproducing identity
    ``E[P_k P_l] = delta_{kl} / d_k`` -- evaluated by Gauss--Jacobi quadrature,
    which is exact for polynomial ``K`` of degree ``< 2 * nodes - kmax``.

    For a positive-definite ``K`` every coefficient is nonnegative (Schoenberg);
    small negative values in the output are quadrature error and are the natural
    diagnostic for having taken ``nodes`` too small.
    """
    if nodes is None:
        nodes = max(400, 4 * kmax + 100)
    t, w = _jacobi_rule(p, nodes)
    P = gegenbauer(kmax, t, p)                     # (kmax+1, nodes)
    vals = np.asarray(K(t), dtype=float)
    dk = np.array([harmonic_dim(k, p) for k in range(kmax + 1)], dtype=float)
    return dk * (P * (w * vals)).sum(axis=1)


@dataclass
class SphericalKernel:
    """A positive-definite kernel ``K(r)`` on ``S^{p-1}``, with what the LP needs.

    ``fn``        callable ``r -> K(r)``, vectorised, valid on ``[-1, 1]``.
    ``p``         ambient dimension.
    ``lipschitz`` an upper bound on ``|K'|`` over ``[-1, 1]``; used only to
                  charge an exact margin when the LP enforces ``g <= K`` on a
                  grid.  ``None`` means "estimate it by differencing", which is
                  adequate for smooth kernels but is a numerical claim.
    ``mean``      ``K_hat_0 = T^2`` if known in closed form.
    """

    fn: Callable[[np.ndarray], np.ndarray]
    p: int
    lipschitz: float | None = None
    mean: float | None = None
    name: str = "kernel"

    def __call__(self, r):
        return np.asarray(self.fn(np.asarray(r, dtype=float)), dtype=float)

    def coefficients(self, kmax: int, nodes: int | None = None) -> np.ndarray:
        return kernel_coefficients(self.fn, kmax, self.p, nodes=nodes)

    def lipschitz_bound(self, grid: int = 200_001) -> float:
        if self.lipschitz is not None:
            return float(self.lipschitz)
        t = np.linspace(-1.0, 1.0, grid)
        v = self(t)
        return float(np.abs(np.diff(v)).max() / (t[1] - t[0]))


def energy_kernel(p: int) -> SphericalKernel:
    """``Phi`` as a :class:`SphericalKernel`.  ``|Phi'| = (2/(pi p))|asin r| <= 1/p``."""
    return SphericalKernel(fn=lambda r: Phi(r, p), p=p, lipschitz=1.0 / p,
                           mean=kappa(p) ** 2, name="Phi")


# ---------------------------------------------------------------------------
# Building a kernel from an integrand
# ---------------------------------------------------------------------------

def kernel_from_integrand(h: Callable[[np.ndarray], np.ndarray], p: int,
                          n_rot: int = 20_000, n_grid: int = 129,
                          seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Estimate ``K(r) = E_Q[h(Qu) h(Qu')]`` on a grid of ``r``, by simulation.

    ``h`` takes an array of shape ``(N, p)`` of unit vectors and returns ``(N,)``.

    Applying a Haar ``Q`` to a fixed pair at inner product ``r`` is the same law
    as drawing a uniformly random orthonormal pair ``(a, b)`` and forming

        w = a,      w' = r a + sqrt(1 - r^2) b ,

    which costs ``O(p)`` per sample instead of the ``O(p^3)`` of generating the
    rotation.  That is what is done here.

    Returns ``(r_grid, K_hat, se)`` with ``se`` the pointwise Monte Carlo
    standard error.  That error is **not** cosmetic: a Delsarte--Yudin bound
    computed against ``K_hat`` is not a bound on the true problem, and can come
    out *above* the achieved energy, which is how one detects that it was never
    valid.  Use :func:`kernel_envelope` to turn ``(K_hat, se)`` into a kernel
    that is a rigorous under-estimate at a stated confidence, and certify against
    that.  ``sliced.py`` gives closed forms where they exist.
    """
    rng = np.random.default_rng(seed)
    rs = np.cos(np.linspace(0.0, np.pi, n_grid))

    A = rng.normal(size=(n_rot, p))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    B = rng.normal(size=(n_rot, p))
    B -= (np.sum(A * B, axis=1, keepdims=True)) * A          # Gram--Schmidt
    B /= np.linalg.norm(B, axis=1, keepdims=True)

    hA = np.asarray(h(A), dtype=float)
    out = np.empty(n_grid)
    se = np.empty(n_grid)
    for i, r in enumerate(rs):
        W = r * A + np.sqrt(max(0.0, 1.0 - r * r)) * B
        prod = hA * np.asarray(h(W), dtype=float)
        out[i] = float(prod.mean())
        se[i] = float(prod.std(ddof=1) / np.sqrt(n_rot))
    return rs, out, se


def kernel_envelope(rs: np.ndarray, K_hat: np.ndarray, se: np.ndarray, p: int,
                    z: float = 4.0, side: str = "lower",
                    name: str = "kernel") -> SphericalKernel:
    """Wrap an estimated kernel as a one-sided confidence envelope.

    ``side="lower"`` returns ``K_hat - z*se``, which lies below the true kernel
    at every grid point with confidence controlled by ``z``.  Since (C1) asks
    only ``g <= K``, enforcing ``g <= K_hat - z*se`` implies ``g <= K``, so the
    Delsarte--Yudin bound computed against the lower envelope is a valid bound
    on the *true* problem at that confidence -- the estimation error is paid for
    once, explicitly, rather than ignored.

    ``side="upper"`` returns ``K_hat + z*se``, used to evaluate the achieved
    energy of a design conservatively.  Certifying the lower envelope against an
    upper-envelope energy gives a gap that cannot be an artefact of the kernel's
    Monte Carlo error in either direction.
    """
    order = np.argsort(rs)
    x = rs[order]
    y = (K_hat - z * se if side == "lower" else K_hat + z * se)[order]
    lip = float(np.abs(np.diff(y)).max() / np.diff(x).min())

    def fn(r, x=x, y=y):
        return np.interp(np.clip(np.asarray(r, dtype=float), -1.0, 1.0), x, y)

    return SphericalKernel(fn=fn, p=p, lipschitz=lip, name=f"{name}[{side}]")


def empirical_kernel(h_values: np.ndarray, U: np.ndarray) -> float:
    """Sample covariance-energy of an integrand evaluated on a rotated design.

    ``h_values`` has shape ``(n_rot, n)``: row ``t`` holds ``h(Q_t u_i)`` for a
    fresh rotation.  Returns the empirical ``Var_Q`` of the design estimator,
    for checking the identity of ``variance_general`` against simulation.
    """
    return float(np.var(h_values.mean(axis=1), ddof=1))


# ---------------------------------------------------------------------------
# Variance identities in the general setting
# ---------------------------------------------------------------------------

def design_energy_general(U: np.ndarray, K: SphericalKernel) -> float:
    """``Kcal_K(U) = sum_{i != j} K(u_i^T u_j)``."""
    G = np.clip(U.T @ U, -1.0, 1.0)
    M = K(G)
    return float(M.sum() - np.trace(M))


def variance_general(U: np.ndarray, K: SphericalKernel, T: float) -> float:
    """``Var_Q = [ n K(1) + Kcal_K(U) ] / n^2 - T^2`` (Theorem: general variance)."""
    n = U.shape[1]
    return (n * float(K(1.0)) + design_energy_general(U, K)) / n ** 2 - T * T


def variance_iid_general(n: int, K: SphericalKernel, T: float) -> float:
    """Baseline for ``n`` i.i.d. uniform directions: ``(K(1) - T^2) / n``.

    Follows from ``E K(u_i^T u_j) = K_hat_0 = T^2`` for independent ``i != j``.
    """
    return (float(K(1.0)) - T * T) / n


def centred_kernel(K: SphericalKernel, T: float) -> SphericalKernel:
    """``K_0 = K - T^2``: the same kernel with its degree-zero coefficient removed.

    Use this whenever ``K`` is not known exactly.  In the uncentred form the
    variance is ``[n K(1) + Kcal_K(U)] / n^2 - T^2``, a difference of two
    quantities of size ``T^2`` yielding an answer that can be many orders of
    magnitude smaller -- at ``p = 20`` for the sliced-``W_2`` kernel the answer is
    ``10^{-5}`` and the terms are ``O(1)``, so a kernel estimated to a relative
    ``10^{-3}`` returns a *negative* variance.  Centring removes the cancellation
    exactly:

        Var = [ n K_0(1) + Kcal_{K_0}(U) ] / n^2 ,

    every term of which is of the size of the answer.  ``K_0`` has the same
    coefficients as ``K`` above degree zero and ``K_0_hat_0 = 0``, so it is still
    positive semidefinite and the Delsarte--Yudin bound applies unchanged.
    """
    t2 = float(T) ** 2
    return SphericalKernel(fn=lambda r: K(r) - t2, p=K.p, lipschitz=K.lipschitz,
                           mean=0.0, name=f"{K.name}-centred")


def variance_centred(U: np.ndarray, K0: SphericalKernel) -> float:
    """``Var_Q = [ n K_0(1) + Kcal_{K_0}(U) ] / n^2`` for a centred kernel."""
    n = U.shape[1]
    return (n * float(K0(1.0)) + design_energy_general(U, K0)) / n ** 2


def simulate_variance(h: Callable[[np.ndarray], np.ndarray], U: np.ndarray,
                      n_trial: int, rng: np.random.Generator) -> tuple[float, float]:
    """Directly simulated ``(Var_Q, standard error)`` of the design estimator.

    Draws ``n_trial`` Haar rotations and takes the sample variance of
    ``(1/n) sum_i h(Q u_i)``.  This never forms a difference of large numbers, so
    it stays accurate where a kernel-based evaluation loses all its digits, and
    it is the honest headline number when the kernel itself has to be estimated.
    The standard error of a variance estimate is ``Var * sqrt(2/(n_trial - 1))``
    for near-Gaussian summands and is reported as such.
    """
    p = U.shape[0]
    vals = np.empty(n_trial)
    for t in range(n_trial):
        A = rng.normal(size=(p, p))
        Q, R = np.linalg.qr(A)
        Q = Q * np.sign(np.diag(R))
        vals[t] = np.mean(np.asarray(h((Q @ U).T), dtype=float))
    v = float(np.var(vals, ddof=1))
    return v, v * float(np.sqrt(2.0 / (n_trial - 1)))


# ---------------------------------------------------------------------------
# How far up the design hierarchy a design climbs
# ---------------------------------------------------------------------------

def exactness_degree(U: np.ndarray, tol: float = 1e-8, kmax: int = 24) -> int:
    """Strength of ``{+-u_i}`` as a spherical design, to tolerance ``tol``.

    A design is used as a set of *lines*: the estimator only ever sees ``|u^T v|``
    or another even function, so the object that matters is the symmetrised set
    ``{+-u_1, ..., +-u_n}``.  Its odd moments vanish identically, so the test is
    on the even ones, and the returned ``t`` is the largest odd integer such that
    ``M_k <= tol * n^2`` for every even ``2 <= k <= t - 1``.

    ``{+-u_i}`` being a spherical ``t``-design means the estimator is **exact --
    zero variance -- for every integrand that is a polynomial of degree at most
    ``t``**, not merely for one chosen in advance.  ``t >= 3`` is the unit-norm
    tight frame condition; ``t >= 5`` additionally kills the degree-4 term.
    """
    n = U.shape[1]
    M = harmonic_moments(U, kmax)
    thresh = tol * n ** 2
    t = 1
    for k in range(2, kmax + 1, 2):
        if abs(M[k]) > thresh:
            break
        t = k + 1
    return t


# ---------------------------------------------------------------------------
# The certificate, for an arbitrary kernel
# ---------------------------------------------------------------------------

def polynomial_certificate(n: int, K: SphericalKernel, degree: int,
                           tol: float = 1e-12) -> tuple[float, dict]:
    """Exact bound for a kernel that is *itself* an admissible ``g``.

    If ``K`` is a polynomial of degree ``<= degree`` whose Gegenbauer coefficients
    above degree zero are all nonnegative, then ``g = K`` satisfies (C1) with
    equality and (C2) by hypothesis, so Delsarte--Yudin gives

        min_U Kcal_K(U)  >=  n^2 K_hat_0 - n K(1)

    with **no** grid, no repair and no Lipschitz margin: the bound is exact in
    exact arithmetic.  Complementary slackness says it is attained precisely by
    the designs with ``M_k = 0`` for every ``k >= 1`` with ``K_hat_k > 0``.

    Raises ``ValueError`` if the nonnegativity hypothesis fails at ``tol``.  Used
    for the sliced-``W_2`` translation kernel, which is quadratic, and for which
    the attaining designs are exactly the unit-norm tight frames.
    """
    coef = K.coefficients(degree + 2)
    if coef[degree + 1:].max(initial=0.0) > tol * max(1.0, abs(coef[0])):
        raise ValueError(f"K has mass above degree {degree}; not a polynomial certificate")
    body = coef[1:degree + 1]
    if body.size and body.min() < -tol * max(1.0, abs(coef[0])):
        raise ValueError("K has a negative Gegenbauer coefficient; g = K is inadmissible")
    g0 = float(coef[0])
    g1 = float(K(1.0))
    active = [int(k) for k in range(1, degree + 1) if coef[k] > tol * max(1.0, abs(coef[0]))]
    return n ** 2 * g0 - n * g1, {
        "method": "polynomial", "kernel": K.name, "degree": degree,
        "g0": g0, "g_at_1": g1, "coeffs": coef[:degree + 1],
        "active_degrees": active, "exact": True, "valid": True,
        "attained_by": f"designs with M_k = 0 for k in {active}",
    }


def certify_kernel(n: int, K: SphericalKernel, degrees=None, ngrid: int = 3000,
                   refine: int = 200_001) -> tuple[float, dict]:
    """Delsarte--Yudin lower bound on ``min_U Kcal_K(U)`` for an arbitrary kernel.

    Same linear program as ``certify.lp_certificate`` -- maximise ``n^2 g_0 -
    n g(1)`` over even ``g`` of bounded degree with ``g <= K`` pointwise and
    nonnegative coefficients above degree zero -- but with ``Phi`` replaced by
    ``K``.  The pointwise constraint is imposed on a grid and then repaired by
    subtracting the (Lipschitz-inflated) maximum violation, so the returned
    number is a valid bound in exact arithmetic provided ``K.lipschitz`` is.

    Returns ``(bound, info)``.
    """
    from scipy.optimize import linprog

    p = K.p
    if degrees is None:
        degrees = sorted({1, 2, 3, 4, 6, 8, 12, 16, min(max(n, 2), 32)})
    lip = K.lipschitz_bound()
    best, best_info = -np.inf, None

    for s in degrees:
        if s < 1:
            continue
        ks = 2 * np.arange(s + 1)
        t = np.unique(np.concatenate([
            np.linspace(0.0, 1.0, ngrid),
            1.0 - np.geomspace(1e-10, 1.0, 800),
        ]))
        t = t[(t >= 0.0) & (t <= 1.0)]
        P = gegenbauer(int(ks[-1]), t, p)[ks]
        rhs = K(t)

        c = np.full(s + 1, float(n))
        c[0] = -(n ** 2) + n
        res = linprog(c, A_ub=P.T, b_ub=rhs,
                      bounds=[(None, None)] + [(0.0, None)] * s, method="highs")
        if not res.success:
            continue

        coeffs = res.x.copy()
        neg = float(np.abs(coeffs[1:][coeffs[1:] < 0]).sum())
        coeffs[1:] = np.maximum(coeffs[1:], 0.0)
        g_at_1 = float(res.x.sum())

        tt = np.linspace(0.0, 1.0, refine)
        dev = coeffs @ gegenbauer(int(ks[-1]), tt, p)[ks] - neg - K(tt)
        h = tt[1] - tt[0]
        eps = max(0.0, float(dev.max()) + lip * h / 2.0)

        g0 = float(coeffs[0]) - neg - eps
        bound = n ** 2 * g0 - n * (g_at_1 - eps)
        if bound > best:
            best = bound
            best_info = {"method": "lp-general", "kernel": K.name, "s": s,
                         "degree": int(ks[-1]), "coeffs": coeffs, "ks": ks,
                         "neg_coeff_mass": neg, "pointwise_slack": eps,
                         "lipschitz": lip, "g0": g0, "g_at_1": g_at_1 - eps,
                         "valid": True}
    if best_info is None:
        raise RuntimeError("no LP solved successfully")
    return best, best_info
