"""Delsarte--Yudin certificates of optimality for projection designs.

The design criterion of the paper is the kernel energy

    K(U) = sum_{i != j} Phi(u_i^T u_j),     Phi(r) = (2/(pi p))(sqrt(1-r^2) + r asin r),

whose minimum over `n`-line designs is what Algorithm 1 (``energy_minimising``)
targets by local descent.  This module supplies the matching *lower* bound, so
that the output of a local method can be certified.

The mechanism is the linear-programming bound of Delsarte and of Yudin.  Write
the Funk--Hecke expansion of the kernel,

    Phi = sum_{k even} phi_k P^{(p)}_k ,      phi_k = d_k lambda_k^2 >= 0,

with ``P^{(p)}_k`` the Gegenbauer polynomial normalised by ``P^{(p)}_k(1) = 1``,
``d_k = dim H_k`` and ``lambda_k = E[|t| P^{(p)}_k(t)]``.  If ``g`` is any
continuous function on ``[-1,1]`` with

    (C1)  g(t) <= Phi(t)  for all t in [-1,1],
    (C2)  g_k >= 0        for all k >= 1  (Gegenbauer coefficients of g),

then *every* design of `n` unit vectors satisfies

    K(U) >= n^2 g_0 - n g(1)                                            (DY)

and hence, by the variance identity of the paper,

    Var_Q >= [ n/p + n^2 g_0 - n g(1) ] / (n kappa_p)^2 - 1 .

Three constructions of ``g`` are provided:

``etf_certificate``      the degree-2 tangent-line certificate; exact whenever
                         the design is an equiangular tight frame (Theorem: a
                         real ETF is a global minimiser of K).
``hermite_certificate``  the Levenshtein/Yudin Hermite interpolant at a
                         design's own inner products; exact for s-distance
                         designs of sufficient strength (e.g. p = 2
                         equispaced lines, for every n).
``lp_certificate``       the full LP over even ``g`` of degree ``<= 2s``,
                         solved numerically; applies to any (n, p), including
                         those where no closed-form optimum is known.

(C1) is *proved*, not merely sampled, for the first two: ``tau -> Phi`` is
absolutely monotone in ``tau = 2r^2 - 1`` (``phi_taylor_coefficient``), so the
Hermite error term has a fixed sign.  For ``lp_certificate`` the pointwise
constraint is enforced on a grid and then repaired with an explicit Lipschitz
bound, so the returned number is a valid bound in exact arithmetic.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.special import gammaln

from .core import Phi, design_energy, kappa

__all__ = [
    "gegenbauer",
    "harmonic_dim",
    "funk_hecke_lambda",
    "phi_coefficient",
    "phi_taylor_coefficient",
    "harmonic_moments",
    "energy_from_harmonics",
    "dy_value",
    "variance_from_energy",
    "etf_certificate",
    "orthonormal_certificate",
    "min_energy_orthonormal",
    "efficiency_limit",
    "welch_bound",
    "hermite_certificate",
    "lp_certificate",
    "certify_design",
]


# ---------------------------------------------------------------------------
# Gegenbauer polynomials, normalised by P_k(1) = 1
# ---------------------------------------------------------------------------

def gegenbauer(kmax: int, t, p: int, nderiv: int = 0):
    """``P^{(p)}_0..P^{(p)}_kmax`` at ``t`` (and derivatives), shape ``(kmax+1,) + t.shape``.

    Uses ``t P_k = k/(2k+p-2) P_{k-1} + (k+p-2)/(2k+p-2) P_{k+1}``, valid for
    every ``p >= 2`` (Chebyshev at ``p = 2``, Legendre at ``p = 3``).
    """
    t = np.atleast_1d(np.asarray(t, dtype=float))
    P = np.zeros((kmax + 1,) + t.shape)
    P1 = np.zeros_like(P)
    P2 = np.zeros_like(P)
    P[0] = 1.0
    if kmax >= 1:
        P[1] = t
        P1[1] = 1.0
    for k in range(1, kmax):
        a = (2 * k + p - 2) / (k + p - 2)
        b = k / (k + p - 2)
        P[k + 1] = a * t * P[k] - b * P[k - 1]
        if nderiv >= 1:
            P1[k + 1] = a * (P[k] + t * P1[k]) - b * P1[k - 1]
        if nderiv >= 2:
            P2[k + 1] = a * (2.0 * P1[k] + t * P2[k]) - b * P2[k - 1]
    if nderiv == 0:
        return P
    if nderiv == 1:
        return P, P1
    return P, P1, P2


def harmonic_dim(k: int, p: int) -> int:
    """d_k = dim H_k(S^{p-1}) = C(p+k-1, k) - C(p+k-3, k-2)."""
    if k == 0:
        return 1
    if k == 1:
        return p
    from scipy.special import comb
    return int(round(comb(p + k - 1, k) - comb(p + k - 3, k - 2)))


# ---------------------------------------------------------------------------
# Funk--Hecke coefficients of |t| and of Phi
# ---------------------------------------------------------------------------

def funk_hecke_lambda(k: int, p: int) -> float:
    """lambda_k = E[|t| P^{(p)}_k(t)] for t = u^T v, v ~ Unif(S^{p-1}).

    Closed form (odd k give zero, k = 2j >= 2):

        lambda_{2j} = (-1)^{j-1} Gamma(p/2) Gamma(j - 1/2)
                      / ( 2 pi Gamma(j + (p+1)/2) ) ,

    and lambda_0 = kappa_p.  At j = 1 this is kappa_p/(p+1), the value quoted in
    the paper.  Consequently lambda_{2j} = Theta(j^{-(p+2)/2}) and
    phi_{2j} = d_{2j} lambda_{2j}^2 ~ c_p/(2 pi) j^{-4} with
    c_p = Gamma(p/2)/(sqrt(pi) Gamma((p-1)/2)).
    """
    if k % 2 == 1:
        return 0.0
    if k == 0:
        return kappa(p)
    j = k // 2
    logv = (gammaln(p / 2.0) + gammaln(j - 0.5) - np.log(2.0 * np.pi)
            - gammaln(j + (p + 1) / 2.0))
    return float((-1.0) ** (j - 1) * np.exp(logv))


def phi_coefficient(k: int, p: int) -> float:
    """phi_k = d_k lambda_k^2 >= 0, the Gegenbauer coefficient of Phi.

    Phi is a Gram kernel, Phi(u^T u') = <|u^T .|, |u'^T .|>, so its coefficients
    are squares: Phi is positive definite on the sphere.  They satisfy
    sum_k phi_k = Phi(1) = 1/p and decay like k^{-4}.
    """
    return harmonic_dim(k, p) * funk_hecke_lambda(k, p) ** 2


def phi_taylor_coefficient(m: int) -> float:
    """e_m > 0 in  Phi(r) = (2/(pi p)) [ 1 + sum_{m>=1} e_m r^{2m} ].

        e_m = (2m-2)! / ( 2 * 4^{m-1} (2m-1) (m-1)! m! ) .

    Positivity of every e_m is the statement that ``tau -> Phi(sqrt((1+tau)/2))``
    is absolutely monotone on ``[-1, 1]``, which is what makes the Hermite
    certificates below valid.
    """
    if m < 1:
        raise ValueError("m >= 1")
    logv = (gammaln(2 * m - 1) - np.log(2.0) - (m - 1) * np.log(4.0)
            - np.log(2 * m - 1) - gammaln(m) - gammaln(m + 1))
    return float(np.exp(logv))


def harmonic_moments(U: np.ndarray, kmax: int) -> np.ndarray:
    """M_k = sum_{i,j} P^{(p)}_k(u_i^T u_j) = || sum_i Y_k(u_i) ||^2 / d_k >= 0.

    Returns ``M_0..M_kmax``.  M_0 = n^2, and M_k = 0 for k <= t exactly when
    {+-u_i} is a spherical t-design.
    """
    p, n = U.shape
    G = np.clip(U.T @ U, -1.0, 1.0)
    P = gegenbauer(kmax, G.ravel(), p)
    return P.reshape(kmax + 1, n, n).sum(axis=(1, 2))


def energy_from_harmonics(U: np.ndarray, kmax: int = 2000) -> float:
    """K(U) via the harmonic decomposition; a check on ``design_energy``.

        K(U) = n^2 kappa_p^2 - n/p + sum_{k >= 2 even} phi_k M_k .
    """
    p, n = U.shape
    M = harmonic_moments(U, kmax)
    tail = sum(phi_coefficient(k, p) * M[k] for k in range(2, kmax + 1, 2))
    return n ** 2 * kappa(p) ** 2 - n / p + tail


# ---------------------------------------------------------------------------
# The bound itself
# ---------------------------------------------------------------------------

def dy_value(g0: float, g_at_1: float, n: int) -> float:
    """The Delsarte--Yudin bound  n^2 g_0 - n g(1)."""
    return n ** 2 * g0 - n * g_at_1


def variance_from_energy(K: float, n: int, p: int) -> float:
    """Var_Q = [n/p + K] / (n kappa_p)^2 - 1  (the variance identity), applied to any K."""
    return (n / p + K) / (n * kappa(p)) ** 2 - 1.0


def welch_bound(n: int, p: int) -> float:
    """Welch/Rankin coherence bound sqrt((n-p)/(p(n-1))); 0 for n <= p."""
    return float(np.sqrt((n - p) / (p * (n - 1)))) if n > p else 0.0


# ---------------------------------------------------------------------------
# Certificate 1: the degree-2 tangent line (exact for equiangular tight frames)
# ---------------------------------------------------------------------------

def etf_certificate(n: int, p: int, alpha: float | None = None) -> tuple[float, dict]:
    """Tangent-line certificate at |u_i^T u_j| = alpha.  Defaults to the Welch value.

    g is the tangent to ``tau -> Phi`` at ``tau = 2 alpha^2 - 1``, i.e.

        g(r) = Phi(alpha) + b (2 r^2 - 2 alpha^2),   b = asin(alpha)/(2 pi p alpha),

    which lies below Phi by convexity in tau and has the single nonzero
    coefficient ``g_2 = 2b(p-1)/p > 0``.  The bound it gives is attained exactly
    by any equiangular tight frame with that alpha, so such a frame minimises K.
    """
    if alpha is None:
        alpha = welch_bound(n, p)
    alpha = float(alpha)
    b = 1.0 / (2 * np.pi * p) if alpha <= 0 else float(np.arcsin(alpha)) / (2 * np.pi * p * alpha)
    phi_a = float(Phi(alpha, p))
    g0 = phi_a + b * (2.0 / p - 2.0 * alpha ** 2)
    g1 = phi_a + b * (2.0 - 2.0 * alpha ** 2)
    info = {"method": "etf", "alpha": alpha, "g0": g0, "g_at_1": g1,
            "g2": 2 * b * (p - 1) / p, "degree": 2, "valid": True}
    return dy_value(g0, g1, n), info


def orthonormal_certificate(n: int, p: int) -> tuple[float, dict]:
    """Constant certificate ``g == Phi(0)``.  Exact whenever ``n <= p``.

    Phi is even with Phi'(r) = (2/(pi p)) asin r >= 0 on [0,1], so Phi attains
    its minimum at r = 0 and the constant function g = Phi(0) satisfies (C1);
    all its coefficients above k = 0 vanish, so (C2) is trivial.  The bound is

        K(U) >= n(n-1) Phi(0) = 2 n(n-1) / (pi p) ,

    with equality iff every u_i^T u_j = 0 for i != j, i.e. iff the design is an
    orthonormal set -- which exists exactly when n <= p.  So for n <= p the
    minimum energy is known in closed form, generalising the n = p case.
    """
    g0 = g1 = float(Phi(0.0, p))
    info = {"method": "orthonormal", "g0": g0, "g_at_1": g1, "degree": 0,
            "exact_for": "n <= p", "valid": True}
    return dy_value(g0, g1, n), info


def min_energy_orthonormal(n: int, p: int) -> float:
    """min_U K(U) = 2 n(n-1) / (pi p), valid (and attained) for n <= p."""
    return 2.0 * n * (n - 1) / (np.pi * p)


def efficiency_limit() -> float:
    """(pi-2)/(pi-3) ~ 8.0625: the p -> infinity variance gain at n = p.

    For an orthonormal design at n = p, Var_Q -> (pi-3)/(2p) while the i.i.d.
    baseline is (pi/2-1)/p, so the ratio tends to (pi-2)/(pi-3) as p grows.  This is the constant behind the "about eight times as many
    random directions" rule of thumb.
    """
    return (np.pi - 2.0) / (np.pi - 3.0)


# ---------------------------------------------------------------------------
# Certificate 2: Hermite interpolation at a design's own inner products
# ---------------------------------------------------------------------------

def _repair(coeffs: np.ndarray, ks: np.ndarray, p: int, n: int,
            grid: int = 200_001, pointwise_proved: bool = False) -> tuple[float, dict]:
    """Make a candidate g rigorously admissible and return its bound.

    Two repairs, both exact:
      * a coefficient ``g_k < 0`` (k >= 1) is removed by ``g <- g - g_k P_k - |g_k|``,
        which leaves ``g(1)`` unchanged and lowers the bound by ``n^2 |g_k|``;
      * a pointwise violation ``max(g - Phi) = eps > 0`` is removed by
        ``g <- g - eps``, which lowers the bound by ``(n^2 - n) eps``.

    ``pointwise_proved=True`` says (C1) holds by construction -- for the Hermite
    and tangent-line certificates it is a theorem, not a numerical claim -- so
    no Lipschitz margin is charged and the grid scan is only a diagnostic.  The
    LP certificate enforces (C1) on a grid and must pay the margin.  With
    ``L >= sup |g' - Phi'|`` (``|Phi'| <= 1/p`` and ``|P_k'| <= k(k+p-2)/(p-1)``),
    a point in an interval of length ``h`` exceeds the larger endpoint value
    by at most ``L h / 2``.  Starting from the coarse grid, every interval
    whose bound ``max(endpoints) + L h / 2`` could exceed the largest value
    seen so far (plus ``tol``) is split into 16 and re-evaluated, until no
    such interval remains.  Every point of ``[0, 1]`` then lies in a
    discarded interval whose bound is at most ``best + tol``, so
    ``max(g - Phi) <= best + tol`` (``tol = 1e-9``), rigorously up to floating-point error.
    A further ``fp_slack`` covers that error in evaluating ``g - Phi``
    (recurrence, sums), bounded generously by ``1e-12 * (1 + sum |g_k|)``;
    this is an allowance, not interval arithmetic.
    """
    c = coeffs.copy()
    bad = (ks >= 1) & (c < 0)
    neg = float(np.abs(c[bad]).sum())
    c[bad] = 0.0
    g_at_1 = float(coeffs.sum())          # unchanged by the coefficient repair
    g0 = float(c[0]) - neg
    kmax = int(ks[-1])

    def dev_at(tt):
        return c @ gegenbauer(kmax, tt, p)[ks] - neg - np.asarray(Phi(tt, p), float)

    t = np.linspace(0.0, 1.0, grid)       # Phi and g both even
    d = dev_at(t)
    dev_grid = float(d.max())
    fp_slack = 1e-12 * (1.0 + float(np.abs(c).sum()) + neg)
    if pointwise_proved:
        eps, lip, h = 0.0, 0.0, 0.0
    else:
        kk = ks.astype(float)
        lip = float(np.sum(np.abs(c) * kk * (kk + p - 2) / (p - 1))) + 1.0 / p
        tol = 1e-9
        best = float(d.max())
        lo, dlo, dhi = t[:-1], d[:-1], d[1:]
        h = float(t[1] - t[0])
        m, chunk = 16, 50_000
        keep = np.maximum(dlo, dhi) + lip * h / 2.0 > best + tol
        lo, dlo, dhi = lo[keep], dlo[keep], dhi[keep]
        while lo.size:
            hs = h / m
            nxt_lo, nxt_dlo, nxt_dhi = [], [], []
            for j in range(0, lo.size, chunk):
                pts = lo[j:j + chunk, None] + hs * np.arange(m + 1)[None, :]
                vals = dev_at(np.clip(pts.ravel(), 0.0, 1.0)).reshape(pts.shape)
                best = max(best, float(vals.max()))
                sl, sa, sb = pts[:, :-1].ravel(), vals[:, :-1].ravel(), vals[:, 1:].ravel()
                # Pruning against the running maximum is conservative: a later,
                # larger maximum could only have discarded more intervals.
                k = np.maximum(sa, sb) + lip * hs / 2.0 > best + tol
                nxt_lo.append(sl[k]); nxt_dlo.append(sa[k]); nxt_dhi.append(sb[k])
            lo, dlo, dhi = (np.concatenate(nxt_lo), np.concatenate(nxt_dlo),
                            np.concatenate(nxt_dhi))
            h = hs
            if h < 1e-13 and lo.size:
                # Nothing more to gain from splitting: charge the plain bound.
                best = max(best, float(np.max(np.maximum(dlo, dhi))) + lip * h / 2.0)
                break
        eps = max(0.0, best + tol) + fp_slack
    bound = (n ** 2) * (g0 - eps) - n * (g_at_1 - eps)
    return bound, {"neg_coeff_mass": neg, "pointwise_dev": dev_grid,
                   "pointwise_slack": eps, "lipschitz": lip,
                   "g0": g0 - eps, "g_at_1": g_at_1 - eps}


def hermite_certificate(U: np.ndarray, cluster_tol: float = 1e-7,
                        s_max: int = 80) -> tuple[float, dict]:
    """Levenshtein/Yudin certificate built at the design's own inner products.

    Let ``t_1 < ... < t_s`` be the distinct values of ``|u_i^T u_j|``, i != j, and
    ``tau_m = 2 t_m^2 - 1``.  Take ``g`` to be the Hermite interpolant of Phi in
    the variable tau, matching value and first derivative at every ``tau_m``.
    Because Phi is absolutely monotone in tau,

        Phi - g = psi^{(2s)}(xi) / (2s)! * prod_m (tau - tau_m)^2 >= 0,

    so (C1) holds identically; only (C2) has to be checked, and it is checked
    (and rigorously repaired) here.  The bound equals K(U) exactly -- so U is a
    global minimiser -- iff in addition M_k = 0 for every k with g_k > 0.
    """
    p, n = U.shape
    G = np.clip(U.T @ U, -1.0, 1.0)
    off = np.abs(G[~np.eye(n, dtype=bool)])
    if off.size == 0:
        raise ValueError("need n >= 2")
    if off.max() > 1.0 - 1e-9:
        raise ValueError("design contains repeated directions; certificate degenerates")

    order = np.sort(off)
    groups, cur = [], [order[0]]
    for v in order[1:]:
        if v - cur[0] <= cluster_tol:
            cur.append(v)
        else:
            groups.append(cur)
            cur = [v]
    groups.append(cur)
    ts = np.array([np.mean(gp) for gp in groups])
    spread = max(float(np.max(gp) - np.min(gp)) for gp in groups)
    s = len(ts)
    if s > s_max:
        raise ValueError(f"{s} distinct inner products (> s_max={s_max}); "
                         "not an s-distance design, use lp_certificate")

    m = 2 * s
    ks = 2 * np.arange(m)
    P, P1, P2 = gegenbauer(int(ks[-1]), ts, p, nderiv=2)
    A = np.zeros((m, m))
    b = np.zeros(m)
    A[0::2] = P[ks].T
    b[0::2] = np.asarray(Phi(ts, p), float)
    dPhi = (2.0 / (np.pi * p)) * np.arcsin(ts)
    for i, t in enumerate(ts):
        if t > 1e-12:                       # d/dtau matching <=> d/dt matching
            A[2 * i + 1] = P1[ks, i]
            b[2 * i + 1] = dPhi[i]
        else:                               # node at tau = -1: use Phi''(0)
            A[2 * i + 1] = P2[ks, i]
            b[2 * i + 1] = 2.0 / (np.pi * p)
    scale = np.maximum(np.abs(A).max(axis=1), 1e-300)
    c = np.linalg.solve(A / scale[:, None], b / scale)

    # (C1) is a theorem here, so no Lipschitz margin is charged -- unless the
    # ill-conditioned solve failed to produce the true interpolant, which the
    # diagnostic scan detects; then fall back to the numerically repaired bound.
    bound, rep = _repair(c, ks, p, n, pointwise_proved=True)
    if rep["pointwise_dev"] > 1e-10:
        bound, rep = _repair(c, ks, p, n, pointwise_proved=False)
        rep["interpolation_failed"] = True
    info = {"method": "hermite", "s": s, "nodes": ts, "node_spread": spread,
            "degree": int(ks[-1]), "coeffs": c, "ks": ks,
            "min_coeff": float(c[1:].min()) if m > 1 else 0.0,
            "cond": float(np.linalg.cond(A / scale[:, None])), "valid": True}
    info.update(rep)
    return bound, info


# ---------------------------------------------------------------------------
# Certificate 3: the full linear program
# ---------------------------------------------------------------------------

def lp_certificate(n: int, p: int, degrees=None, ngrid: int = 3000,
                   refine: int = 400_001) -> tuple[float, dict]:
    """Solve the Delsarte--Yudin LP over even g of degree <= 2s and return the best bound.

    maximise ``n^2 g_0 - n sum_j g_{2j}``  over ``g = sum_j g_{2j} P^{(p)}_{2j}``
    subject to ``g_{2j} >= 0`` (j >= 1) and ``g <= Phi`` on ``[-1,1]``.

    Restricting to even ``g`` is free: Phi is even, the design is a set of lines,
    and allowing odd harmonics was verified not to improve the value.  The
    semi-infinite constraint is imposed on a grid and then repaired exactly, so
    the returned number is a genuine lower bound on ``min_U K(U)``.
    """
    if degrees is None:
        degrees = sorted({1, 2, 3, 4, 6, 8, 12, 16, 24, 32, min(n, 64)})
    best, best_info, cands = -np.inf, None, []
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
        rhs = np.asarray(Phi(t, p), float)

        c = np.full(s + 1, float(n))
        c[0] = -(n ** 2) + n                       # minimise -(n^2 g0 - n g(1))
        res = linprog(c, A_ub=P.T, b_ub=rhs,
                      bounds=[(None, None)] + [(0.0, None)] * s, method="highs")
        if not res.success:
            continue
        cands.append((float(-res.fun), s, ks, res.x))
    # The repair costs little in the bound but much in time, so only the three
    # candidates with the best unrepaired value are repaired; the result is a
    # valid bound whichever candidates are chosen.
    for raw_val, s, ks, x in sorted(cands, key=lambda c: -c[0])[:3]:
        bound, rep = _repair(x, ks, p, n, grid=refine)
        if bound > best:
            best = bound
            best_info = {"method": "lp", "s": s, "degree": int(ks[-1]),
                         "coeffs": x, "ks": ks, "lp_raw": raw_val,
                         "valid": True}
            best_info.update(rep)
    if best_info is None:
        raise RuntimeError("no LP solved successfully")
    return best, best_info


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def certify_design(U: np.ndarray, use_lp: bool = True, tol: float = 1e-9,
                   cluster_tols=(1e-9, 1e-7, 1e-5, 1e-3), **lp_kw) -> dict:
    """Certified optimality gap for a design produced by ``energy_minimising``.

    Tries the design-specific Hermite certificate at several clustering
    tolerances and (optionally) the LP, keeps whichever bound is largest, and
    reports the gap in both energy and variance.  Every candidate is a valid
    bound on its own -- (C1)-(C2) do not refer to ``U`` -- so taking the maximum
    is sound; a loose clustering only risks a weak certificate, never an invalid
    one.  ``certified_optimal`` is True when the gap has closed to ``tol``
    relatively, i.e. no design of ``n`` lines in ``R^p`` can do better.
    """
    p, n = U.shape
    K = design_energy(U)
    cands = [orthonormal_certificate(n, p)]
    for ct in cluster_tols:
        try:
            cands.append(hermite_certificate(U, cluster_tol=ct))
        except Exception as exc:                   # not an s-distance design
            cands.append((-np.inf, {"method": "hermite", "valid": False,
                                    "cluster_tol": ct, "error": str(exc)}))
    if use_lp:
        cands.append(lp_certificate(n, p, **lp_kw))
    bound, info = max(cands, key=lambda z: z[0])

    var = variance_from_energy(K, n, p)
    var_lb = variance_from_energy(bound, n, p)
    gap = K - bound
    return {
        "n": n, "p": p,
        "K": K, "K_lower": bound, "gap": gap,
        "rel_gap": gap / abs(K) if K else np.inf,
        "variance": var, "variance_lower": max(var_lb, 0.0),
        "variance_ratio": var / var_lb if var_lb > 0 else np.inf,
        "certified_optimal": bool(gap <= tol * max(1.0, abs(K))),
        "method": info.get("method"), "certificate": info,
        "all_bounds": [(c[1].get("method"), c[1].get("cluster_tol"), c[0])
                       for c in cands],
    }
