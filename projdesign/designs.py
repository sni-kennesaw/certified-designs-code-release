"""Constructions of projection designs U (p x n, unit columns)."""

from __future__ import annotations

import math

import numpy as np

from .core import Phi_prime, design_energy, kappa

__all__ = [
    "equispaced_2d",
    "orthonormal",
    "simplex_frame",
    "repeated_orthonormal",
    "iid_uniform",
    "energy_minimising",
    "make_design",
    "rho_2d_closed_form",
    "simplex_rho_closed_form",
]


def equispaced_2d(n: int) -> np.ndarray:
    """p = 2: n equally spaced lines, theta_i = (i-1) pi / n.  Optimal for rho for every n, by Cohn & Kumar (2007); see the paper, Corollary 4.8."""
    th = np.arange(n) * np.pi / n
    return np.vstack([np.cos(th), np.sin(th)])


def orthonormal(p: int, seed: int | None = None) -> np.ndarray:
    """n = p: an orthonormal basis.  Optimal (Yu & Huo Thm 5), rho = 1/sqrt(p)."""
    if seed is None:
        return np.eye(p)
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    return Q


def simplex_frame(p: int) -> np.ndarray:
    """n = p+1: the regular simplex frame, the unique unit-norm tight frame."""
    m = p + 1
    P = np.eye(m) - np.ones((m, m)) / m
    w, V = np.linalg.eigh(P)
    B = V[:, 1:]                       # (m, p) orthonormal basis of 1^perp
    U = (P @ np.eye(m)).T @ B          # (m, p): rows are the u_i
    U = U.T                            # (p, m)
    return U / np.linalg.norm(U, axis=0)


def repeated_orthonormal(p: int, k: int, seed: int = 0) -> np.ndarray:
    """n = k p: k independently rotated orthonormal bases (a tight frame)."""
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range(k):
        Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
        blocks.append(Q)
    return np.hstack(blocks)


def iid_uniform(p: int, n: int, seed: int = 0) -> np.ndarray:
    """n i.i.d. uniform directions: the pure Monte Carlo baseline."""
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(p, n))
    return U / np.linalg.norm(U, axis=0)


def energy_minimising(
    p: int,
    n: int,
    n_restarts: int = 8,
    n_iter: int = 4000,
    step: float = 0.5,
    seed: int = 0,
    verbose: bool = False,
) -> np.ndarray:
    """Minimise E(U) = sum_{i != j} Phi(u_i^T u_j) by Riemannian gradient descent.

    Cost O(n^2 p) per iteration -- contrast with Yu & Huo's Algorithm 3, which
    needs O(2^n) for Vmax and O(C(n, p-1)) for Vmin per inner step.

    Because Phi'(r) = (2/(pi p)) arcsin(r), the gradient is available in closed
    form and the objective is smooth away from coincident/antipodal directions.
    """
    rng = np.random.default_rng(seed)
    best_U, best_E = None, np.inf
    for restart in range(n_restarts):
        U = rng.normal(size=(p, n))
        U /= np.linalg.norm(U, axis=0)
        lr = step
        prev = design_energy(U)
        for it in range(n_iter):
            G = U.T @ U
            np.fill_diagonal(G, 0.0)
            W = Phi_prime(G, p)              # (n, n)
            np.fill_diagonal(W, 0.0)
            grad = 2.0 * (U @ W)             # (p, n) Euclidean gradient
            grad -= U * np.sum(U * grad, axis=0)   # project to tangent space
            U = U - lr * grad
            U /= np.linalg.norm(U, axis=0)
            if it % 100 == 99:
                cur = design_energy(U)
                if cur > prev - 1e-14:
                    lr *= 0.6
                    if lr < 1e-9:
                        break
                prev = cur
        E = design_energy(U)
        if verbose:
            print(f"    restart {restart}: E = {E:.10f}")
        if E < best_E:
            best_E, best_U = E, U.copy()
    return best_U


def make_design(kind: str, p: int, n: int, seed: int = 0, **kw) -> np.ndarray:
    """Dispatch by name.  ``kind`` in {iid, orthonormal, simplex, tight, energy, equispaced}."""
    if kind == "iid":
        return iid_uniform(p, n, seed=seed)
    if kind == "equispaced":
        assert p == 2
        return equispaced_2d(n)
    if kind == "orthonormal":
        assert n == p
        return orthonormal(p, seed=seed if seed else None)
    if kind == "simplex":
        assert n == p + 1
        return simplex_frame(p)
    if kind == "tight":
        assert n % p == 0
        return repeated_orthonormal(p, n // p, seed=seed)
    if kind == "energy":
        return energy_minimising(p, n, seed=seed, **kw)
    raise ValueError(f"unknown design kind {kind!r}")


# ----------------------------------------------------------------------------
# Closed forms for the worst-case criterion of Yu & Huo (proved in an earlier
# draft; the submitted paper keeps only that criterion's complexity and rate)
# ----------------------------------------------------------------------------

def rho_2d_closed_form(n: int) -> dict:
    """p = 2 optimum, all n:  Vmax = csc(pi/2n), Vmin = cot(pi/2n)."""
    a = math.pi / (2 * n)
    return {
        "V_max": 1.0 / math.sin(a),
        "V_min": 1.0 / math.tan(a),
        "rho": math.cos(a),
        "C_minimax": 2.0 * math.tan(math.pi / (4 * n)),
        "eps_star": math.tan(math.pi / (4 * n)) ** 2,
    }


def simplex_rho_closed_form(p: int) -> dict:
    """n = p+1 simplex frame: exact Vmin, Vmax, rho."""
    v_min = math.sqrt(2.0 * (p + 1) / p)
    if p % 2 == 1:
        v_max = (p + 1) / math.sqrt(p)
        r = math.sqrt(2.0 / (p + 1))
    else:
        v_max = math.sqrt(p + 2.0)
        r = math.sqrt(2.0 * (p + 1) / (p * (p + 2.0)))
    return {"V_max": v_max, "V_min": v_min, "rho": r}
