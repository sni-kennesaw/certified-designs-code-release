"""The certified design library.

A design is computed once and used forever: nothing in the cost of using a
projected statistic depends on how the directions were found.  That makes the
natural deliverable of this paper not an algorithm but a *table* -- a set of
designs, one per ``(n, p)``, each shipped with the certificate that says how far
from optimal it can possibly be.

``build_entry`` produces one such entry.  It takes the best of the closed-form
constructions that apply at ``(n, p)`` and a Riemannian descent seeded both
randomly and from those closed forms, then certifies the winner with
``certify.certify_design``.  Every entry therefore carries:

    K              the achieved kernel energy
    K_lower        a Delsarte--Yudin lower bound valid for *every* design
    rel_gap        (K - K_lower) / K -- zero means proved globally optimal
    variance       Var_Q of the resulting estimator
    variance_ratio how far the variance can be from optimal, at worst
    strength       t, with {+-u_i} a spherical t-design; the estimator is exact
                   for every integrand of degree <= t

``load`` reads an entry back.  ``recommend`` answers the question a user actually
has -- "how many directions do I need?" -- by inverting the variance identity.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .certify import certify_design, welch_bound
from .core import design_energy, kappa, randomized_variance, randomized_variance_iid
from .designs import (energy_minimising, equispaced_2d, iid_uniform, orthonormal,
                      repeated_orthonormal, simplex_frame)
from .framework import exactness_degree

__all__ = ["default_grid", "closed_form_candidates", "best_design", "build_entry",
           "write_library", "rebuild_entry", "load", "manifest", "recommend"]

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "library"


# ---------------------------------------------------------------------------
# Which (n, p) to ship
# ---------------------------------------------------------------------------

def default_grid() -> list[tuple[int, int]]:
    """The shipped grid: ``n/p`` in {1, 1.5, 2, 3, 4} plus the closed-form cases.

    ``n >= p`` throughout, because Section "efficiency" shows the gain over
    random directions is under a factor of two below that and the design has no
    freedom left.  Powers of two are included at small ``p`` because that is
    where users report ``n``.
    """
    ps = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 32, 50]
    out: set[tuple[int, int]] = set()
    for p in ps:
        for mult in (1.0, 1.5, 2.0, 3.0, 4.0):
            n = int(round(mult * p))
            if 2 <= n <= 256:
                out.add((n, p))
        out.add((p + 1, p))
        if p <= 12:
            for n in (8, 16, 32, 64):
                if n >= p:
                    out.add((n, p))
    return sorted(out, key=lambda z: (z[1], z[0]))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def closed_form_candidates(n: int, p: int) -> dict[str, np.ndarray]:
    """Every closed-form design the paper proves something about at ``(n, p)``."""
    out: dict[str, np.ndarray] = {}
    if n <= p:
        out["orthonormal"] = orthonormal(p)[:, :n]
    if n == p + 1:
        out["simplex"] = simplex_frame(p)
    if p == 2:
        out["equispaced"] = equispaced_2d(n)
    if n % p == 0 and n > p:
        out["repeated-orthonormal"] = repeated_orthonormal(p, n // p, seed=0)
    return out


def best_design(n: int, p: int, n_restarts: int = 6, n_iter: int = 2500,
                seed: int = 0, polish: bool = True) -> tuple[np.ndarray, str]:
    """Lowest-energy design available at ``(n, p)``, with its provenance.

    Descent is run from random starts and, when a closed form exists, polished
    from that too -- a closed form that is already optimal is a fixed point, so
    polishing can only help and costs one extra restart.
    """
    cands: list[tuple[float, np.ndarray, str]] = []
    for name, U in closed_form_candidates(n, p).items():
        cands.append((design_energy(U), U, name))
        if polish:
            V = _descend_from(U, p, n_iter=n_iter)
            cands.append((design_energy(V), V, f"{name}+descent"))
    U = energy_minimising(p, n, n_restarts=n_restarts, n_iter=n_iter, seed=seed)
    cands.append((design_energy(U), U, "descent"))
    E, U, how = min(cands, key=lambda z: z[0])
    return U, how


def _descend_from(U0: np.ndarray, p: int, n_iter: int = 2500, step: float = 0.5) -> np.ndarray:
    """Riemannian descent on the kernel energy, started at ``U0`` (Algorithm 1)."""
    from .core import Phi_prime
    U = U0 / np.linalg.norm(U0, axis=0)
    lr, prev = step, design_energy(U)
    for it in range(n_iter):
        G = U.T @ U
        np.fill_diagonal(G, 0.0)
        W = Phi_prime(G, p)
        np.fill_diagonal(W, 0.0)
        grad = 2.0 * (U @ W)
        grad -= U * np.sum(U * grad, axis=0)
        U = U - lr * grad
        U /= np.linalg.norm(U, axis=0)
        if it % 100 == 99:
            cur = design_energy(U)
            if cur > prev - 1e-14:
                lr *= 0.6
                if lr < 1e-9:
                    break
            prev = cur
    return U


# ---------------------------------------------------------------------------
# One entry
# ---------------------------------------------------------------------------

def build_entry(n: int, p: int, seed: int = 0, use_lp: bool = True,
                n_restarts: int = 6, n_iter: int = 2500) -> tuple[np.ndarray, dict]:
    """Construct and certify one library entry; returns ``(U, record)``."""
    U, how = best_design(n, p, n_restarts=n_restarts, n_iter=n_iter, seed=seed)
    return U, _record(U, how, use_lp=use_lp)


def _record(U: np.ndarray, how: str, use_lp: bool = True) -> dict:
    """Certify ``U`` and assemble its manifest row."""
    p, n = U.shape
    cert = certify_design(U, use_lp=use_lp)
    var = randomized_variance(U)
    var_iid = randomized_variance_iid(n, p)
    rec = {
        "n": n, "p": p, "construction": how,
        "K": cert["K"], "K_lower": cert["K_lower"],
        "rel_gap": cert["rel_gap"],
        "variance": var,
        "variance_lower": cert["variance_lower"],
        "variance_ratio": cert["variance_ratio"],
        "variance_iid": var_iid,
        "gain_over_iid": var_iid / var if var > 0 else float("inf"),
        "certified_optimal": cert["certified_optimal"],
        "certificate": cert["method"],
        "strength": exactness_degree(U),
        "frame_error": frame_error(U),
        "coherence": float(np.abs(np.triu(U.T @ U, 1)).max()) if n > 1 else 0.0,
        "welch": welch_bound(n, p),
    }
    return rec


def frame_error(U: np.ndarray) -> float:
    """``|| sum_i u_i u_i^T - (n/p) I ||_F / (n/p)``: how far from a tight frame.

    Reported because it is the one place where minimising the energy of ``Phi``
    and being exactly optimal for a *quadratic* integrand come apart.  Descent
    drives this to its tolerance, not to zero; a design with ``frame_error``
    around ``10^{-4}`` is optimal for ``Phi`` to seven digits yet gives sliced
    ``W_2`` on a translation family a variance of order ``10^{-8}`` instead of
    the exactly zero an algebraic frame would give.  Users who need the latter
    should take ``k`` rotated orthonormal bases, for which the identity holds
    exactly by construction.
    """
    p, n = U.shape
    S = U @ U.T
    return float(np.linalg.norm(S - (n / p) * np.eye(p), "fro") / (n / p))


def write_library(grid=None, root: Path | str = DEFAULT_ROOT, seed: int = 0,
                  use_lp: bool = True, progress=print, **kw) -> list[dict]:
    """Build every entry in ``grid`` and write ``root``; returns the manifest rows."""
    root = Path(root)
    (root / "designs").mkdir(parents=True, exist_ok=True)
    grid = default_grid() if grid is None else grid
    rows = []
    for k, (n, p) in enumerate(grid, 1):
        U, rec = build_entry(n, p, seed=seed, use_lp=use_lp, **kw)
        np.save(root / "designs" / f"p{p:03d}_n{n:03d}.npy", U)
        rows.append(rec)
        if progress:
            progress(f"[{k:3d}/{len(grid)}] p={p:3d} n={n:3d} {rec['construction']:22s} "
                     f"rel_gap={rec['rel_gap']:.2e} "
                     f"var_ratio={rec['variance_ratio']:.4f} "
                     f"gain={rec['gain_over_iid']:.2f} "
                     f"{'OPTIMAL' if rec['certified_optimal'] else ''}")
    fields = list(rows[0].keys())
    with open(root / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(root / "manifest.json", "w") as fh:
        json.dump(rows, fh, indent=1)
    return rows


def rebuild_entry(n: int, p: int, root: Path | str = DEFAULT_ROOT, n_seeds: int = 40,
                  n_restarts: int = 8, n_iter: int = 4000, use_lp: bool = True,
                  progress=print) -> dict:
    """Spend a larger descent budget on one stored entry; keep the result only if it is better.

    The energy has many local minima when ``n/p`` is large, and the single pass
    of :func:`write_library` does not always land in the best of them.  This
    runs Algorithm 1 from ``n_seeds`` independent seeds and from the stored
    design itself, and overwrites the entry -- design file and manifest row --
    only when the energy strictly decreases, so an entry can never get worse.
    The lower bound depends on ``(n, p)`` alone and is unchanged; the certified
    ratio therefore moves with the energy.  Returns the new manifest row, or the
    old one if nothing better was found.
    """
    root = Path(root)
    old = load(n, p, root)
    E_old = design_energy(old)
    best_E, best_U = E_old, old
    V = _descend_from(old, p, n_iter=n_iter)
    if design_energy(V) < best_E:
        best_E, best_U = design_energy(V), V
    for seed in range(n_seeds):
        V = energy_minimising(p, n, n_restarts=n_restarts, n_iter=n_iter, seed=seed)
        E = design_energy(V)
        if E < best_E:
            best_E, best_U = E, V
            if progress:
                progress(f"    seed {seed:3d}: K = {E:.9f}")
    rows = manifest(root)
    k = next(i for i, r in enumerate(rows) if (r["n"], r["p"]) == (n, p))
    if best_U is old:
        if progress:
            progress(f"p={p:3d} n={n:3d} unchanged, K = {E_old:.9f}")
        return rows[k]
    rec = _record(best_U, "descent", use_lp=use_lp)
    if progress:
        progress(f"p={p:3d} n={n:3d} K {E_old:.9f} -> {rec['K']:.9f}  "
                 f"var_ratio {rows[k]['variance_ratio']:.4f} -> {rec['variance_ratio']:.4f}")
    np.save(root / "designs" / f"p{p:03d}_n{n:03d}.npy", best_U)
    rows[k] = {f: _plain(rec[f]) for f in rows[k]}       # keep the manifest's column order
    with open(root / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(root / "manifest.json", "w") as fh:
        json.dump(rows, fh, indent=1)
    return rows[k]


def _plain(x):
    """NumPy scalars as the Python ones ``json`` can write."""
    return x.item() if isinstance(x, np.generic) else x


# ---------------------------------------------------------------------------
# Reading it back
# ---------------------------------------------------------------------------

def load(n: int, p: int, root: Path | str = DEFAULT_ROOT) -> np.ndarray:
    """The stored design at ``(n, p)``.  Raises if the library has no such entry."""
    f = Path(root) / "designs" / f"p{p:03d}_n{n:03d}.npy"
    if not f.exists():
        raise FileNotFoundError(f"no library entry for (n={n}, p={p}); build it with "
                                f"projdesign.library.build_entry")
    return np.load(f)


def manifest(root: Path | str = DEFAULT_ROOT) -> list[dict]:
    """The manifest rows, as written by :func:`write_library`."""
    with open(Path(root) / "manifest.json") as fh:
        return json.load(fh)


def recommend(p: int, target_sd: float, root: Path | str = DEFAULT_ROOT) -> dict:
    """Smallest library ``n`` whose estimator has relative standard deviation ``<= target_sd``.

    This is the question the variance identity exists to answer, and it is the
    reason the criterion is a variance and not a worst-case norm error: the
    latter is NP-hard to evaluate and cannot be inverted for ``n`` at all.
    Reports the i.i.d. requirement alongside, for comparison.
    """
    rows = [r for r in manifest(root) if r["p"] == p]
    rows.sort(key=lambda r: r["n"])
    pick = next((r for r in rows if math.sqrt(max(r["variance"], 0.0)) <= target_sd), None)
    k = kappa(p)
    n_iid = math.ceil((1.0 / (p * k * k) - 1.0) / target_sd ** 2)
    return {"p": p, "target_sd": target_sd,
            "n_design": pick["n"] if pick else None,
            "achieved_sd": math.sqrt(pick["variance"]) if pick else None,
            "construction": pick["construction"] if pick else None,
            "certified_optimal": pick["certified_optimal"] if pick else None,
            "n_iid": n_iid,
            "ratio": (n_iid / pick["n"]) if pick else None}
