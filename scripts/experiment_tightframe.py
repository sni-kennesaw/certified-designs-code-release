"""The energy minimiser is not always a tight frame (Table S5 of the supplement).

Reproduces the comparison table: at three sizes where the
unconstrained optimum has a visibly nonzero degree-two moment, minimise the
energy of Phi (a) freely and (b) restricted to the unit-norm tight frames, and
report the energy and the degree-2 and degree-4 moments of each.

The constrained minimiser alternates a Riemannian gradient step with a
projection onto ``{U : sum_i u_i u_i^T = (n/p) I}``: rescale by ``S^{-1/2}``,
renormalise the columns, and iterate until the frame error stops falling.

Run:  python scripts/experiment_tightframe.py
Writes results/tightframe_table.csv and results/exp_tightframe.log.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from projdesign.certify import harmonic_moments
from projdesign.core import Phi_prime, design_energy
from projdesign.designs import energy_minimising
from projdesign.library import frame_error

CASES = [(6, 4), (8, 5), (18, 6)]
SEED = 0
N_RESTARTS = 25
N_ITER = 12000


def frame_project(U: np.ndarray, n_sweeps: int = 200) -> np.ndarray:
    """Alternating projection onto the unit-norm tight frames.

    ``U -> sqrt(n/p) S^{-1/2} U`` makes the frame operator ``(n/p) I``;
    renormalising the columns breaks that again, so the two are alternated.
    The iteration is the standard one and converges for every start we use.
    """
    p, n = U.shape
    for _ in range(n_sweeps):
        S = U @ U.T
        w, V = np.linalg.eigh(S)
        w = np.maximum(w, 1e-14)
        U = np.sqrt(n / p) * (V @ np.diag(w ** -0.5) @ V.T) @ U
        U = U / np.linalg.norm(U, axis=0)
        if frame_error(U) < 1e-14:
            break
    return U


def constrained_minimiser(p: int, n: int, seed: int = SEED,
                          n_restarts: int = N_RESTARTS,
                          n_iter: int = N_ITER) -> np.ndarray:
    """Minimise the energy of Phi over the unit-norm tight frames."""
    rng = np.random.default_rng(seed)
    best_U, best_E = None, np.inf
    for _ in range(n_restarts):
        U = rng.normal(size=(p, n))
        U /= np.linalg.norm(U, axis=0)
        U = frame_project(U)
        lr = 0.5
        prev = design_energy(U)
        for it in range(n_iter):
            G = U.T @ U
            np.fill_diagonal(G, 0.0)
            W = Phi_prime(G, p)
            np.fill_diagonal(W, 0.0)
            grad = 2.0 * (U @ W)
            grad -= U * np.sum(U * grad, axis=0)
            U = U - lr * grad
            U /= np.linalg.norm(U, axis=0)
            U = frame_project(U, n_sweeps=40)      # back onto the manifold
            if it % 100 == 99:
                cur = design_energy(U)
                if cur > prev - 1e-14:
                    lr *= 0.6
                    if lr < 1e-9:
                        break
                prev = cur
        E = design_energy(U)
        if E < best_E:
            best_E, best_U = E, U.copy()
    return best_U


def moments(U: np.ndarray) -> tuple[float, float]:
    """The degree-2 and degree-4 moments M_k(U) = sum_{i,j} P_k(u_i' u_j)."""
    M = harmonic_moments(U, 4)
    return float(M[2]), float(M[4])


def main() -> None:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(here, "results"), exist_ok=True)
    lines: list[str] = []

    def say(msg: str) -> None:
        print(msg)
        lines.append(msg)

    say("The energy minimiser is not always a tight frame")
    say(f"  {N_RESTARTS} restarts of {N_ITER} steps, seed {SEED}")
    say("")
    header = (f"{'(n,p)':>9} | {'K free':>12} {'M2':>10} {'M4':>8} "
              f"| {'K frame':>12} {'M2':>4} {'M4':>8} | {'frame err':>10}")
    say(header)
    say("-" * len(header))

    rows = []
    for n, p in CASES:
        U_free = energy_minimising(p, n, n_restarts=N_RESTARTS,
                                   n_iter=N_ITER, seed=SEED)
        U_tf = constrained_minimiser(p, n)

        K_free, K_tf = design_energy(U_free), design_energy(U_tf)
        M2_free, M4_free = moments(U_free)
        M2_tf, M4_tf = moments(U_tf)
        fe = frame_error(U_free)

        say(f"{f'({n},{p})':>9} | {K_free:12.6f} {M2_free:10.2e} {M4_free:8.3f} "
            f"| {K_tf:12.6f} {M2_tf:4.0f} {M4_tf:8.3f} | {fe:10.2e}")

        rows.append({
            "n": n, "p": p,
            "K_unconstrained": K_free, "M2_unconstrained": M2_free,
            "M4_unconstrained": M4_free, "frame_error_unconstrained": fe,
            "K_tight_frame": K_tf, "M2_tight_frame": M2_tf,
            "M4_tight_frame": M4_tf,
            "tight_frame_is_worse": K_tf > K_free,
        })

    say("")
    worse = all(r["tight_frame_is_worse"] for r in rows)
    say(f"best tight frame has strictly larger energy in every case: {worse}")
    say("The unconstrained optimum accepts a small M2 penalty for a larger M4")
    say("saving, so it is not in general an exact tight frame.")

    out_csv = os.path.join(here, "results", "tightframe_table.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    say(f"\nwrote {out_csv}")

    with open(os.path.join(here, "results", "exp_tightframe.log"), "w",
              encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
