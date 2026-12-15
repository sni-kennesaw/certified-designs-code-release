# Certified projection designs

Each `designs/p{p:03d}_n{n:03d}.npy` is a `(p, n)` array with unit columns:
`n` directions in `R^p`, minimising the kernel energy

    K(U) = sum_{i != j} Phi(u_i^T u_j),   Phi(r) = (2/(pi p)) (sqrt(1-r^2) + r asin r),

which by the variance identity of the paper fixes the variance of the randomly
rotated projection estimator exactly, through
`Var_Q = [n/p + K(U)] / (n kappa_p)^2 - 1`.  Use them as

    import numpy as np
    U = np.load("designs/p010_n020.npy")     # p = 10, n = 20

and draw a fresh Haar rotation `Q` at each use; `Q @ U` is the design to project
onto.  The rotation is what makes the estimator unbiased, and it costs `O(p^3)`
once per evaluation.

`manifest.csv` carries one row per design, with all seventeen columns below:

| column | meaning |
|---|---|
| `n`, `p` | number of directions, and the ambient dimension |
| `construction` | how the design was produced: `orthonormal`, `simplex`, `equispaced`, `descent` (Riemannian energy minimisation), or `repeated-orthonormal+descent` |
| `K`, `K_lower` | achieved energy and a Delsarte–Yudin lower bound valid for **every** design of `n` lines in `R^p` |
| `rel_gap` | `(K - K_lower)/K`; `0` means the design is proved globally optimal |
| `variance` | `Var_Q` of the estimator, the quantity a user should budget against |
| `variance_lower` | the lower bound on `Var_Q` implied by `K_lower`, clamped at `0`; a `0` here means the energy is certified but the implied variance bound is vacuous |
| `variance_ratio` | `variance / variance_lower`, the worst-case factor by which the variance can exceed the optimum (`inf` if that bound is vacuous; no shipped entry is) |
| `variance_iid` | `Var` of `n` i.i.d. uniform directions, the baseline |
| `gain_over_iid` | `variance_iid / variance` at the same `n` |
| `certified_optimal` | `True` when the certificate closed to machine precision |
| `certificate` | which bound was used: `orthonormal` (the constant `Phi(0)` bound for `n <= p`), `hermite` (exact interpolation), `lp` (numerically solved, then repaired exactly), or `etf` (the closed-form tangent-line bound). The shipped build uses the first three |
| `strength` | `t` such that `{+-u_i}` is a spherical `t`-design; the estimator is **exact** for every even polynomial integrand of degree `<= t` |
| `coherence` | `max_{i != j} \|u_i' u_j\|` |
| `welch` | the Welch coherence `sqrt((n-p)/(p(n-1)))`; `coherence == welch` characterises an equiangular tight frame |
| `frame_error` | `\|\|sum_i u_i u_i' - (n/p) I\|\|_F / (n/p)`; `0` for an exact unit-norm tight frame |

Because `strength` is a property of the design and not of the integrand, an
entry with `strength >= 3` is a unit-norm tight frame *to the tolerance of the
strength test*, and so is near-optimal for any quadratic integrand — sliced
`W_2` on a translation family, for one.

**Check `frame_error` before relying on that.** 51 entries have `strength >= 3`,
but only 34 are tight frames to machine precision. The other 17 carry a
`frame_error` of up to `4.7e-3`, which gives a quadratic integrand a variance of
order `10^-8` rather than the exact zero an algebraic frame delivers: energy
minimisation trades a small degree-2 penalty for a larger degree-4 saving, so
the optimum for `Phi` is not in general an exact tight frame (see Section
S3.6 of the supplement). If you need exactness at degree two, use `k` rotated orthonormal bases
(`projdesign.designs.repeated_orthonormal`), for which the tight-frame identity
holds by construction.

Regenerate with `python scripts/build_library.py` (14.5 min) and then
`python scripts/rebuild_entries.py` (12.9 min), which gives a few
hard entries a larger descent budget and keeps a design only if it improves.
Total entries: 99.
