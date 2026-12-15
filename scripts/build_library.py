"""Build the certified design library: designs + certificates over an (n, p) grid.

Writes ``library/designs/p{p}_n{n}.npy``, ``library/manifest.csv``,
``library/manifest.json`` and ``library/README.md``.  This is the artefact the
paper ships: a user who wants a projection design never runs an optimiser, they
read a file, and the file comes with a proof of how close to optimal it is.

    python scripts/build_library.py            # the default grid, ~20 min
    python scripts/build_library.py --quick    # a small grid, ~1 min
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from projdesign.library import DEFAULT_ROOT, default_grid, write_library  # noqa: E402

README = """# Certified projection designs

Each `designs/p{{p:03d}}_n{{n:03d}}.npy` is a `(p, n)` array with unit columns:
`n` directions in `R^p`, minimising the kernel energy

    K(U) = sum_{{i != j}} Phi(u_i^T u_j),   Phi(r) = (2/(pi p)) (sqrt(1-r^2) + r asin r),

which by the variance identity is *exactly* the variance of the randomly rotated
projection estimator.  Use them as

    import numpy as np
    U = np.load("designs/p010_n020.npy")     # p = 10, n = 20

and draw a fresh Haar rotation `Q` at each use; `Q @ U` is the design to project
onto.  The rotation is what makes the estimator unbiased, and it costs `O(p^3)`
once per evaluation.

`manifest.csv` carries one row per design:

| column | meaning |
|---|---|
| `K`, `K_lower` | achieved energy and a Delsarte--Yudin lower bound valid for **every** design of `n` lines in `R^p` |
| `rel_gap` | `(K - K_lower)/K`; `0` means the design is proved globally optimal |
| `variance` | `Var_Q` of the estimator, the quantity a user should budget against |
| `variance_ratio` | worst-case factor by which the variance can exceed the optimum |
| `gain_over_iid` | `Var_iid / Var_Q` at the same `n` |
| `strength` | `t` such that `{{+-u_i}}` is a spherical `t`-design; the estimator is **exact** for every integrand of degree `<= t` |
| `certified_optimal` | the certificate closed to machine precision |

Because `strength` is a property of the design and not of the integrand, an
entry with `strength >= 3` (a unit-norm tight frame) is simultaneously optimal
for any quadratic integrand -- sliced `W_2` on a translation family, for one,
where it gives *zero* variance.

Regenerate with `python scripts/build_library.py`.
Total entries: {count}.  Built in {minutes:.1f} min.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small grid, for smoke tests")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--iters", type=int, default=1800)
    args = ap.parse_args()

    grid = ([(n, p) for p in (2, 3, 5, 10) for n in (p, p + 1, 2 * p)]
            if args.quick else default_grid())

    t0 = time.time()
    rows = write_library(grid, root=args.root, n_restarts=args.restarts,
                         n_iter=args.iters)
    dt = (time.time() - t0) / 60.0

    opt = sum(r["certified_optimal"] for r in rows)
    worst = max(r["variance_ratio"] for r in rows if r["variance_ratio"] < float("inf"))
    print(f"\n{len(rows)} entries, {opt} certified globally optimal, "
          f"worst certified variance ratio {worst:.4f}, {dt:.1f} min")

    (Path(args.root) / "README.md").write_text(
        README.format(count=len(rows), minutes=dt), encoding="utf-8")


if __name__ == "__main__":
    main()
