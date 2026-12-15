"""Rebuild selected library entries with a larger descent budget.

``build_library.py`` gives every entry the same modest budget.  Where ``n/p`` is
large the energy has many local minima and that budget does not always find the
best of them; this script spends more on the entries named below and keeps a new
design only if its energy is strictly lower, so no entry can get worse.  The
manifest rows are recertified and rewritten in place.

    python scripts/rebuild_entries.py                 # the entries listed in ENTRIES
    python scripts/rebuild_entries.py --entry 64,3    # one entry, (n, p)

Only entries that no stochastic experiment loads are listed: changing a design
that ``experiment_power.py``, ``experiment_decomposition.py`` or
``experiment_sliced.py`` reads would change their committed output.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from projdesign.library import DEFAULT_ROOT, manifest, rebuild_entry  # noqa: E402

# (n, p): the entries at which a single run of Algorithm 1 in
# verify_certificate.py had found a lower energy than the library held.
ENTRIES = [(8, 3), (16, 3), (64, 3), (6, 4), (64, 5), (64, 10)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", action="append", metavar="N,P",
                    help="rebuild this (n, p) instead of the default list; repeatable")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--iters", type=int, default=4000)
    args = ap.parse_args()

    entries = ([tuple(int(x) for x in e.split(",")) for e in args.entry]
               if args.entry else ENTRIES)
    print(f"budget per entry: {args.seeds} seeds x {args.restarts} restarts x "
          f"{args.iters} iterations, plus descent from the stored design")
    t0 = time.time()
    for n, p in entries:
        rebuild_entry(n, p, root=args.root, n_seeds=args.seeds,
                      n_restarts=args.restarts, n_iter=args.iters)

    rows = manifest(args.root)
    ratios = sorted(r["variance_ratio"] for r in rows if r["variance_ratio"] < float("inf"))
    gaps = sorted(r["rel_gap"] for r in rows)
    worst = max(rows, key=lambda r: r["variance_ratio"] if r["variance_ratio"] < float("inf") else 0)
    print(f"\n{len(rows)} entries, {sum(r['certified_optimal'] for r in rows)} certified "
          f"globally optimal, {(time.time() - t0) / 60:.1f} min")
    print(f"certified variance ratio: median {ratios[len(ratios) // 2]:.4f}, "
          f"worst {ratios[-1]:.4f} at (n, p) = ({worst['n']}, {worst['p']})")
    print(f"relative energy gap:      median {gaps[len(gaps) // 2]:.2e}, worst {gaps[-1]:.2e}")


if __name__ == "__main__":
    main()
