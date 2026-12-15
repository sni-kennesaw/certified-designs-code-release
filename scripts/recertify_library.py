"""Re-certify every stored library design without re-optimizing it.

Loads each design file, recomputes its Delsarte--Yudin certificate with the
current ``projdesign.certify`` (grid margin over every coarse interval plus a
floating-point allowance), rewrites ``library/manifest.csv`` and
``manifest.json``, and writes ``results/recertify.csv`` comparing the old and
new bounds.  The designs themselves are not touched.

    python scripts/recertify_library.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from projdesign.library import DEFAULT_ROOT, _record, _plain, manifest  # noqa: E402


def main() -> None:
    root = Path(DEFAULT_ROOT)
    old_rows = manifest(root)
    new_rows, cmp = [], []
    for k, old in enumerate(old_rows, 1):
        n, p = int(old["n"]), int(old["p"])
        U = np.load(root / "designs" / f"p{p:03d}_n{n:03d}.npy")
        rec = _record(U, old["construction"])
        new_rows.append({f: _plain(rec[f]) for f in old})
        cmp.append({"n": n, "p": p,
                    "K": rec["K"],
                    "K_lower_old": old["K_lower"], "K_lower_new": rec["K_lower"],
                    "variance_ratio_old": old["variance_ratio"],
                    "variance_ratio_new": rec["variance_ratio"],
                    "certified_optimal_old": old["certified_optimal"],
                    "certified_optimal_new": rec["certified_optimal"],
                    "certificate": rec["certificate"]})
        print(f"[{k:3d}/{len(old_rows)}] p={p:3d} n={n:3d} "
              f"ratio {old['variance_ratio']:.6f} -> {rec['variance_ratio']:.6f} "
              f"{'OPTIMAL' if rec['certified_optimal'] else ''}", flush=True)
    fields = list(old_rows[0].keys())
    with open(root / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(new_rows)
    with open(root / "manifest.json", "w") as fh:
        json.dump(new_rows, fh, indent=1)
    out = ROOT / "results" / "recertify.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cmp[0].keys()))
        w.writeheader()
        w.writerows(cmp)
    fin = [r["variance_ratio_new"] for r in cmp if np.isfinite(r["variance_ratio_new"])]
    print(f"\n{sum(r['certified_optimal_new'] for r in cmp)} certified optimal "
          f"(was {sum(bool(r['certified_optimal_old']) for r in cmp)}); "
          f"worst variance ratio {max(fin):.6f} "
          f"(was {max(r['variance_ratio_old'] for r in cmp if np.isfinite(r['variance_ratio_old'])):.6f})")


if __name__ == "__main__":
    main()
