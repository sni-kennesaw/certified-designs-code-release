"""Table S1 of the supplement: the certificate on library entries.

Loads each stored design, certifies it afresh and computes the gap left by the
semidefinite relaxation bound ``n(n-1) Phi(0)``, which drops ``rank G <= p``.

Run:  python scripts/table_certified.py   ->  results/certified_library_table.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from projdesign import Phi  # noqa: E402
from projdesign.certify import certify_design  # noqa: E402
from projdesign.library import load  # noqa: E402

SIZES = [(2, 8), (2, 16), (2, 64), (3, 4), (3, 6), (3, 8), (3, 64), (4, 6),
         (5, 10), (5, 64), (10, 64), (20, 60), (50, 75)]   # (p, n)


def main() -> None:
    rows = []
    print(f"{'p':>3} {'n':>4} {'K':>13} {'DY bound':>13} {'rel gap':>10} "
          f"{'SDP gap':>8} {'ratio':>7}  cert")
    for p, n in SIZES:
        r = certify_design(load(n, p))
        K_sdp = n * (n - 1) * float(Phi(0.0, p))
        rel_gap_sdp = (r["K"] - K_sdp) / r["K"]
        print(f"{p:3d} {n:4d} {r['K']:13.6f} {r['K_lower']:13.6f} {r['rel_gap']:10.2e} "
              f"{rel_gap_sdp:8.3f} {r['variance_ratio']:7.3f}  "
              f"{'optimal' if r['certified_optimal'] else r['method']}")
        rows.append({"p": p, "n": n, "K": r["K"], "K_lower": r["K_lower"],
                     "rel_gap": r["rel_gap"], "rel_gap_sdp": rel_gap_sdp,
                     "variance_ratio": r["variance_ratio"], "method": r["method"],
                     "certified_optimal": r["certified_optimal"]})
    with open(ROOT / "results" / "certified_library_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
