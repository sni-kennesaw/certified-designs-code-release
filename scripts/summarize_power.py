"""Summarise ``results/power_table.csv`` into ``results/power_summary.csv``.

Split out from ``experiment_power.py`` because the experiment costs about ninety
minutes and the summary costs milliseconds: the headline statistics can be
revised, or new ones added, without paying for the power curve again.

Two statistics are reported, and the first is often undefined.

``n_*_95``
    directions needed to reach 95% of the exact test's power.  This is the
    obvious criterion and the wrong one: the projected test converges to the
    exact test from below, so if it saturates a hair under the threshold -- as it
    does at ``p = 20`` -- the criterion returns nothing for *either* method and
    the comparison is lost.  Reported when defined, and reported as undefined
    when not.

``n_iid_matching_design_at_p``
    the number of i.i.d. directions that match the certified design at ``n = p``.
    This is the question a user actually has ("how many random directions is one
    designed direction worth?"), it is defined whenever the i.i.d. curve reaches
    the design's power, and it is what the paper's two-sample study quotes.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from projdesign.core import randomized_variance, randomized_variance_iid  # noqa: E402
from projdesign.library import best_design, load                          # noqa: E402


def get_design(n: int, p: int):
    try:
        return load(n, p)
    except FileNotFoundError:
        return best_design(n, p, n_restarts=4, n_iter=1800)[0]


def crossing(points: list[tuple[int, float]], target: float) -> float:
    """Smallest ``n`` reaching ``target``, log-interpolated on the running maximum.

    The running maximum guards against a single downward wiggle in an estimated
    power curve pushing the crossing to the right.  Returns nan if the grid never
    reaches the target, which is a reportable outcome rather than a failure.
    """
    ys, run = [], 0.0
    for n0, y0 in sorted(points):
        run = max(run, y0)
        ys.append((n0, run))
    if not ys:
        return float("nan")
    if ys[0][1] >= target:
        return float(ys[0][0])
    for (n0, y0), (n1, y1) in zip(ys, ys[1:]):
        if y0 < target <= y1:
            w = (target - y0) / (y1 - y0)
            return float(np.exp(np.log(n0) + w * (np.log(n1) - np.log(n0))))
    return float("nan")


def main() -> None:
    rows = list(csv.DictReader(open(ROOT / "results" / "power_table.csv")))
    for r in rows:
        r["n"] = int(r["n"])
        r["power"] = float(r["power"])
        r["c"] = float(r["c"])

    p = 20                                   # matches experiment_power.py
    exact = [r for r in rows if r["method"] == "exact" and r["c"] > 0]
    pw_exact = exact[0]["power"]
    size_exact = [r for r in rows if r["method"] == "exact" and r["c"] == 0][0]["power"]
    pts = {m: [(r["n"], r["power"]) for r in rows if r["method"] == m]
           for m in ("design", "iid")}

    nd = crossing(pts["design"], 0.95 * pw_exact)
    ni = crossing(pts["iid"], 0.95 * pw_exact)
    pw_at_p = next(y for n, y in pts["design"] if n == p)
    n_match = crossing(pts["iid"], pw_at_p)
    vr = randomized_variance_iid(p, p) / randomized_variance(get_design(p, p))
    sizes = [r["power"] for r in rows if r["method"] == "design-size"] + [size_exact]

    print(f"exact test: power {pw_exact:.3f}, size {size_exact:.3f}")
    print(f"design saturates at {max(y for _, y in pts['design']):.3f}")
    print(f"sizes observed across all methods and n: "
          f"[{min(sizes):.3f}, {max(sizes):.3f}] at nominal 0.05")
    if np.isnan(nd) or np.isnan(ni):
        print("95%-of-exact criterion: undefined (a curve never reaches "
              f"{0.95 * pw_exact:.3f})")
    else:
        print(f"95%-of-exact: design {nd:.1f}, iid {ni:.1f}, ratio {ni / nd:.2f}")
    print(f"design at n = p = {p} has power {pw_at_p:.3f}; "
          f"i.i.d. reaches it at n = {n_match:.1f}")
    print(f"  direction ratio {n_match / p:.2f}   vs norm variance ratio {vr:.2f}")

    with open(ROOT / "results" / "power_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["p", "m_per_group", "c", "alpha", "n_perm", "n_rep",
                    "exact_power", "exact_size", "design_saturation",
                    "size_min", "size_max", "n_design_95", "n_iid_95",
                    "direction_ratio_95", "power_design_at_n_eq_p",
                    "n_iid_matching_design_at_p", "direction_ratio_matched",
                    "variance_ratio_norm_at_n_eq_p"])
        w.writerow([p, 250, exact[0]["c"], 0.05, 199, 500, pw_exact, size_exact,
                    max(y for _, y in pts["design"]), min(sizes), max(sizes),
                    nd, ni, ni / nd if nd == nd and ni == ni else float("nan"),
                    pw_at_p, n_match, n_match / p, vr])
    print("\nwrote results/power_summary.csv")


if __name__ == "__main__":
    main()
