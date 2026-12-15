"""Real data: the HTRU2 pulsar candidates.

The data are the 17,898 pulsar candidates of the HTRU2 data set (UCI Machine
Learning Repository, CC BY 4.0; Lyon et al. 2016), collected by the High Time
Resolution Universe survey with the Parkes radio telescope.  Each candidate is
described by eight features -- the mean, standard deviation, excess kurtosis
and skewness of its integrated pulse profile and of its DM-SNR curve -- and
was labelled by human annotators as noise or radio-frequency interference
(16,259 candidates) or as a real pulsar (1,639).  The features are skewed and
heavy tailed.  Every feature is standardised over the pooled sample, so
``p = 8``.

Two studies, each comparing the certified library design with i.i.d. uniform
directions:

**A. Detecting contamination (testing).**  A clean sample of ``m`` noise
candidates is compared with a sample in which a fraction ``pi`` are pulsars.
Both samples are drawn without replacement from the data, so at ``pi = 0`` the
pooled sample is exchangeable and every test is exact.  Reported: rejection
rate against ``pi`` for the exact energy test, the design and i.i.d.
directions, together with the design share of the variance.

**B. Estimating the distance between the classes (estimation).**  On the full
data, the energy distance and the squared sliced ``W_2`` distance between
noise and pulsar candidates are estimated from ``n`` rotated directions.  The
exact energy distance is computed once by brute force; sliced ``W_2`` has no
closed form, but both estimators are unbiased, so their variances over
rotations are compared directly.

Outputs ``results/realdata_power.csv``, ``results/realdata_share.csv``,
``results/realdata_estimation.csv`` and ``results/realdata_cost.csv``.
"""

from __future__ import annotations

import csv
import hashlib
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from projdesign.designs import iid_uniform, repeated_orthonormal    # noqa: E402
from projdesign.estimators import (energy_distance_exact,           # noqa: E402
                                   energy_distance_projected, random_rotation)
from projdesign.core import C_unbiased                              # noqa: E402
from projdesign.library import load                                 # noqa: E402
from projdesign.sliced import sliced_wasserstein                    # noqa: E402
from projdesign.testing import permutation_test                     # noqa: E402

DATA = ROOT / "data" / "HTRU_2.csv"
URL = "https://archive.ics.uci.edu/static/public/372/htru2.zip"
SHA256 = "b13b4d8929e96ecd196e464c1c8a454c3ac2ffa631015f6388957531a9923f59"

P = 8
M = 200                       # events per sample in the test
N_PERM = 199
ALPHA = 0.05
N_REP = 500
PI_GRID = [0.0, 0.05, 0.10, 0.15, 0.20]
N_DES = 8                     # n = p
IID_MULTIPLES = {"iid": 1, "iid2": 2, "iid4": 4}
SEED = 20261214

N_GRID_EST = [8, 16, 32]
N_ROT_EST = 400

N_DATA_SHARE = 200            # data sets in the variance decomposition
N_ROT_SHARE = 50              # rotations per data set


def load_data() -> tuple[np.ndarray, np.ndarray]:
    """Standardised noise and pulsar candidates; downloads and checks the file once."""
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        zpath = DATA.with_suffix(".zip")
        urllib.request.urlretrieve(URL, zpath)
        with zipfile.ZipFile(zpath) as zf:
            DATA.write_bytes(zf.read("HTRU_2.csv"))
        zpath.unlink()
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"{DATA} has SHA-256 {digest}, expected {SHA256}")
    # The file ends its lines with a bare carriage return; split on whitespace.
    raw = np.array([line.split(",") for line in DATA.read_text().split()], dtype=float)
    X = raw[:, :P]
    lab = raw[:, P].astype(int)
    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    return Z[lab == 0], Z[lab == 1]


def draw_pair(G: np.ndarray, H: np.ndarray, pi: float, rng: np.random.Generator):
    """A clean noise sample and a sample with a fraction ``pi`` of pulsars."""
    gi = rng.choice(len(G), 2 * M, replace=False)
    k = int(rng.binomial(M, pi))
    X = G[gi[:M]]
    Y = np.vstack([G[gi[M:2 * M - k]], H[rng.choice(len(H), k, replace=False)]])
    return X, Y


def study_power(G, H, U_des) -> list[dict]:
    methods = ["exact", "design"] + list(IID_MULTIPLES)
    rows = []
    for pi in PI_GRID:
        line = {"pi": pi}
        for name in methods:
            rng = np.random.default_rng(SEED + int(1000 * pi))   # common data
            hits = 0
            for _ in range(N_REP):
                X, Y = draw_pair(G, H, pi, rng)
                if name == "exact":
                    U = None
                elif name == "design":
                    U = U_des
                else:
                    U = iid_uniform(P, IID_MULTIPLES[name] * N_DES,
                                    seed=int(rng.integers(2 ** 62)))
                hits += permutation_test(X, Y, rng, U=U, n_perm=N_PERM,
                                         alpha=ALPHA)["reject"]
            line[name] = hits / N_REP
        rows.append(line)
        print(f"  pi = {pi:.2f}: " + "  ".join(f"{k} {line[k]:.3f}" for k in methods),
              flush=True)
    return rows


def study_share(G, H, U_des) -> list[dict]:
    """Design share of the variance of the projected statistic, at eta = 0.15.

    Both kinds of directions see the same data sets.  The rotated estimator is
    unbiased for the exact statistic, so the between-data component
    Var_D(E_Q[S | D]) is the variance of the *exact* statistic over data sets;
    computing it directly avoids the 1/R bias of the variance of per-data-set
    means over R rotations.  The within-data component is the mean over data
    sets of the variance over rotations (unbiased, ddof = 1).
    """
    rng = np.random.default_rng(SEED + 7)
    exact, within = [], {"design": [], "iid": []}
    for _ in range(N_DATA_SHARE):
        X, Y = draw_pair(G, H, 0.15, rng)
        exact.append(energy_distance_exact(X, Y))
        for kind in ("design", "iid"):
            vals = []
            for _ in range(N_ROT_SHARE):
                U = U_des if kind == "design" else iid_uniform(
                    P, N_DES, seed=int(rng.integers(2 ** 62)))
                vals.append(energy_distance_projected(
                    X, Y, random_rotation(P, rng) @ U, C=C_unbiased(N_DES, P)))
            within[kind].append(np.var(vals, ddof=1))
    samp = float(np.var(exact, ddof=1))
    rows = []
    for kind in ("design", "iid"):
        des = float(np.mean(within[kind]))
        rows.append({"directions": kind, "n": N_DES, "sampling_var": samp,
                     "design_var": des, "design_share": des / (samp + des)})
        print(f"  {kind}: design share {des / (samp + des):.3f}", flush=True)
    return rows


def energy_exact_chunked(X: np.ndarray, Y: np.ndarray, block: int = 2000) -> float:
    def mean_dist(A, B):
        s = 0.0
        for i in range(0, len(A), block):
            a = A[i:i + block]
            d2 = (a * a).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * a @ B.T
            s += np.sqrt(np.maximum(d2, 0.0)).sum()
        return s / (len(A) * len(B))
    return 2.0 * mean_dist(X, Y) - mean_dist(X, X) - mean_dist(Y, Y)


def study_estimation(G, H) -> tuple[list[dict], list[dict]]:
    t0 = time.time()
    exact = energy_exact_chunked(G, H)
    t_exact = time.time() - t0
    print(f"  exact energy distance {exact:.6f} ({t_exact:.1f} s)", flush=True)
    rows, cost = [], []
    for n in N_GRID_EST:
        U_des = load(n, P)
        for stat in ("energy", "sw2"):
            out = {}
            # "coupled" is orthogonal coupling: a union of n/p independently
            # rotated orthonormal bases, drawn afresh for every estimate.
            labels = ("design", "iid", "coupled") if n > P and n % P == 0 else ("design", "iid")
            for label in labels:
                rng = np.random.default_rng(SEED + 100 * n + (stat == "sw2")
                                            + (5000 if label == "coupled" else 0))
                vals, t0 = [], time.time()
                for _ in range(N_ROT_EST):
                    if label == "design":
                        U = U_des
                    elif label == "iid":
                        U = iid_uniform(P, n, seed=int(rng.integers(2 ** 62)))
                    else:
                        U = repeated_orthonormal(P, n // P, seed=int(rng.integers(2 ** 62)))
                    UQ = random_rotation(P, rng) @ U
                    if stat == "energy":
                        vals.append(energy_distance_projected(G, H, UQ,
                                                              C=C_unbiased(n, P)))
                    else:
                        vals.append(sliced_wasserstein(G, H, UQ, q=2.0))
                out[label] = np.asarray(vals)
                out[label + "_s"] = (time.time() - t0) / N_ROT_EST
            # Sliced W2 has no closed form; the mean of the design estimates,
            # the least variable unbiased estimate available, normalizes it.
            target = exact if stat == "energy" else float(np.mean(out["design"]))
            rel = {k: float(np.sqrt(np.mean((out[k] - target) ** 2)) / target)
                   for k in ("design", "iid")}
            # Both estimators are unbiased, so the standard deviation over
            # rotations is the error; it needs no estimate of the target.
            sd = {k: float(np.std(out[k], ddof=1) / target) for k in labels}
            row = {"statistic": stat, "n": n, "target": target,
                   "target_is_exact": stat == "energy",
                   "rel_rmse_design": rel["design"], "rel_rmse_iid": rel["iid"],
                   "rel_sd_design": sd["design"], "rel_sd_iid": sd["iid"],
                   "rel_sd_coupled": sd.get("coupled", float("nan")),
                   "variance_ratio": float(np.var(out["iid"], ddof=1)
                                           / np.var(out["design"], ddof=1)),
                   "mean_design": float(out["design"].mean()),
                   "mean_iid": float(out["iid"].mean())}
            rows.append(row)
            print(f"  {stat:6s} n = {n:2d}: rel. RMSE design {rel['design']:.4f}, "
                  f"iid {rel['iid']:.4f}; rel. SD design {sd['design']:.4f}, "
                  f"iid {sd['iid']:.4f}, coupled {sd.get('coupled', float('nan')):.4f}; "
                  f"variance ratio {row['variance_ratio']:.2f}",
                  flush=True)
            if stat == "energy":
                cost.append({"n": n, "design_seconds": out["design_s"],
                             "exact_seconds": t_exact,
                             "speedup": t_exact / out["design_s"]})
    return rows, cost


def write(name: str, rows: list[dict]) -> None:
    with open(ROOT / "results" / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    estimation_only = "--estimation-only" in sys.argv[1:]
    G, H = load_data()
    print(f"HTRU2: {len(G)} noise, {len(H)} pulsar candidates, p = {P}")
    U_des = load(N_DES, P)

    if "--share-only" in sys.argv[1:]:
        print("\n   design share at eta = 0.15 (studies A and B skipped)")
        write("realdata_share.csv", study_share(G, H, U_des))
        return

    if estimation_only:
        print("\nB. distance between the classes, full data (study A skipped)")
        est, cost = study_estimation(G, H)
        write("realdata_estimation.csv", est)
        write("realdata_cost.csv", cost)
        return

    print("\nA. contamination test "
          f"(m = {M}, {N_PERM} permutations, {N_REP} replications)")
    write("realdata_power.csv", study_power(G, H, U_des))
    print("\n   design share at pi = 0.15")
    write("realdata_share.csv", study_share(G, H, U_des))

    print("\nB. distance between the classes, full data")
    est, cost = study_estimation(G, H)
    write("realdata_estimation.csv", est)
    write("realdata_cost.csv", cost)


if __name__ == "__main__":
    main()
