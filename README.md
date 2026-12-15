# Certified Optimal Designs for Randomized Projection Estimators

Software and data for the paper

> Sherry Ni and Xiaoming Huo. *Certified Optimal Designs for Randomized
> Projection Estimators.* Submitted to the *Journal of Computational and Graphical Statistics*, 2026.

This repository contains the method, the library of certified designs, and one
seeded script for every table and figure in the paper and its online
supplement, together with the output each script produced.

## What it does

Many expensive quantities in `p` dimensions are averages over directions on
the sphere of something cheap in one dimension: the energy distance, sliced
Wasserstein distances, and other distance-based statistics. Averaging over `n`
directions, with a fresh uniformly random rotation applied to them at each use,
gives an estimator that is exactly unbiased whatever the directions are, so
choosing the directions is purely a variance problem. For every integrand, that
variance is a pairwise kernel energy of the directions, and a linear
programming bound certifies how close a given design is to the best possible
one.

The shipped **design library** holds 99 designs for `2 <= p <= 50`. Thirty-five
are floating-point copies of configurations proved optimal (equiangular tight
frames and equispaced lines), and none has variance more than 1.16 times the
smallest possible.

## Installation

Python 3.10 or later.

```bash
git clone <URL of this repository>
cd certified-designs
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Nothing is installed as a package: `projdesign` is imported from the repository
root, so run every command from the root.

## Use the library

```python
import numpy as np
from projdesign.library import load, recommend
from projdesign.estimators import random_rotation

U = load(n=20, p=10)                                   # (10, 20) array, unit columns
UQ = random_rotation(10, np.random.default_rng(0)) @ U # draw a fresh rotation at each use
recommend(p=10, target_sd=0.05)                        # smallest stocked n for a variance budget
```

The rotation is not optional: a design held fixed estimates a different
quantity, however much data there is. `library/manifest.csv` has one row per
design with its energy, certified bound, variance and gain over random
directions; `library/README.md` explains every column.

## Repository layout

```
projdesign/   the package
  framework.py    the general variance identity and certificate, for any integrand
  core.py         the energy-distance instance
  certify.py      the linear programming certificate and its exact repair
  designs.py      the constructions (closed forms and energy minimization)
  estimators.py   the randomly rotated estimator
  library.py      loading and building the design library
  testing.py, queueing.py, sliced.py   the applications in the paper
scripts/      one script per experiment, plus three verifiers
library/      the design library: 99 designs (.npy) and their manifest
data/         the HTRU2 pulsar data (Lyon et al. 2016; UCI Machine Learning
              Repository, CC BY 4.0, doi:10.24432/C5DK6R), checked by SHA-256 on load
results/      every number in the paper, as produced by the scripts
  figures/    the figures
```

## Replicating the paper

Every output is committed, so nothing needs to be rerun to check a number.
Every script is seeded, so a rerun reproduces the committed output; the seed
behind each number is listed in `results/seeds.md`.

**Verifiers.** Three scripts numerically check every claim the paper does not
prove on the page. All 49 checks pass, in about ten minutes in total.

```bash
python scripts/verify_framework.py     # 14 checks: variance identity, harmonic transfer, other integrands
python scripts/verify_certificate.py   # 26 checks: the certificate, closed forms, SDP and MIP baselines, the library
python scripts/verify_geometry.py      #  9 checks: the earlier worst-case criterion that the paper replaces (Section 1.3)
```

**Which script made which table or figure.**

| Paper | Script | Output in `results/` |
|---|---|---|
| Table S1 (certified optimality gaps) | `table_certified.py` | `certified_library_table.csv` |
| Tables S7, S8, Figure S3 (tandem-queue validation and its timings) | `experiment_validation.py` (`--power-only` reruns the power table without the timing study) | `validation_table.csv`, `validation_cost.csv`, `figures/validation_power.pdf` |
| Table S11 (variance decomposition) | `experiment_decomposition.py` | `decomposition.csv` |
| Table S2 (variance ratio at fixed `n/p`) | `experiment_ratio.py` | `ratio_table.csv` |
| Table S3 (choosing `n` from a variance budget) | `build_library.py`, then `rebuild_entries.py` | `../library/manifest.csv` |
| Figure S1, Table S4 (variance against `n`, fitted slopes) | `experiment_variance.py`, then `fit_slopes.py`; `plot_variance.py` redraws the figure alone | `variance_table.csv`, `variance_slopes.csv`, `tab_slopes.tex`, `figures/variance_vs_n.pdf` |
| Table S5 (energy minimizer against the best tight frame) | `experiment_tightframe.py` | `tightframe_table.csv` |
| Table S6, Figure S2 (two-sample test power) | `experiment_power.py`, then `summarize_power.py` | `power_table.csv`, `power_summary.csv`, `figures/power_vs_n.pdf` |
| Table 1 (HTRU2 pulsar data: distance estimates, contamination test) | `experiment_realdata.py` (`--estimation-only` reruns the distance estimates alone, `--share-only` the variance decomposition) | `realdata_power.csv`, `realdata_share.csv`, `realdata_estimation.csv`, `realdata_cost.csv` |
| Tables S9, S10 and the degree-four share (sliced Wasserstein) | `experiment_sliced.py` (`--degree-share-only` reruns the share alone) | `sliced_translation.csv`, `sliced_general.csv`, `sliced_degree_share.csv` |
| Timings (supplement, Section S4.13) | `experiment_timing.py` | `timing_table.csv` |
| Seed of every number | `record_seeds.py` | `seeds.md`, `seeds.csv` |

Run any of them as `python scripts/<name>.py` from the repository root.

The library is regenerated deliberately, never as a side effect:
`build_library.py` builds every entry and `rebuild_entries.py` re-optimizes
selected ones. `recertify_library.py` recomputes every certificate without
touching the designs and writes `results/recertify.csv`, old against new. `verify_certificate.py` fails if any library entry is worse than
its own run of the algorithm, so the library and the paper's tables cannot
disagree.

## How to cite

```bibtex
@article{ni2026certified,
  author  = {Ni, Sherry and Huo, Xiaoming},
  title   = {Certified Optimal Designs for Randomized Projection Estimators},
  journal = {Submitted to the Journal of Computational and Graphical Statistics},
  year    = {2026}
}
```

## License

MIT; see `LICENSE`.

## Contact

Sherry Ni (sni@kennesaw.edu) and Xiaoming Huo (huo@gatech.edu).
