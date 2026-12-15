"""A tandem queueing network, for the simulation model-validation application.

Validating a simulation model means asking whether the distribution of its
output matches the distribution of output observed from the system it models.
When the output of one replication is a vector -- peak sojourn time at each of
``J`` stations, say -- that is a multivariate two-sample problem with no
parametric form available, which is precisely what the energy distance is for
and precisely where its ``O(m^2)`` cost bites: a validation study compares many
candidate models, and each comparison is a permutation test.

The system is a ``J``-station tandem queue with Poisson arrivals and exponential
service, driven by the Lindley recursion

    D[k, j] = max( D[k, j-1] , D[k-1, j] ) + S[k, j] ,      D[k, 0] := A[k] ,

with ``D[k, j]`` the departure epoch of customer ``k`` from station ``j``.  The
sojourn time at station ``j`` is ``W[k, j] = D[k, j] - D[k, j-1]``.

**Terminating replications, not one long run.**  Sojourn times within a single
run are heavily autocorrelated -- at ``rho = 0.8`` the lag-1 correlation is above
``0.95`` and it is still ``0.1`` at lag 100 -- so consecutive customers are
nowhere near exchangeable, and a permutation test fed with them rejects at
essentially probability one under its own null.  That is a property of the data,
not of any design, and no choice of projection repairs it.

The system is therefore modelled as **terminating**: a shift begins with the
system empty, ``n_customers`` jobs pass through, and the observation vector is a
per-station summary of that shift.  Distinct shifts are independent by
construction, so the permutation null is exactly right, and the summary
(``max`` by default -- peak congestion) stays strongly non-Gaussian and
cross-station dependent, which is the regime an omnibus distance-based test is
for.  ``tandem_shifts`` vectorises across shifts, which is what makes a power
study affordable.
"""

from __future__ import annotations

import numpy as np

__all__ = ["tandem_sojourns", "tandem_shifts", "utilisation"]


def utilisation(lam: float, mu: np.ndarray) -> np.ndarray:
    """Per-station traffic intensity ``rho_j = lambda / mu_j``; stable iff all < 1."""
    return float(lam) / np.asarray(mu, dtype=float)


def tandem_sojourns(n_customers: int, lam: float, mu: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """One continuous run: ``(n_customers, J)`` per-station sojourn times.

    Retained because it is the transparent statement of the model, and because
    the steady-state means it produces check against Burke's theorem -- the
    departure process of an M/M/1 queue is Poisson, so every station behaves as
    an independent M/M/1 and each mean sojourn time is ``1/(mu - lambda)``.
    Successive rows are strongly dependent; see the module docstring.
    """
    mu = np.asarray(mu, dtype=float)
    J = mu.size
    A = np.cumsum(rng.exponential(1.0 / lam, size=n_customers))
    S = rng.exponential(1.0 / mu, size=(n_customers, J))

    W = np.empty((n_customers, J))
    prev_dep = np.zeros(J)
    for k in range(n_customers):
        upstream = A[k]
        for j in range(J):
            start = upstream if upstream > prev_dep[j] else prev_dep[j]
            dep = start + S[k, j]
            W[k, j] = dep - upstream
            prev_dep[j] = dep
            upstream = dep
    return W


def tandem_shifts(n_shifts: int, n_customers: int, lam: float, mu: np.ndarray,
                  rng: np.random.Generator, statistic: str = "max",
                  lam_cv: float = 0.35) -> np.ndarray:
    """``n_shifts`` independent terminating replications; returns ``(n_shifts, J)``.

    Each shift starts empty and processes ``n_customers`` jobs.  The recursion is
    sequential in customer and station but *independent across shifts*, so the
    loop is over the ``n_customers * J`` recursion steps with every shift advanced
    at once -- the whole study then costs milliseconds rather than minutes.

    ``statistic`` is ``"max"`` (peak sojourn per station over the shift; markedly
    right-skewed, the default) or ``"mean"`` (closer to Gaussian, and so the
    less interesting case for an omnibus test).

    ``lam_cv`` is the coefficient of variation of a per-shift arrival rate drawn
    from a Gamma law with mean ``lam``: demand varies from shift to shift, as it
    does.  It is not decoration.  With ``lam_cv = 0`` Burke's theorem makes the
    stations behave as independent M/M/1 queues and the output coordinates are
    nearly uncorrelated, so the validation problem is ``J`` unrelated univariate
    problems and there is nothing multivariate to test.  A shared demand level
    couples every station, which is the structure that makes an omnibus
    multivariate statistic the right instrument.

    Rows are exactly independent and identically distributed, which is what the
    permutation test requires and what one long run does not provide.
    """
    mu = np.asarray(mu, dtype=float)
    J = mu.size
    if lam_cv > 0:
        shape = 1.0 / lam_cv ** 2
        lam_s = rng.gamma(shape, lam / shape, size=(n_shifts, 1))
    else:
        lam_s = np.full((n_shifts, 1), float(lam))
    A = np.cumsum(rng.exponential(1.0, size=(n_shifts, n_customers)) / lam_s, axis=1)
    S = rng.exponential(1.0 / mu, size=(n_shifts, n_customers, J))

    prev_dep = np.zeros((n_shifts, J))
    acc = np.zeros((n_shifts, J))
    for k in range(n_customers):
        upstream = A[:, k]
        for j in range(J):
            dep = np.maximum(upstream, prev_dep[:, j]) + S[:, k, j]
            w = dep - upstream
            if statistic == "max":
                np.maximum(acc[:, j], w, out=acc[:, j])
            else:
                acc[:, j] += w
            prev_dep[:, j] = dep
            upstream = dep
    return acc if statistic == "max" else acc / n_customers
