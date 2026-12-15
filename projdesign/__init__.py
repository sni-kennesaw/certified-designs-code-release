"""projdesign -- certified optimal designs for randomized projection estimators.

Code accompanying the manuscript
    "Certified Optimal Designs for Randomized Projection Estimators".

Layout, in the order the manuscript uses it:

``framework``  the general result -- unbiasedness, the variance identity and the
               harmonic-transfer theorem for an *arbitrary* integrand, plus the
               certificate for an arbitrary positive-definite kernel
``core``       the energy-distance instance: kappa_p, the kernel Phi, Vmax/Vmin
``certify``    Gegenbauer coefficients of Phi and the Delsarte--Yudin bound
``designs``    constructions: equispaced, orthonormal, simplex, tight frames,
               i.i.d., and Riemannian energy minimisation
``library``    build, certify, store and query the shipped design library
``sliced``     sliced Wasserstein: estimators, Gaussian closed forms, the
               quadratic translation kernel
``estimators`` O(m log m) univariate primitives for the energy statistic
``testing``    permutation two-sample tests, exact and projected
``queueing``   tandem queue simulator for the model-validation study
"""

from .core import (
    C_minimax,
    C_unbiased,
    Phi,
    Phi_prime,
    V_max_exact,
    V_max_sdp_bound,
    V_max_V_min,
    V_min_exact,
    design_energy,
    kappa,
    randomized_variance,
    randomized_variance_iid,
    rho,
    variance_reduction_factor,
    worst_case_relative_error,
)
from .certify import (
    certify_design,
    efficiency_limit,
    energy_from_harmonics,
    etf_certificate,
    funk_hecke_lambda,
    gegenbauer,
    harmonic_dim,
    harmonic_moments,
    hermite_certificate,
    lp_certificate,
    min_energy_orthonormal,
    orthonormal_certificate,
    phi_coefficient,
    phi_taylor_coefficient,
    variance_from_energy,
    welch_bound,
)
from .designs import (
    energy_minimising,
    equispaced_2d,
    iid_uniform,
    make_design,
    orthonormal,
    repeated_orthonormal,
    rho_2d_closed_form,
    simplex_frame,
    simplex_rho_closed_form,
)
from .estimators import (
    dcov2_exact,
    dcov2_projected,
    energy_distance_1d,
    energy_distance_exact,
    energy_distance_projected,
    energy_distance_randomised,
    random_rotation,
)
from .framework import (
    SphericalKernel,
    centred_kernel,
    certify_kernel,
    design_energy_general,
    energy_kernel,
    exactness_degree,
    kernel_coefficients,
    kernel_envelope,
    kernel_from_integrand,
    polynomial_certificate,
    simulate_variance,
    variance_centred,
    variance_general,
    variance_iid_general,
)
from .library import build_entry, load, manifest, recommend, write_library
from .queueing import tandem_shifts, tandem_sojourns, utilisation
from .sliced import (
    sliced_wasserstein,
    sliced_wasserstein_randomised,
    sw2_gaussian_integrand,
    sw2_iid_relative_rmse,
    sw2_translation_kernel,
    sw2_translation_target,
    wasserstein_1d,
)
from .testing import permutation_test, rejection_rate

__version__ = "0.2.0"
