"""quantum_photoionization: photoionization cross sections with (simulated) quantum algorithms.

One photoelectron, H 1s -> eps p, in the self-consistent LDA potential of free H or H@C60
(from atoms_at_fullerene), with the continuum on a sine-DVR grid of n qubits.

Routes
------
1   VQE bound state + exact continuum           :func:`routes.route1_vqe`
2a  time-domain dipole autocorrelation           :func:`routes.route2a_time_domain`
2b  unitary Krylov diagonalization               :func:`routes.route2b_krylov`
2c  variational linear response                  :func:`response.response_scan`
--  C60 plasmon through the TDLDA cage field     :func:`cage_field.cage_field_cross_section`
3   qEOM on a correlated ground state (toy)      :class:`toy.PlasmonToyModel`

Quick start (free H, 7 qubits, route 2a)::

    import numpy as np
    from quantum_photoionization import SineDVR, route2a_time_domain, exact_grid_cross_section

    r = np.linspace(1e-3, 30, 30000); u = 2 * r * np.exp(-r)          # exact H 1s
    grid = SineDVR(7, 30.0, lambda x: -1 / x)
    b = grid.dipole_state(r, u)
    w = np.arange(14, 60, 0.5)
    quantum = route2a_time_domain(grid, b, -0.5, w, t_max=2400)["sigma_mb"]
    exact = exact_grid_cross_section(grid, b, -0.5, w)

All quantum algorithms are simulated with exact statevectors, plus binomial shot noise on
request. No quantum hardware is used.
"""

from .broadening import (broaden_lines_directly, continuum_cross_section, cumulative_density,
                         lines_to_cross_section, lorentzian)
from .cage_field import cage_field_cross_section, compress_states, exact_cage_field_cross_section
from .constants import AU_TO_MB, C_LIGHT, HARTREE_EV
from .dvr import SineDVR
from .evolution import autocorrelation, correlation_matrices
from .noise import hadamard_sample, shot_floor
from .response import response_scan, variational_response
from .routes import (endohedral_basis, exact_grid_cross_section, gaussian_basis, lowest_states,
                     route1_vqe, route2a_time_domain, route2b_krylov)
from .spectral import krylov_ritz, lines_from_autocorrelation, matrix_line_weights, remove_ghost_lines
from .toy import PlasmonToyModel, fit_plasmon_mode, lanczos_pseudostates
from .vqe import measurement_groups, sampled_energy, spsa, vqd

__version__ = "0.1.0"

__all__ = [
    "SineDVR", "autocorrelation", "correlation_matrices",
    "lorentzian", "cumulative_density", "continuum_cross_section", "lines_to_cross_section",
    "broaden_lines_directly",
    "lines_from_autocorrelation", "remove_ghost_lines", "krylov_ritz", "matrix_line_weights",
    "hadamard_sample", "shot_floor",
    "vqd", "spsa", "measurement_groups", "sampled_energy",
    "route1_vqe", "route2a_time_domain", "route2b_krylov", "exact_grid_cross_section",
    "gaussian_basis", "endohedral_basis", "lowest_states",
    "variational_response", "response_scan",
    "compress_states", "cage_field_cross_section", "exact_cage_field_cross_section",
    "PlasmonToyModel", "fit_plasmon_mode", "lanczos_pseudostates",
    "HARTREE_EV", "AU_TO_MB", "C_LIGHT",
]
