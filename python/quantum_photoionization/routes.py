"""High-level drivers of the quantum routes, each returning lines and cross sections.

Route 1   VQE bound state + exact continuum             (:func:`route1_vqe`)
Route 2a  time-domain dipole autocorrelation            (:func:`route2a_time_domain`)
Route 2b  unitary Krylov diagonalization                (:func:`route2b_krylov`)
Route 2c  variational linear response                   (:mod:`quantum_photoionization.response`)
Cage field  plasmon through the TDLDA field             (:mod:`quantum_photoionization.cage_field`)
Route 3   qEOM on a correlated VQE ground state (toy)   (:mod:`quantum_photoionization.toy`)
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh_tridiagonal

from .broadening import lines_to_cross_section
from .evolution import autocorrelation
from .noise import hadamard_sample, shot_floor
from .spectral import krylov_ritz, lines_from_autocorrelation, remove_ghost_lines
from .vqe import ansatz_state, basis_hamiltonian, gate_list, vqd


# ---------------------------------------------------------------- route 1
def lowest_states(V, l, k, r, dr):
    """k lowest finite-difference eigenstates of -1/2 d^2/dr^2 + V + l(l+1)/(2r^2).

    Parameters
    ----------
    V : ndarray
        Potential on the uniform grid r (hartree).
    l, k : int
        Angular momentum and number of states.
    r : ndarray
    dr : float

    Returns
    -------
    energies : ndarray
    states : ndarray, shape (k, len(r))
        Normalized radial functions.
    """
    diag = 1 / dr**2 + V + l * (l + 1) / (2 * r * r)
    w, U = eigh_tridiagonal(diag, np.full(len(r) - 1, -0.5 / dr**2), select="i", select_range=(0, k - 1))
    return w, (U / np.sqrt(dr)).T


def gaussian_basis(r, n, amin=0.02, amax=2.0e3):
    """Even-tempered s functions r exp(-a r^2), a from amin to amax (free-H route-1 basis).

    Parameters
    ----------
    r : ndarray
    n : int
    amin, amax : float

    Returns
    -------
    ndarray, shape (n, len(r))
    """
    return np.array([r * np.exp(-a * r**2) for a in np.geomspace(amin, amax, n)])


def endohedral_basis(r, dr, v_cage, n):
    """n/2 free-H orbitals plus n/2 empty-cage orbitals (H@C60 route-1 basis).

    Parameters
    ----------
    r : ndarray
    dr : float
    v_cage : ndarray
        Potential of the empty C60 (e.g. its first orbital's potential).
    n : int

    Returns
    -------
    ndarray, shape (n, len(r))
    """
    return np.vstack([lowest_states(-1 / r, 0, n // 2, r, dr)[1], lowest_states(v_cage, 0, n // 2, r, dr)[1]])


def route1_vqe(system, basis, n_qubits, reps, block=None, starts=6, seed=1):
    """Route 1: VQE ground state in a small basis, mapped back to the radial grid.

    Parameters
    ----------
    system : fullerene.OneElectronSystem
        Provides the fine grid, the potential and the reference 1s orbital.
    basis : ndarray, shape (M, ngrid)
        Basis functions on the system's fine grid.
    n_qubits, reps : int
        Register and ansatz size.
    block : list of ndarray, optional
        Occupied cage s orbitals to push up (Pauli blocking).
    starts, seed : int
        VQE restarts and random seed.

    Returns
    -------
    dict
        energy (hartree), u (radial function, sign matched to the SCF 1s), theta, H (matrix),
        infidelity (1 - |<u|u_SCF>|^2 within the basis).
    """
    H, phi = basis_hamiltonian(basis, system.v, system.dr, n_qubits, block=block)
    (energy, theta), = vqd(H, n_qubits, reps, n_levels=1, starts=starts, seed=seed)
    gates, _ = gate_list(n_qubits, reps)
    psi = ansatz_state(theta, n_qubits, gates)[: phi.shape[0]]
    u = psi @ phi
    ovl = np.trapezoid(u * system.u, system.r)
    u *= np.sign(ovl)
    return dict(energy=energy, u=u, theta=theta, H=H, infidelity=float(1 - ovl**2))


# ---------------------------------------------------------------- routes 2a / 2b
def route2a_time_domain(dvr, state, e1, photon_ev, fwhm=0.5, occ=1.0, dt=0.02, t_max=2400.0,
                        sample_stride=2, shots=None, rng=None, rel=None, C=None):
    """Route 2a: lines from the dipole autocorrelation, converted and broadened.

    Parameters
    ----------
    dvr : SineDVR
    state : array_like
        Dipole state r P_1s on the grid (unnormalized; its norm sets the scale).
    e1 : float
        Initial orbital energy (hartree).
    photon_ev : array_like
        Output photon energies (eV).
    fwhm, occ : float
        Broadening (eV) and occupation.
    dt, t_max : float
        Split-operator step and total time.
    sample_stride : int
        Measure C(t) every ``sample_stride`` steps.
    shots : int, optional
        Shots per Hadamard test (None: exact C(t)).
    rng : numpy.random.Generator, optional
    rel : float, optional
        Peak threshold of the Fourier line search, relative to the strongest peak. Default:
        1e-4 for exact C(t), which keeps the weak lines up to ~80 eV; 1e-3 with shots,
        where the shot floor removes weaker lines anyway.
    C : ndarray, optional
        Precomputed exact C(t) at the sampling times (skips the evolution).

    Returns
    -------
    dict
        sigma_mb, energies, weights, C (exact samples), n_time_points.
    """
    norm2 = float(np.linalg.norm(state) ** 2)
    if C is None:
        C = autocorrelation(dvr, state, dt, int(round(t_max / dt)), stride=sample_stride)
    tau = dt * sample_stride
    Cm = C if shots is None else hadamard_sample(C, shots, rng)
    wmin = 1e-6 if shots is None else shot_floor(shots, len(C))
    if rel is None:
        rel = 1e-4 if shots is None else 1e-3
    E, w = lines_from_autocorrelation(Cm, tau, rel=rel)
    E, w = remove_ghost_lines(Cm, tau, E, w, wmin=wmin)
    sig = lines_to_cross_section(E, w, norm2, e1, photon_ev, fwhm=fwhm, occ=occ)
    return dict(sigma_mb=sig, energies=E, weights=w, C=C, n_time_points=len(C))


def route2b_krylov(dvr, state, e1, photon_ev, fwhm=0.5, occ=1.0, tau=0.2, K=300, dt=0.02,
                   shots=None, rng=None, C=None):
    """Route 2b: unitary Krylov diagonalization from C(t) at 2K + 2 points.

    Parameters
    ----------
    dvr : SineDVR
    state : array_like
        Dipole state on the grid (unnormalized).
    e1, photon_ev, fwhm, occ
        As in :func:`route2a_time_domain`.
    tau : float
        Krylov time step (a multiple of dt).
    K : int
        Krylov dimension.
    dt : float
        Split-operator step.
    shots : int, optional
        Shots per Hadamard test (None: exact).
    rng : numpy.random.Generator, optional
    C : ndarray, optional
        Precomputed exact C at t = 0, tau, ..., (2K+1) tau.

    Returns
    -------
    dict
        sigma_mb, energies, weights, longest_time.
    """
    norm2 = float(np.linalg.norm(state) ** 2)
    stride = int(round(tau / dt))
    if C is None:
        C = autocorrelation(dvr, state, dt, stride * (2 * K + 1), stride=stride)
    C = C[: 2 * K + 2]
    if shots is None:
        E, w = krylov_ritz(C, tau, K, threshold=1e-11)
        keep = (w > 1e-7) & (E > -1) & (E < 6)
    else:
        E, w = krylov_ritz(hadamard_sample(C, shots, rng), tau, K, threshold=2 / np.sqrt(shots))
        keep = (w > 1e-5) & (E > -1) & (E < 6)
    E, w = E[keep], w[keep]
    return dict(sigma_mb=lines_to_cross_section(E, w, norm2, e1, photon_ev, fwhm=fwhm, occ=occ),
                energies=E, weights=w, longest_time=2 * K * tau)


def exact_grid_cross_section(dvr, state, e1, photon_ev, fwhm=0.5, occ=1.0):
    """Exact diagonalization on the grid, converted and broadened: what every route aims at.

    Parameters
    ----------
    dvr, state, e1, photon_ev, fwhm, occ
        As in :func:`route2a_time_domain`.

    Returns
    -------
    ndarray
        Cross section (Mb).
    """
    E, w = dvr.exact_lines(state)
    return lines_to_cross_section(E, w, float(np.linalg.norm(state) ** 2), e1, photon_ev, fwhm=fwhm, occ=occ)
