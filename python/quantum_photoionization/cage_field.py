"""The C60 plasmon through the classical TDLDA cage field, with quantum one-electron dynamics.

With the TDLDA screened field V_scf(r, omega), the initial state |b(omega)> = V_scf(omega) P_1s
depends on the photon energy. The states at all energies are compressed by a singular-value
decomposition into K principal states |u_k>, |b(omega)> ~ sum_k c_k(omega) |u_k>. A quantum
computer measures the K^2 correlation functions W_kl(t) = <u_k|U(t)|u_l> once; line weights at
every energy then follow classically: w_n(omega) = Re sum_kl c_k c_l^* conj(W_kl,n).
"""

from __future__ import annotations

import numpy as np

from .broadening import cumulative_density
from .constants import AU_TO_MB, DIPOLE_PREFACTOR, HARTREE_EV
from .evolution import correlation_matrices
from .spectral import lines_from_autocorrelation, matrix_line_weights, remove_ghost_lines


def compress_states(Phi, rank=8):
    """Principal states and coefficients of a set of energy-dependent initial states.

    Parameters
    ----------
    Phi : ndarray, shape (N, n_energies)
        Unnormalized grid states, one column per photon energy.
    rank : int
        Number of principal states kept.

    Returns
    -------
    U : ndarray, shape (N, rank)
        Orthonormal principal states.
    coeffs : ndarray, shape (n_energies, rank)
        Phi[:, j] ~ U @ coeffs[j].
    truncation : float
        Relative Frobenius error of the rank-``rank`` approximation.
    """
    U, s, Vh = np.linalg.svd(Phi, full_matrices=False)
    coeffs = (np.diag(s[:rank]) @ Vh[:rank]).T
    truncation = float(np.sqrt(np.sum(s[rank:] ** 2) / np.sum(s**2)))
    return U[:, :rank], coeffs, truncation


def cage_field_cross_section(dvr, Phi, photon_ev, e1, occ=1.0, rank=8, dt=0.02, t_max=2400.0,
                             fit_stride=4, rel=1e-3, near=0.008, ratio=10.0):
    """Unbroadened H 1s cross section with the TDLDA cage field, from quantum time evolution.

    Parameters
    ----------
    dvr : SineDVR
        Grid Hamiltonian of the photoelectron.
    Phi : ndarray, shape (N, n_energies)
        V_scf(r_j, omega) P_1s(r_j) sqrt(h) on the grid, one column per photon energy
        (:meth:`SineDVR.dipole_state` with ``field_fine``).
    photon_ev : array_like
        The photon energies of the columns (eV).
    e1 : float
        Initial orbital energy (hartree).
    occ : float
        Occupation of the initial orbital.
    rank : int
        Number of principal states.
    dt, t_max : float
        Split-operator step and longest time.
    fit_stride : int
        Time stride for the least-squares fit of the K^2 functions.
    rel : float
        Peak threshold for line finding (on the trace of W).
    near, ratio : float
        Ghost-line criterion (:func:`spectral.remove_ghost_lines`). t_max must resolve the
        level spacing of the grid well, or window side lobes survive as spurious lines.

    Returns
    -------
    dict
        sigma_mb (cross section in Mb at photon_ev), energies (line energies), truncation
        (SVD error), n_correlation_functions.
    """
    photon_ev = np.asarray(photon_ev, float)
    U, ck, trunc = compress_states(Phi, rank)
    G = correlation_matrices(dvr, U, dt, int(round(t_max / dt)))
    trace = np.einsum("tkk->t", G) / rank
    E, wtr = lines_from_autocorrelation(trace, dt, emin=-1.0, emax=3.2, rel=rel)
    E, _ = remove_ghost_lines(trace, dt, E, wtr, near=near, ratio=ratio)
    Wn = matrix_line_weights(G, dt, E, stride=fit_stride)
    sig = np.zeros(len(photon_ev))
    for j, w in enumerate(photon_ev):
        wn = np.maximum(np.real(np.einsum("k,l,nkl->n", ck[j], ck[j].conj(), Wn.conj())), 0.0)
        density, e_max = cumulative_density(E, wn)
        eps = e1 + w / HARTREE_EV
        if 0 < eps < e_max:
            sig[j] = DIPOLE_PREFACTOR * occ * (w / HARTREE_EV) * max(float(density(eps)), 0.0) * AU_TO_MB
    return dict(sigma_mb=sig, energies=E, truncation=trunc, n_correlation_functions=rank * rank)


def exact_cage_field_cross_section(dvr, Phi, photon_ev, e1, occ=1.0):
    """Same quantity from exact diagonalization on the grid (the target of the quantum route).

    Parameters
    ----------
    dvr, Phi, photon_ev, e1, occ
        As in :func:`cage_field_cross_section`.

    Returns
    -------
    ndarray
        Cross section in Mb.
    """
    e, V = dvr.eigen()
    out = np.zeros(len(photon_ev))
    for j, w in enumerate(np.asarray(photon_ev, float)):
        wn = np.abs(V.T @ Phi[:, j]) ** 2
        density, e_max = cumulative_density(e, wn)
        eps = e1 + w / HARTREE_EV
        if 0 < eps < e_max:
            out[j] = DIPOLE_PREFACTOR * occ * (w / HARTREE_EV) * max(float(density(eps)), 0.0) * AU_TO_MB
    return out
