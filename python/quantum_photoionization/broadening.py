"""From discrete box lines to a broadened photoionization cross section.

A box (or any finite basis) turns the photoelectron continuum into discrete lines. On a few
qubits the lines are farther apart than any useful broadening width, so a Lorentzian applied
directly to the lines gives a comb, not the continuum. The functions here first convert the
lines into a continuous oscillator-strength density, in the spirit of Stieltjes imaging:

1. the cumulative strength F(E) = sum of line weights with E_n <= E is placed at the
   midpoints between consecutive positive-energy lines;
2. a monotone piecewise-cubic (PCHIP) interpolant of F is differentiated to give dF/dE;
3. only this density is broadened. Lines below threshold (bound 1s -> np) are broadened as lines.

All energies of lines are photoelectron energies in hartree; photon energies are in eV.
Weights are squared overlaps w_n = |<n|b>|^2 of the normalized radial dipole state
|b> = r P_1s / ||r P_1s||; the factor norm2 = ||r P_1s||^2 restores the dipole matrix elements.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from .constants import AU_TO_MB, DIPOLE_PREFACTOR, HARTREE_EV


def lorentzian(x, fwhm):
    """Area-normalized Lorentzian.

    Parameters
    ----------
    x : array_like
        Distance from the line centre (same unit as ``fwhm``).
    fwhm : float
        Full width at half maximum.

    Returns
    -------
    ndarray
        g / pi / (x^2 + g^2) with g = fwhm / 2.
    """
    g = 0.5 * fwhm
    return g / np.pi / (np.asarray(x) ** 2 + g * g)


def cumulative_density(energies, weights):
    """Continuous strength density from discrete positive-energy lines (monotone cumulative fit).

    Parameters
    ----------
    energies : array_like
        Line energies (hartree). Only lines with energy > 0 are used.
    weights : array_like
        Line weights (any unit; the density has that unit per hartree).

    Returns
    -------
    density : callable
        dF/dE as a function of energy (hartree); valid on [0, e_max].
    e_max : float
        Upper end of the fitted range (half a spacing beyond the last line).

    Raises
    ------
    ValueError
        If fewer than two lines lie above threshold.
    """
    energies = np.asarray(energies, float)
    weights = np.asarray(weights, float)
    order = np.argsort(energies)
    energies, weights = energies[order], weights[order]
    pos = energies > 0
    ep, wp = energies[pos], weights[pos]
    if len(ep) < 2:
        raise ValueError("need at least two lines above threshold")
    mid = np.concatenate([[0.0], 0.5 * (ep[1:] + ep[:-1]), [ep[-1] + 0.5 * (ep[-1] - ep[-2])]])
    fit = PchipInterpolator(mid, np.concatenate([[0.0], np.cumsum(wp)]))
    return fit.derivative(), float(mid[-1])


def continuum_cross_section(energies, weights, norm2, e1, photon_ev, occ=1.0):
    """Unbroadened continuum cross section from box lines (atomic units of area).

    Parameters
    ----------
    energies, weights : array_like
        Box lines: photoelectron energies (hartree) and squared overlaps with the normalized
        dipole state.
    norm2 : float
        ||r P_1s||^2 on the grid (restores the dipole matrix elements).
    e1 : float
        Energy of the initial (1s) orbital (hartree).
    photon_ev : array_like
        Photon energies (eV).
    occ : float
        Occupation of the initial orbital.

    Returns
    -------
    ndarray
        sigma(omega) in bohr^2; zero below threshold and beyond the last line.
    """
    photon_ev = np.atleast_1d(np.asarray(photon_ev, float))
    density, e_max = cumulative_density(energies, np.asarray(weights, float) * norm2)
    eps = e1 + photon_ev / HARTREE_EV
    ok = (eps > 0) & (eps < e_max)
    out = np.zeros_like(photon_ev)
    out[ok] = DIPOLE_PREFACTOR * occ * (photon_ev[ok] / HARTREE_EV) * np.maximum(density(eps[ok]), 0.0)
    return out


def lines_to_cross_section(energies, weights, norm2, e1, photon_ev, fwhm=0.5, occ=1.0,
                           max_photon_ev=300.0, step_ev=0.05):
    """Broadened photoabsorption cross section (Mb) from box lines, continuum converted first.

    Lines above threshold are converted to a density (:func:`cumulative_density`) and
    broadened as a continuum; lines below threshold (bound 1s -> np transitions) are broadened
    as lines. The result is omega * integral of (sigma / omega') L(omega - omega') d omega',
    the convention used for the exact references.

    Parameters
    ----------
    energies, weights : array_like
        Box lines (hartree; squared overlaps with the normalized dipole state).
    norm2 : float
        ||r P_1s||^2 on the grid.
    e1 : float
        Initial orbital energy (hartree).
    photon_ev : array_like
        Photon energies at which to evaluate (eV).
    fwhm : float
        Lorentzian full width at half maximum (eV).
    occ : float
        Occupation of the initial orbital.
    max_photon_ev : float
        Upper end of the continuum integration (eV).
    step_ev : float
        Integration step for the broadening (eV).

    Returns
    -------
    ndarray
        Cross section in Mb at ``photon_ev``.
    """
    photon_ev = np.atleast_1d(np.asarray(photon_ev, float))
    energies = np.asarray(energies, float)
    wn = np.asarray(weights, float) * norm2
    density, e_max = cumulative_density(energies, wn)
    eg = np.arange(1e-4, e_max, 1e-4)
    wg = (eg - e1) * HARTREE_EV
    sg = DIPOLE_PREFACTOR * occ * (wg / HARTREE_EV) * np.maximum(density(eg), 0.0)
    wu = np.arange(wg[0], min(wg[-1], max_photon_ev), step_ev)
    su = np.interp(wu, wg, sg)
    om = (energies - e1) * HARTREE_EV
    bound = (energies <= 0) & (om > 0)
    cont = np.array([np.trapezoid(su / wu * lorentzian(w - wu, fwhm), wu) for w in photon_ev])
    lines = np.array([np.sum(DIPOLE_PREFACTOR * occ * wn[bound] * lorentzian(w - om[bound], fwhm))
                      for w in photon_ev])
    return photon_ev * (cont + lines) * AU_TO_MB


def broaden_lines_directly(energies, weights, norm2, e1, photon_ev, fwhm=0.5, occ=1.0):
    """Naive broadening: every box line, bound or not, gets a Lorentzian (Mb).

    Provided for comparison only: on a few qubits this misses the continuum by tens of
    percent, because the level spacing exceeds the width.

    Parameters
    ----------
    energies, weights, norm2, e1, photon_ev, fwhm, occ
        As in :func:`lines_to_cross_section`.

    Returns
    -------
    ndarray
        Cross section in Mb.
    """
    photon_ev = np.atleast_1d(np.asarray(photon_ev, float))
    om = (np.asarray(energies, float) - e1) * HARTREE_EV
    wn = np.asarray(weights, float) * norm2
    keep = om > 0
    return photon_ev * np.array([np.sum(DIPOLE_PREFACTOR * occ * wn[keep] * lorentzian(w - om[keep], fwhm))
                                 for w in photon_ev]) * AU_TO_MB
