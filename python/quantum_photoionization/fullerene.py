"""Classical LDA/TDLDA model of H and H@C60, from the atoms_at_fullerene package.

Everything the quantum routes need from the classical side lives here: self-consistent ground
states, the H 1s orbital and its potential, exact continuum cross sections, broadened
references, and the TDLDA screened field V_scf(r, omega).

This module imports atoms_at_fullerene (https://github.com/mjavani54/atoms_at_fullerene) and
uses its internal photoionization solver ``atoms_at_fullerene.photo._Photo`` for continuum waves
and the TDLDA response. The rest of the package does not need atoms_at_fullerene.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

from .constants import AU_TO_MB, C_LIGHT, DIPOLE_PREFACTOR, HARTREE_EV
from .broadening import lorentzian
from .dvr import SineDVR

C60_INPUT = Path(__file__).resolve().parent / "data" / "C60_ground.inp"
"""Ground-state input of the empty C60 cage (jellium shell, 240 electrons), as in atoms_at_fullerene."""


def merge_orbitals(atom, cage):
    """Orbital list of A@C60 from the free atom's and the empty cage's orbitals.

    Within each l, the node number is the rank in energy among atomic and cage levels;
    full subshells get occupation -1.

    Parameters
    ----------
    atom, cage : atoms_at_fullerene.GroundState

    Returns
    -------
    list of (l, nodes, occupation)
    """
    levels = [(o.l, o.energy, o.occ) for o in atom.orbitals + cage.orbitals]
    out = []
    for l in sorted({x[0] for x in levels}):
        same = sorted((x for x in levels if x[0] == l), key=lambda x: x[1])
        out += [(l, k, -1 if occ == 2 * (2 * l + 1) else int(occ)) for k, (_, _, occ) in enumerate(same)]
    return out


def h_and_h_at_c60(workdir="runs", c60_input=None, backend="python", verbose=False):
    """Self-consistent LDA+SIC ground states of free H, empty C60 and H@C60.

    Parameters
    ----------
    workdir : path
        Parent folder for the three runs (H, C60, H_C60).
    c60_input : path, optional
        C60 ground-state input (default: the copy shipped with this package).
    backend : {"python", "fortran"}
        atoms_at_fullerene backend.
    verbose : bool
        Print the SCF logs.

    Returns
    -------
    dict
        {"H": GroundState, "C60": GroundState, "H@C60": GroundState}
    """
    from atoms_at_fullerene import read_ground_input, run_ground_state
    inp = read_ground_input(str(c60_input or C60_INPUT))
    wd = Path(workdir)
    gs_h = run_ground_state(replace(inp, z=0.0, zat=1.0, orbitals=[(0, 0, 1)]), backend=backend,
                            workdir=wd / "H", verbose=verbose)
    gs_c = run_ground_state(inp, backend=backend, workdir=wd / "C60", verbose=verbose)
    gs_hc = run_ground_state(replace(inp, zat=1.0, orbitals=merge_orbitals(gs_h, gs_c)), backend=backend,
                             workdir=wd / "H_C60", verbose=verbose)
    return {"H": gs_h, "C60": gs_c, "H@C60": gs_hc}


class OneElectronSystem:
    """The H 1s electron and its p continuum in a self-consistent potential.

    Parameters
    ----------
    ground : atoms_at_fullerene.GroundState
        Free H or H@C60.
    n_photo : int
        Radial points of the photoionization solver's coarse grid.
    nx : int
        Grid coarsening factor of the photoionization solver.

    Attributes
    ----------
    index : int
        Orbital index of H 1s (the singly occupied s level).
    r, dr : ndarray, float
        Fine radial grid.
    u : ndarray
        H 1s radial orbital u = r R_1s.
    e1, occ : float
        H 1s energy (hartree) and occupation.
    """

    def __init__(self, ground, n_photo=1000, nx=30):
        """Locate H 1s and set up the continuum solver."""
        from atoms_at_fullerene import PhotoInput
        from atoms_at_fullerene.photo import _Photo
        self.ground = ground
        self.index = [i for i, o in enumerate(ground.orbitals) if o.l == 0 and o.occ == 1][0]
        o = ground.orbitals[self.index]
        self.r, self.dr = ground.r, ground.dr
        self.u, self.e1, self.occ, self.v = o.u, o.energy, o.occ, o.v
        self._n_photo, self._nx = n_photo, nx
        self._photo = _Photo(ground, PhotoInput(lib=0, n=n_photo, nx=nx, exmin=12.0, nen=1, dex=0.1))

    # ------------------------------------------------------------ potential and grids
    def potential(self, rr):
        """Orbital potential of H 1s at any r (Coulomb tail -Z_net / r beyond the grid).

        Parameters
        ----------
        rr : array_like
            Radii (bohr).

        Returns
        -------
        ndarray
            Hartree.
        """
        rr = np.asarray(rr, float)
        return np.where(rr <= self.r[-1], np.interp(rr, self.r, self.v), -self.ground.chtot / rr)

    def dvr(self, n_qubits, radius):
        """p-wave sine-DVR grid in this potential.

        Parameters
        ----------
        n_qubits : int
        radius : float
            Box radius (bohr).

        Returns
        -------
        SineDVR
        """
        return SineDVR(n_qubits, radius, self.potential, l=1)

    # ------------------------------------------------------------ exact references
    def exact_cross_section(self, photon_ev, u=None, e1=None, field=None):
        """Exact-continuum 1s -> p cross section (bohr^2), unbroadened.

        Parameters
        ----------
        photon_ev : array_like
            Photon energies (eV).
        u : ndarray, optional
            Bound radial function on the fine grid (default: the SCF 1s orbital), e.g. a VQE state.
        e1 : float, optional
            Its energy (default: the SCF 1s energy).
        field : ndarray, optional
            Radial perturbation on the fine grid (default: r).

        Returns
        -------
        ndarray
        """
        p = self._photo
        u = self.u if u is None else u
        e1 = self.e1 if e1 is None else e1
        F = self.r if field is None else field
        out = np.zeros(len(np.atleast_1d(photon_ev)))
        for j, w in enumerate(np.atleast_1d(photon_ev)):
            e = w / HARTREE_EV + e1
            if e <= 0:
                continue
            fcon, _ = p.continuum(e, 1, p.vtot[self.index])
            out[j] = 8 * np.pi * (w / HARTREE_EV) * self.occ * np.trapezoid(fcon[1:] * F * u, self.r) ** 2 / (
                math.sqrt(2 * e) * 3 * C_LIGHT)
        return out

    def broadened_reference(self, photon_ev, fwhm=0.5, box_step=0.01, box_points=40000):
        """Exact photoabsorption broadened by a Lorentzian (Mb): continuum plus bound 1s -> np lines.

        Parameters
        ----------
        photon_ev : array_like
            Photon energies (eV).
        fwhm : float
            Lorentzian FWHM (eV).
        box_step, box_points : float, int
            Fine finite-difference box for the bound p levels (default 400 bohr).

        Returns
        -------
        ndarray
        """
        photon_ev = np.atleast_1d(np.asarray(photon_ev, float))
        thr = -self.e1 * HARTREE_EV
        wc = thr + np.concatenate([np.geomspace(1e-3, 2.0, 120), np.arange(2.02, 100, 0.02), np.arange(100, 600, 0.5)])
        sc = self.exact_cross_section(wc)
        hb = box_step
        rb = hb * np.arange(1, box_points + 1)
        V = self.potential(rb)
        off = -0.5 / hb**2 * np.ones(len(rb) - 1)
        e_s, v_s = eigh_tridiagonal(1 / hb**2 + V, off, select="i", select_range=(0, 3))
        k1 = int(np.argmin(np.abs(e_s - self.e1)))
        e_p, v_p = eigh_tridiagonal(1 / hb**2 + V + 1 / rb**2, off, select="v", select_range=(-1.0, 0.0))
        dip = (v_p / np.sqrt(hb)).T @ (rb * v_s[:, k1] / np.sqrt(hb)) * hb
        wn = (e_p - e_s[k1]) * HARTREE_EV
        keep = wn > 0
        al = DIPOLE_PREFACTOR * self.occ * dip[keep] ** 2
        cont = np.array([np.trapezoid(sc / wc * lorentzian(w - wc, fwhm), wc) for w in photon_ev])
        lines = np.array([np.sum(al * lorentzian(w - wn[keep], fwhm)) for w in photon_ev])
        return photon_ev * (cont + lines) * AU_TO_MB

    # ------------------------------------------------------------ TDLDA
    def tdlda_field(self, photon_ev):
        """TDLDA screened dipole field V_scf(r, omega) on the photoionization solver's grid.

        Parameters
        ----------
        photon_ev : array_like
            Photon energies (eV). Each energy costs one TDLDA response solve (~1.5 s).

        Returns
        -------
        r2 : ndarray
            Coarse radial grid (bohr).
        field : ndarray, shape (n_energies, len(r2))
            Complex V_scf.
        """
        from atoms_at_fullerene import PhotoInput
        from atoms_at_fullerene.photo import _Photo
        photon_ev = np.atleast_1d(np.asarray(photon_ev, float))
        pt = _Photo(self.ground, PhotoInput(lib=1, n=self._n_photo, nx=self._nx, exmin=float(photon_ev[0]),
                                            nen=len(photon_ev), dex=0.1))
        pt.residual()
        r2 = pt.dr2 * np.arange(1, pt.n + 1)
        field = np.array([pt.response(w / HARTREE_EV)[1:] for w in photon_ev])
        self._tdlda = pt
        return r2, field

    def tdlda_cross_section(self, photon_ev, field):
        """Classical TDLDA H 1s cross section (Mb) from a field returned by :meth:`tdlda_field`.

        Parameters
        ----------
        photon_ev : array_like
        field : ndarray

        Returns
        -------
        ndarray
        """
        pt = self._tdlda
        return np.array([pt.channels(w / HARTREE_EV, np.concatenate([[0], field[j]]))[0][self.index]
                         for j, w in enumerate(np.atleast_1d(photon_ev))]) * AU_TO_MB
