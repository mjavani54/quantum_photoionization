"""Sine discrete-variable representation (DVR) of a radial Hamiltonian on n qubits.

N = 2^n grid points r_j = j h, h = R / (N + 1), in a box of radius R; qubit basis state |j>
labels grid point j in binary. The kinetic energy is diagonal after the orthonormal sine
transform S (DST-I), which a quantum computer implements with a quantum Fourier transform on
n + 1 qubits; the potential, including the centrifugal term l(l + 1) / (2 r^2), is diagonal:

    H = S diag(k_m^2 / 2) S + diag(V(r_j) + l(l + 1) / (2 r_j^2)),   k_m = m pi / R.

A radial function f(r) is represented by the normalized amplitudes sqrt(h) f(r_j).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class SineDVR:
    """Radial Hamiltonian on a sine-DVR grid of 2**n_qubits points.

    Parameters
    ----------
    n_qubits : int
        Number of system qubits; the grid has N = 2**n_qubits points.
    radius : float
        Box radius R (bohr).
    potential : callable
        V(r) in hartree, vectorized over r (bohr). The centrifugal term is added here.
    l : int
        Orbital angular momentum of the photoelectron (1 for s -> p).

    Attributes
    ----------
    N, h : int, float
        Number of points and grid spacing.
    r : ndarray
        Grid points (bohr).
    k : ndarray
        Sine-basis wave numbers m pi / R.
    S : ndarray
        Orthonormal DST-I matrix (symmetric and its own inverse).
    v_diag : ndarray
        Potential plus centrifugal term on the grid.
    H : ndarray
        Dense Hamiltonian matrix.
    """

    n_qubits: int
    radius: float
    potential: Callable[[np.ndarray], np.ndarray]
    l: int = 1
    N: int = field(init=False)
    h: float = field(init=False)
    r: np.ndarray = field(init=False, repr=False)
    k: np.ndarray = field(init=False, repr=False)
    S: np.ndarray = field(init=False, repr=False)
    v_diag: np.ndarray = field(init=False, repr=False)
    H: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        """Build the grid, the sine transform and the Hamiltonian."""
        self.N = 2 ** self.n_qubits
        self.h = self.radius / (self.N + 1)
        idx = np.arange(1, self.N + 1)
        self.r = self.h * idx
        self.k = np.pi * idx / self.radius
        self.S = np.sqrt(2.0 / (self.N + 1)) * np.sin(np.outer(idx, idx) * np.pi / (self.N + 1))
        self.v_diag = np.asarray(self.potential(self.r), float) + self.l * (self.l + 1) / (2.0 * self.r**2)
        self.H = self.S @ np.diag(0.5 * self.k**2) @ self.S + np.diag(self.v_diag)

    def sample(self, r_fine, f_fine):
        """Grid amplitudes sqrt(h) f(r_j) of a radial function given on a fine grid.

        Parameters
        ----------
        r_fine, f_fine : array_like
            The function on any increasing radial grid; it is taken as zero beyond r_fine[-1].

        Returns
        -------
        ndarray
            Amplitudes on the DVR grid (unnormalized: their squared norm approximates the
            integral of f^2).
        """
        return np.sqrt(self.h) * np.interp(self.r, r_fine, f_fine, right=0.0)

    def dipole_state(self, r_fine, u_fine, field_fine=None):
        """Grid amplitudes of D(r) u(r), the dipole-excited initial orbital.

        Parameters
        ----------
        r_fine, u_fine : array_like
            Radial orbital u = r R_1s on a fine grid.
        field_fine : array_like, optional
            Radial part of the perturbation on the same grid (default: r, the bare dipole).
            May be complex (a TDLDA screened field).

        Returns
        -------
        ndarray
            Unnormalized amplitudes; ||.||^2 is the norm2 used by the broadening functions.
        """
        uj = np.interp(self.r, r_fine, u_fine, right=0.0)
        if field_fine is None:
            fj = self.r
        else:
            field_fine = np.asarray(field_fine)
            fj = (np.interp(self.r, r_fine, field_fine.real, right=0.0)
                  + 1j * np.interp(self.r, r_fine, np.imag(field_fine), right=0.0))
            if not np.iscomplexobj(field_fine):
                fj = fj.real
        return np.sqrt(self.h) * fj * uj

    def eigen(self):
        """Exact eigenvalues and eigenvectors of the grid Hamiltonian.

        Returns
        -------
        energies : ndarray
        vectors : ndarray
            Columns are eigenvectors.
        """
        return np.linalg.eigh(self.H)

    def exact_lines(self, state):
        """Exact line energies and weights of a state on this grid (the target of every route).

        Parameters
        ----------
        state : array_like
            Grid amplitudes; normalized internally.

        Returns
        -------
        energies : ndarray
            Eigenvalues (hartree).
        weights : ndarray
            |<n|b>|^2 for the normalized state |b>.
        """
        b = np.asarray(state) / np.linalg.norm(state)
        e, U = self.eigen()
        return e, np.abs(U.T @ b) ** 2

    def pauli_operator(self, atol=1e-12):
        """Qiskit SparsePauliOp of the Hamiltonian (binary encoding of grid points).

        Parameters
        ----------
        atol : float
            Pauli terms with smaller coefficients are dropped.

        Returns
        -------
        qiskit.quantum_info.SparsePauliOp
        """
        from qiskit.quantum_info import SparsePauliOp
        return SparsePauliOp.from_operator(self.H, atol=atol).simplify(atol=atol)
