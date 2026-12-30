"""Route 3: a few-qubit many-electron model of H coupled to one C60 plasmon mode.

Register: log2(n_h) qubits for H (1s plus n_h - 1 Lanczos pseudo-states of the p continuum)
and one qubit for a two-level plasmon mode of energy Omega and transition dipole D:

    H  = h_H (x) I + Omega n_c + kappa z_H (x) X,      kappa = D / R^3,
    mu = z_H (x) I + D I (x) X.

Excitation energies and dipole strengths come from the quantum equation-of-motion method
(qEOM, double commutators) on a given ground state; with the exact ground state qEOM is exact
in this operator space. The Tamm-Dancoff approximation (TDA) drops the de-excitation blocks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .constants import HARTREE_EV


def lanczos_pseudostates(H, v0, k):
    """Lanczos pseudo-states of H seeded by v0: energies and dipole couplings to the seed.

    Parameters
    ----------
    H : ndarray
        Real symmetric matrix (the p-wave grid Hamiltonian).
    v0 : ndarray
        Seed vector (the dipole state r P_1s, unnormalized).
    k : int
        Number of pseudo-states.

    Returns
    -------
    energies : ndarray
        Ritz values (hartree).
    couplings : ndarray
        <pseudo-state| r |1s> = ||v0|| times the first component of each Ritz vector.
    """
    n = len(v0)
    Vl = np.zeros((n, k))
    al = np.zeros(k)
    be = np.zeros(k - 1)
    v = v0 / np.linalg.norm(v0)
    Vl[:, 0] = v
    w = H @ v
    al[0] = v @ w
    w -= al[0] * v
    for j in range(1, k):
        be[j - 1] = np.linalg.norm(w)
        v = w / be[j - 1]
        v -= Vl[:, :j] @ (Vl[:, :j].T @ v)
        v /= np.linalg.norm(v)
        Vl[:, j] = v
        w = H @ v - be[j - 1] * Vl[:, j - 1]
        al[j] = v @ w
        w -= al[j] * v
    theta, Y = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1))
    return theta, np.linalg.norm(v0) * Y[0]


def fit_plasmon_mode(photon_ev, screening, radius=6.7, start=(0.3, 0.6, 0.1)):
    """Fit a single Lorentz oscillator to the TDLDA screening factor near the cage centre.

    The model is a(omega) = 1 - A / (Omega^2 - omega^2 - i g omega); the oscillator strength
    is F = A R^3 and the transition dipole D = sqrt(F / (2 Omega)).

    Parameters
    ----------
    photon_ev : array_like
        Photon energies (eV).
    screening : array_like
        Complex ratio V_scf / r near the centre (smooth it first, e.g. a median filter).
    radius : float
        Cage radius R (bohr).
    start : tuple
        Initial (A, Omega, g) in atomic units.

    Returns
    -------
    dict
        omega (hartree), strength F, dipole D, kappa = D / R^3 (hartree), params (A, Omega, g).
    """
    wa = np.asarray(photon_ev) / HARTREE_EV
    a = np.asarray(screening)
    model = lambda p: 1 - p[0] / (p[1] ** 2 - wa**2 - 1j * p[2] * wa)
    p = least_squares(lambda p: np.concatenate([(model(p) - a).real, (model(p) - a).imag]), list(start),
                      bounds=([0, 0.3, 0.001], [5, 0.9, 1])).x
    F = p[0] * radius**3
    D = np.sqrt(F / (2 * p[1]))
    return dict(omega=float(p[1]), strength=float(F), dipole=float(D), kappa=float(D / radius**3), params=p)


@dataclass
class PlasmonToyModel:
    """H 1s + pseudo-states coupled to one plasmon mode (a 2**m x 2 problem).

    Parameters
    ----------
    e1 : float
        H 1s energy (hartree).
    pseudo_energies, pseudo_couplings : ndarray
        From :func:`lanczos_pseudostates` (2**m - 1 of them).
    omega : float
        Plasmon energy (hartree).
    dipole : float
        Plasmon transition dipole D.
    kappa : float
        Coupling D / R^3 (hartree).
    """

    e1: float
    pseudo_energies: np.ndarray
    pseudo_couplings: np.ndarray
    omega: float
    dipole: float
    kappa: float

    def __post_init__(self):
        """Build H, mu and the excitation operators."""
        nh = len(self.pseudo_energies) + 1
        I2, IH = np.eye(2), np.eye(nh)
        zH = np.zeros((nh, nh))
        zH[0, 1:] = self.pseudo_couplings
        zH[1:, 0] = self.pseudo_couplings
        sp = np.array([[0.0, 0.0], [1.0, 0.0]])
        X = sp + sp.T
        self.n_h = nh
        self.H = (np.kron(np.diag(np.concatenate([[self.e1], self.pseudo_energies])), I2)
                  + self.omega * np.kron(IH, np.diag([0.0, 1.0])) + self.kappa * np.kron(zH, X))
        self.mu = np.kron(zH, I2) + self.dipole * np.kron(IH, X)
        self.excitations = ([np.kron(np.outer(IH[n], IH[0]), I2) for n in range(1, nh)]
                            + [np.kron(IH, sp)])
        self.reference = np.kron(IH[0], np.array([1.0, 0.0]))

    @property
    def n_qubits(self):
        """Total qubits: log2(n_h) + 1."""
        return int(np.log2(self.n_h)) + 1

    def exact_spectrum(self, n=None):
        """Exact excitation energies (eV) and dipole strengths |<k|mu|0>|^2.

        Parameters
        ----------
        n : int, optional
            Number of excited states (default: all).

        Returns
        -------
        ndarray, shape (n, 2)
        """
        e, U = np.linalg.eigh(self.H)
        n = len(e) - 1 if n is None else n
        return np.array([((e[i] - e[0]) * HARTREE_EV, abs(U[:, i] @ self.mu @ U[:, 0]) ** 2) for i in range(1, n + 1)])

    def ground_state(self):
        """Exact ground energy (hartree) and state."""
        e, U = np.linalg.eigh(self.H)
        return float(e[0]), U[:, 0]

    @staticmethod
    def _double_commutator(A, B, C):
        """[A, B, C] = ([[A, B], C] + [A, [B, C]]) / 2."""
        return 0.5 * ((A @ B - B @ A) @ C - C @ (A @ B - B @ A) + A @ (B @ C - C @ B) - (B @ C - C @ B) @ A)

    def qeom(self, psi, tda=False):
        """qEOM (or TDA) excitation energies (eV) and dipole strengths on a ground state psi.

        Parameters
        ----------
        psi : ndarray
            Ground-state vector (from VQE, the reference, or exact).
        tda : bool
            Tamm-Dancoff: keep only the excitation blocks (M, V).

        Returns
        -------
        ndarray, shape (n_states, 2)
            Rows (energy in eV, |<psi|[mu, O]|psi>|^2), sorted by energy.
        """
        psi = np.asarray(psi, complex)
        ops = self.excitations
        n = len(ops)
        ex = lambda O: np.vdot(psi, O @ psi)
        M, Q, V, W = (np.zeros((n, n), complex) for _ in range(4))
        for a, Ga in enumerate(ops):
            for b, Gb in enumerate(ops):
                M[a, b] = ex(self._double_commutator(Ga.conj().T, self.H, Gb))
                Q[a, b] = -ex(self._double_commutator(Ga.conj().T, self.H, Gb.conj().T))
                V[a, b] = ex(Ga.conj().T @ Gb - Gb @ Ga.conj().T)
                W[a, b] = -ex(Ga.conj().T @ Gb.conj().T - Gb.conj().T @ Ga.conj().T)
        out = []
        if tda:
            w, Z = np.linalg.eig(np.linalg.solve(V, M))
            for i in np.argsort(w.real):
                nr = np.real(np.vdot(Z[:, i], V @ Z[:, i]))
                if w[i].real <= 1e-6 or nr <= 0:
                    continue
                x = Z[:, i] / np.sqrt(nr)
                Od = sum(x[a] * ops[a] for a in range(n))
                out.append((w[i].real * HARTREE_EV, abs(np.vdot(psi, (self.mu @ Od - Od @ self.mu) @ psi)) ** 2))
            return np.array(out)
        L = np.block([[M, Q], [Q.conj(), M.conj()]])
        S = np.block([[V, W], [-W.conj(), -V.conj()]])
        w, Z = np.linalg.eig(np.linalg.solve(S, L))
        for i in np.argsort(w.real):
            nr = np.real(np.vdot(Z[:, i], S @ Z[:, i]))
            if w[i].real <= 1e-6 or nr <= 0:
                continue
            x, y = Z[:n, i] / np.sqrt(nr), Z[n:, i] / np.sqrt(nr)
            Od = sum(x[a] * ops[a] - y[a] * ops[a].conj().T for a in range(n))
            out.append((w[i].real * HARTREE_EV, abs(np.vdot(psi, (self.mu @ Od - Od @ self.mu) @ psi)) ** 2))
        return np.array(out)
