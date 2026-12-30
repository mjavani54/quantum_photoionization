"""Variational quantum eigensolver (VQE) and deflation (VQD), simulated with exact statevectors.

The ansatz is a numpy copy of Qiskit's RealAmplitudes (RY layers and a reverse-linear CNOT
ladder, Qiskit's little-endian qubit order), with exact adjoint gradients. A finite-shot
energy estimator samples qubit-wise-commuting Pauli groups, and SPSA minimizes noisy energies.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


# ---------------------------------------------------------------- ansatz
def gate_list(n_qubits, reps):
    """Gate sequence of RealAmplitudes(n_qubits, reps, entanglement="reverse_linear").

    Parameters
    ----------
    n_qubits, reps : int

    Returns
    -------
    gates : list of tuple
        ("ry", qubit, parameter index) or ("cx", control, target).
    n_params : int
    """
    gates, k = [], 0
    for rep in range(reps + 1):
        for q in range(n_qubits):
            gates.append(("ry", q, k))
            k += 1
        if rep < reps:
            for c in range(n_qubits - 2, -1, -1):
                gates.append(("cx", c, c + 1))
    return gates, k


def apply_gate(psi, gate, theta, n_qubits, deriv=False, inverse=False):
    """Apply one ansatz gate (or the derivative of an RY gate) to a real statevector.

    Parameters
    ----------
    psi : ndarray
        Statevector of length 2**n_qubits.
    gate : tuple
        From :func:`gate_list`.
    theta : ndarray
        Parameters.
    n_qubits : int
    deriv : bool
        For RY: apply d/dtheta of the gate instead.
    inverse : bool
        Apply the inverse gate.

    Returns
    -------
    ndarray
    """
    ps = psi.reshape((2,) * n_qubits)
    ax = lambda q: n_qubits - 1 - q
    if gate[0] == "ry":
        q, k = gate[1], gate[2]
        t = -theta[k] if inverse else theta[k]
        if deriv:
            t = t + np.pi
        c, s = np.cos(t / 2), np.sin(t / 2)
        a0, a1 = np.take(ps, 0, axis=ax(q)), np.take(ps, 1, axis=ax(q))
        out = np.stack([c * a0 - s * a1, s * a0 + c * a1], axis=ax(q))
        return (0.5 * out if deriv else out).reshape(-1)
    c, t = gate[1], gate[2]
    ps = ps.copy()
    idx = [slice(None)] * n_qubits
    idx[ax(c)] = 1
    tax = ax(t) - (1 if ax(t) > ax(c) else 0)
    ps[tuple(idx)] = np.flip(ps[tuple(idx)], axis=tax)
    return ps.reshape(-1)


def ansatz_state(theta, n_qubits, gates):
    """Statevector of the ansatz for parameters theta.

    Parameters
    ----------
    theta : ndarray
    n_qubits : int
    gates : list
        From :func:`gate_list`.

    Returns
    -------
    ndarray
        Real statevector.
    """
    psi = np.zeros(2**n_qubits)
    psi[0] = 1.0
    for g in gates:
        psi = apply_gate(psi, g, theta, n_qubits)
    return psi


def energy_and_gradient(theta, H, found, beta, n_qubits, gates):
    """VQD cost <psi|H|psi> + beta sum_f |<psi|f>|^2 and its exact (adjoint) gradient.

    Parameters
    ----------
    theta : ndarray
    H : ndarray
        Real symmetric matrix of size 2**n_qubits.
    found : list of ndarray
        Previously found states to deflate (empty for VQE).
    beta : float
        Deflation penalty.
    n_qubits : int
    gates : list

    Returns
    -------
    energy : float
    gradient : ndarray
    """
    psi = ansatz_state(theta, n_qubits, gates)
    lam = H @ psi + beta * sum((psi @ f) * f for f in found)
    E = psi @ H @ psi + beta * sum((psi @ f) ** 2 for f in found)
    grad, phi = np.zeros_like(theta), psi.copy()
    for g in reversed(gates):
        phi = apply_gate(phi, g, theta, n_qubits, inverse=True)
        if g[0] == "ry":
            grad[g[2]] = 2 * lam @ apply_gate(phi, g, theta, n_qubits, deriv=True)
        lam = apply_gate(lam, g, theta, n_qubits, inverse=True)
    return E, grad


def vqd(H, n_qubits, reps, n_levels=1, starts=6, beta=3.0, seed=1):
    """Lowest levels by VQE (first level) and variational quantum deflation (the rest).

    Parameters
    ----------
    H : ndarray
        Real symmetric 2**n_qubits matrix.
    n_qubits, reps : int
        Ansatz size.
    n_levels : int
        Number of levels.
    starts : int
        Random restarts per level (the best is kept).
    beta : float
        Deflation penalty (hartree); must exceed the level gaps of interest.
    seed : int

    Returns
    -------
    list of (energy, theta)
    """
    gates, npar = gate_list(n_qubits, reps)
    rng = np.random.default_rng(seed)
    found, out = [], []
    for _ in range(n_levels):
        best = None
        for _ in range(starts):
            res = minimize(energy_and_gradient, rng.uniform(-np.pi, np.pi, npar),
                           args=(H, found, beta, n_qubits, gates), jac=True, method="L-BFGS-B",
                           options=dict(maxiter=5000, ftol=1e-16, gtol=1e-11))
            if best is None or res.fun < best.fun:
                best = res
        psi = ansatz_state(best.x, n_qubits, gates)
        found.append(psi)
        out.append((float(psi @ H @ psi), best.x))
    return out


# ---------------------------------------------------------------- finite-shot energies
def measurement_groups(op):
    """Qubit-wise-commuting groups of a SparsePauliOp, with one measurement basis per group.

    Parameters
    ----------
    op : qiskit.quantum_info.SparsePauliOp

    Returns
    -------
    list of (basis, labels, coefficients)
        ``basis`` is a list of "I"/"X"/"Y"/"Z" per qubit (Qiskit label order).
    """
    out = []
    for gop in op.group_commuting(qubit_wise=True):
        labels = gop.paulis.to_labels()
        basis = ["I"] * op.num_qubits
        for lb in labels:
            for i, ch in enumerate(lb):
                if ch != "I":
                    basis[i] = ch
        out.append((basis, labels, gop.coeffs.real))
    return out


def sampled_energy(psi, groups, n_qubits, shots, rng):
    """Energy estimate from ``shots`` measurements per Pauli group.

    Parameters
    ----------
    psi : ndarray
        Statevector.
    groups : list
        From :func:`measurement_groups`.
    n_qubits : int
    shots : int
        Shots per group.
    rng : numpy.random.Generator

    Returns
    -------
    float
    """
    H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    SdgH = H1 @ np.diag([1, -1j])
    bits = (np.arange(2**n_qubits)[:, None] >> np.arange(n_qubits - 1, -1, -1)) & 1
    E = 0.0
    for basis, labels, coeffs in groups:
        ps = psi.astype(complex).reshape((2,) * n_qubits)
        for i, ch in enumerate(basis):
            if ch == "X":
                ps = np.moveaxis(np.tensordot(H1, ps, axes=([1], [i])), 0, i)
            elif ch == "Y":
                ps = np.moveaxis(np.tensordot(SdgH, ps, axes=([1], [i])), 0, i)
        p = np.abs(ps.reshape(-1)) ** 2
        freq = rng.multinomial(shots, p / p.sum()) / shots
        for lb, c in zip(labels, coeffs):
            mask = np.array([ch != "I" for ch in lb])
            E += c if not mask.any() else c * (freq @ (-1.0) ** bits[:, mask].sum(axis=1))
    return float(E)


def spsa(f, theta0, iterations=1500, a=0.2, c=0.1, alpha=0.602, gamma=0.101, A=None, rng=None):
    """Simultaneous-perturbation stochastic approximation [Spall, IEEE TAC 37, 332 (1992)].

    Parameters
    ----------
    f : callable
        Noisy objective f(theta) -> float.
    theta0 : ndarray
        Start parameters.
    iterations : int
        Number of iterations (two evaluations each).
    a, c, alpha, gamma : float
        Gain sequences a_k = a / (k + 1 + A)^alpha, c_k = c / (k + 1)^gamma (Spall's defaults
        for alpha and gamma).
    A : float, optional
        Stability constant (default: 10% of iterations).
    rng : numpy.random.Generator, optional

    Returns
    -------
    ndarray
        Final parameters.
    """
    rng = np.random.default_rng() if rng is None else rng
    A = 0.1 * iterations if A is None else A
    theta = np.array(theta0, float)
    for k in range(iterations):
        ak = a / (k + 1 + A) ** alpha
        ck = c / (k + 1) ** gamma
        delta = rng.choice([-1.0, 1.0], size=theta.shape)
        g = (f(theta + ck * delta) - f(theta - ck * delta)) / (2 * ck) * delta
        theta = theta - ak * g
    return theta


# ---------------------------------------------------------------- route 1 basis
def laplacian_fd(f, dr):
    """-1/2 d^2 f / dr^2 by second-order finite differences (f = 0 beyond the grid).

    Parameters
    ----------
    f : ndarray
    dr : float

    Returns
    -------
    ndarray
    """
    out = np.empty_like(f)
    out[1:-1] = f[2:] - 2 * f[1:-1] + f[:-2]
    out[0] = f[1] - 2 * f[0]
    out[-1] = f[-2] - 2 * f[-1]
    return -0.5 * out / dr**2


def basis_hamiltonian(chi, V, dr, n_qubits, block=None, shift=10.0, pad=10.0, thresh=1e-10):
    """s-wave Hamiltonian in span(chi), canonically orthogonalized and padded to 2**n_qubits.

    Parameters
    ----------
    chi : ndarray, shape (M, ngrid)
        Basis functions on a uniform radial grid.
    V : ndarray
        Potential on the same grid (hartree).
    dr : float
        Grid step.
    n_qubits : int
        The matrix is padded to 2**n_qubits with diagonal entries ``pad``.
    block : list of ndarray, optional
        Occupied orbitals to push up by ``shift`` (Pauli blocking, e.g. the cage 1s, 2s).
    shift, pad : float
        Hartree.
    thresh : float
        Relative overlap-eigenvalue cut-off.

    Returns
    -------
    H : ndarray
        Padded matrix.
    phi : ndarray, shape (nk, ngrid)
        Orthonormal basis functions; a state c (first nk entries) is u = c @ phi.
    """
    S = chi @ chi.T * dr
    Hchi = np.array([laplacian_fd(c, dr) + V * c for c in chi])
    Hm = chi @ Hchi.T * dr
    Hm = 0.5 * (Hm + Hm.T)
    s, Q = np.linalg.eigh(S)
    keep = s > thresh * s.max()
    X = Q[:, keep] / np.sqrt(s[keep])
    Hk = X.T @ Hm @ X
    phi = X.T @ chi
    if block is not None:
        B = phi @ np.array(block).T * dr
        Hk = Hk + shift * B @ B.T
    Hk = 0.5 * (Hk + Hk.T)
    N = 2**n_qubits
    if Hk.shape[0] > N:
        raise ValueError("basis larger than the qubit register")
    H = np.diag(np.full(N, pad))
    H[: Hk.shape[0], : Hk.shape[0]] = Hk
    return H, phi
