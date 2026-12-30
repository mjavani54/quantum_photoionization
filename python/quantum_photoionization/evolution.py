"""Time evolution on the sine-DVR grid and the correlation functions a quantum computer measures.

The second-order split-operator step [Feit, Fleck and Steiger, J. Comput. Phys. 47, 412 (1982)]

    U(dt) = e^{-i V dt/2} S e^{-i T dt} S e^{-i V dt/2}

is applied exactly (statevector), with the sine transform S done by a fast DST-I; on hardware
S is a QFT-based circuit and the exponentials are diagonal phase circuits (see
:mod:`quantum_photoionization.circuits`).
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dst


def _sine_transform(psi):
    """Orthonormal DST-I along axis 0 of a complex array (self-inverse)."""
    return (dst(psi.real, type=1, norm="ortho", axis=0)
            + 1j * dst(psi.imag, type=1, norm="ortho", axis=0))


def correlation_matrices(dvr, states, dt, n_steps, stride=1):
    """Matrix of correlation functions G_kl(t) = <v_k| U(t) |v_l> on a time grid.

    This is what Hadamard tests measure on a quantum computer (one circuit each for the
    real and imaginary parts of every element).

    Parameters
    ----------
    dvr : SineDVR
        Grid and Hamiltonian.
    states : array_like, shape (N,) or (N, K)
        Initial states as columns (normalize them yourself if needed).
    dt : float
        Split-operator time step (atomic units).
    n_steps : int
        Number of steps; the longest time is n_steps * dt.
    stride : int
        Store every ``stride``-th step only (saves memory for long runs).

    Returns
    -------
    ndarray, shape (n_steps // stride + 1, K, K)
        G[t_index, k, l], with t = t_index * stride * dt.
    """
    V0 = np.asarray(states)
    if V0.ndim == 1:
        V0 = V0[:, None]
    half_v = np.exp(-0.5j * dvr.v_diag * dt)[:, None]
    kin = np.exp(-0.5j * dvr.k**2 * dt)[:, None]
    psi = V0.astype(complex).copy()
    out = np.empty((n_steps // stride + 1, V0.shape[1], V0.shape[1]), complex)
    out[0] = V0.conj().T @ psi
    for step in range(1, n_steps + 1):
        psi = half_v * psi
        psi = _sine_transform(kin * _sine_transform(psi))
        psi = half_v * psi
        if step % stride == 0:
            out[step // stride] = V0.conj().T @ psi
    return out


def autocorrelation(dvr, state, dt, n_steps, stride=1):
    """Autocorrelation C(t) = <b| U(t) |b> of a normalized state.

    Parameters
    ----------
    dvr : SineDVR
    state : array_like
        Grid amplitudes; normalized internally.
    dt, n_steps, stride
        As in :func:`correlation_matrices`.

    Returns
    -------
    ndarray
        C at t = 0, stride*dt, 2*stride*dt, ...
    """
    b = np.asarray(state) / np.linalg.norm(state)
    return correlation_matrices(dvr, b, dt, n_steps, stride)[:, 0, 0]
