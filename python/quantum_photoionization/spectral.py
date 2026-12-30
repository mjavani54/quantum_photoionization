"""Line positions and strengths from measured correlation functions.

Route 2a extracts lines from C(t) = sum_n w_n exp(-i E_n t) with a windowed Fourier
transform, removes window side-lobe "ghosts", and refits all weights by least squares.
Route 2b builds a unitary (real-time) Krylov space from the same C(t) sampled at 2K + 2
points and solves a small generalized eigenproblem for Ritz energies and weights.
"""

from __future__ import annotations

import numpy as np


def refit_weights(C, dt, energies):
    """Least-squares weights of fixed line energies in C(t).

    Parameters
    ----------
    C : array_like
        Correlation function at t = 0, dt, 2 dt, ...
    dt : float
        Time step of the samples.
    energies : array_like
        Line energies (hartree).

    Returns
    -------
    ndarray
        Real parts of the fitted weights.
    """
    t = dt * np.arange(len(C))
    w, *_ = np.linalg.lstsq(np.exp(-1j * np.outer(t, energies)), C, rcond=None)
    return w.real


def lines_from_autocorrelation(C, dt, emin=-1.0, emax=4.0, pad=2**21, rel=1e-3):
    """Peaks of the Hann-windowed Fourier transform of C(t), with least-squares weights.

    Parameters
    ----------
    C : array_like
        Correlation function at t = 0, dt, ...
    dt : float
        Sampling step (atomic units).
    emin, emax : float
        Energy window searched for lines (hartree).
    pad : int
        Zero-padded FFT length (sets the energy resolution of the peak search).
    rel : float
        Peaks smaller than rel times the largest are ignored. For exact data 1e-4 keeps the weak
        high-energy lines and the ghost removal handles the side lobes; 1e-5 lets side lobes
        through and spoils the continuum conversion. With shot noise, 1e-3.

    Returns
    -------
    energies, weights : ndarray
    """
    C = np.asarray(C)
    n = len(C)
    F = np.fft.fft(C * np.hanning(2 * n)[n:], pad)
    E = -2 * np.pi * np.fft.fftfreq(pad, d=dt)
    A = (F * dt).real
    order = np.argsort(E)
    E, A = E[order], A[order]
    sel = (E > emin) & (E < emax)
    E, A = E[sel], A[sel]
    peaks = np.where((A[1:-1] > A[:-2]) & (A[1:-1] >= A[2:]) & (A[1:-1] > rel * A.max()))[0] + 1
    energies = E[peaks]
    return energies, refit_weights(C, dt, energies)


def remove_ghost_lines(C, dt, energies, weights, wmin=1e-6, near=0.012, ratio=20.0):
    """Drop weak lines and window side-lobe ghosts, refitting weights after each pass.

    A line is a ghost if another line within ``near`` hartree is more than ``ratio`` times
    stronger.

    Parameters
    ----------
    C, dt
        Correlation function and its sampling step.
    energies, weights : array_like
        Candidate lines.
    wmin : float
        Minimum weight kept (set it near the shot-noise floor, ~3 / sqrt(shots * len(C))).
    near, ratio : float
        Ghost criterion.

    Returns
    -------
    energies, weights : ndarray
    """
    E, w = np.asarray(energies), np.asarray(weights)
    for _ in range(3):
        E = E[w > wmin]
        w = refit_weights(C, dt, E)
    for _ in range(3):
        keep = np.array([not np.any(w[np.abs(E - E[i]) < near] > ratio * w[i]) for i in range(len(E))], bool)
        E = E[keep]
        w = refit_weights(C, dt, E)
        k = w > wmin
        E, w = E[k], w[k]
    return E, w


def krylov_ritz(C, tau, K, threshold=1e-11):
    """Unitary Krylov diagonalization from C(t) at t = 0, tau, ..., (2K+1) tau.

    Krylov states |phi_k> = U(k tau)|b>; the overlap and propagator matrices are Toeplitz in C:
    S0_jk = C((k-j) tau), S1_jk = C((k-j+1) tau). S0 is Hermitian-symmetrized and
    canonically orthogonalized (singular values below threshold * max dropped); the Ritz
    energies are -arg(lambda) / tau and the weights the squared overlaps of the normalized
    Ritz vectors with |b>.

    Parameters
    ----------
    C : array_like
        At least 2K + 2 samples C(0), C(tau), ...
    tau : float
        Krylov time step.
    K : int
        Krylov dimension.
    threshold : float
        Relative eigenvalue cut-off for S0 (raise it to ~2/sqrt(shots) with shot noise).

    Returns
    -------
    energies, weights : ndarray
    """
    cp = np.asarray(C)[: 2 * K + 2]
    c = np.concatenate([np.conj(cp[1:2 * K + 1][::-1]), cp])
    o = 2 * K
    j = np.arange(K)[:, None]
    k = np.arange(K)[None, :]
    S0 = c[o + k - j]
    S1 = c[o + k - j + 1]
    S0 = 0.5 * (S0 + S0.conj().T)
    ev, Q = np.linalg.eigh(S0)
    keep = ev > threshold * ev.max()
    X = Q[:, keep] / np.sqrt(ev[keep])
    lam, Y = np.linalg.eig(X.conj().T @ S1 @ X)
    coef = X @ Y
    w = np.abs(c[o + np.arange(K)] @ coef) ** 2 / np.real(np.einsum("ij,ik,kj->j", coef.conj(), S0, coef))
    return -np.angle(lam) / tau, w


def matrix_line_weights(G, dt, energies, stride=1):
    """Least-squares line weights W_kl,n of every element of a correlation matrix.

    Parameters
    ----------
    G : ndarray, shape (T, K, K)
        Correlation matrices at t = 0, dt, ...
    dt : float
        Time step between the rows of G.
    energies : array_like
        Common line energies (from the trace of G).
    stride : int
        Use every ``stride``-th time (the fit is overdetermined; this saves time).

    Returns
    -------
    ndarray, shape (len(energies), K, K)
    """
    G = np.asarray(G)[::stride]
    K = G.shape[1]
    t = dt * stride * np.arange(len(G))
    W = np.linalg.lstsq(np.exp(-1j * np.outer(t, energies)), G.reshape(len(t), K * K), rcond=None)[0]
    return W.reshape(len(energies), K, K)
