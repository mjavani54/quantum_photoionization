"""Shot (finite-sampling) noise models.

Only sampling noise is modelled: no gate errors or decoherence.
"""

from __future__ import annotations

import numpy as np


def hadamard_sample(C, shots, rng=None):
    """Hadamard-test estimate of complex correlation values with a finite number of shots.

    For each value C, the ancilla is measured ``shots`` times in each of two circuits, with
    P(0) = (1 + Re C) / 2 and (1 + Im C) / 2; the estimates are 2 * (counts / shots) - 1.

    Parameters
    ----------
    C : array_like
        Exact complex values (|C| <= 1).
    shots : int
        Shots per circuit (per value, per real or imaginary part).
    rng : numpy.random.Generator, optional
        Random generator (default: a new default_rng()).

    Returns
    -------
    ndarray
        Sampled complex values, same shape as C.
    """
    rng = np.random.default_rng() if rng is None else rng
    C = np.asarray(C)
    p_re = np.clip((1 + C.real) / 2, 0, 1)
    p_im = np.clip((1 + C.imag) / 2, 0, 1)
    return (2 * rng.binomial(shots, p_re) / shots - 1) + 1j * (2 * rng.binomial(shots, p_im) / shots - 1)


def shot_floor(shots, n_samples):
    """Weight below which a Fourier line is indistinguishable from shot noise.

    Parameters
    ----------
    shots : int
        Shots per time point.
    n_samples : int
        Number of time points.

    Returns
    -------
    float
        3 / sqrt(shots * n_samples).
    """
    return 3.0 / np.sqrt(shots * n_samples)
