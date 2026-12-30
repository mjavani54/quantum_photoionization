"""Route 2c: frequency-domain response by a variational linear solver.

For each photon energy, solve A(omega)|x> = |b> with A = H - e1 - omega - i eta, eta = FWHM / 2,
by minimizing the cost 1 - |<b|A|u>|^2 / <Au|Au> over a hardware-efficient ansatz |u>; then
x = (<Au|b> / <Au|Au>) |u>. The broadened cross section is proportional to Im <b|x>:

    sigma_Gamma(omega) = (4 pi omega / 3 c) ||r P_1s||^2 Im <b|x>    (radial dipole convention).

Accuracy is limited by the condition number of A, which grows as the broadening narrows.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .constants import AU_TO_MB, C_LIGHT, HARTREE_EV


def efficient_ansatz(theta, n_qubits, layers):
    """Complex hardware-efficient ansatz: RZ(b) RY(a) on every qubit, then a CNOT ladder.

    Parameters
    ----------
    theta : ndarray
        2 * n_qubits * (layers + 1) angles.
    n_qubits, layers : int

    Returns
    -------
    ndarray
        Complex statevector.
    """
    ps = np.zeros((2,) * n_qubits, complex)
    ps[(0,) * n_qubits] = 1.0
    k = 0
    for layer in range(layers + 1):
        for q in range(n_qubits):
            a, b = theta[k], theta[k + 1]
            k += 2
            g = np.diag([np.exp(-0.5j * b), np.exp(0.5j * b)]) @ np.array(
                [[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])
            ps = np.moveaxis(np.tensordot(g, ps, axes=([1], [q])), 0, q)
        if layer < layers:
            for q in range(n_qubits - 1):
                ps = ps.copy()
                idx = [slice(None)] * n_qubits
                idx[q] = 1
                ps[tuple(idx)] = np.flip(ps[tuple(idx)], axis=q)
    return ps.reshape(-1)


def n_parameters(n_qubits, layers):
    """Number of angles of :func:`efficient_ansatz`."""
    return 2 * n_qubits * (layers + 1)


def variational_response(dvr, state, e1, photon_ev, fwhm_ev, layers=6, theta0=None,
                         restarts=1, maxiter=3000, rng=None):
    """Solve (H - e1 - omega - i eta)|x> = |b> variationally at one photon energy.

    Parameters
    ----------
    dvr : SineDVR
        Grid Hamiltonian (keep it small: the solver is simulated exactly).
    state : array_like
        Dipole state on the grid; normalized internally.
    e1 : float
        Initial orbital energy (hartree).
    photon_ev, fwhm_ev : float
        Photon energy and Lorentzian FWHM (eV).
    layers : int
        Ansatz layers.
    theta0 : ndarray, optional
        Start angles (use the previous energy's solution: warm start).
    restarts : int
        Extra random starts; the lowest cost wins.
    maxiter : int
        L-BFGS iterations per start.
    rng : numpy.random.Generator, optional

    Returns
    -------
    dict
        cost, theta, im_var (variational Im<b|x>), im_exact (direct solve), cond (condition
        number of A), sigma_var_mb and sigma_exact_mb (broadened cross sections, Mb).
    """
    rng = np.random.default_rng() if rng is None else rng
    nq = dvr.n_qubits
    b = np.asarray(state) / np.linalg.norm(state)
    eta = 0.5 * fwhm_ev / HARTREE_EV
    A = dvr.H - (e1 + photon_ev / HARTREE_EV + 1j * eta) * np.eye(dvr.N)

    def cost(t):
        Au = A @ efficient_ansatz(t, nq, layers)
        return 1.0 - abs(np.vdot(b, Au)) ** 2 / np.real(np.vdot(Au, Au))

    npar = n_parameters(nq, layers)
    starts = [rng.normal(0, 0.3, npar) if theta0 is None else np.asarray(theta0)]
    starts += [rng.normal(0, 0.3, npar) for _ in range(restarts)]
    best = min((minimize(cost, s, method="L-BFGS-B", options=dict(maxiter=maxiter, maxfun=10**7))
                for s in starts), key=lambda z: z.fun)
    u = efficient_ansatz(best.x, nq, layers)
    Au = A @ u
    x = np.vdot(Au, b) / np.vdot(Au, Au) * u
    im_var = float(np.vdot(b, x).imag)
    im_exact = float(np.vdot(b, np.linalg.solve(A, b)).imag)
    norm2 = float(np.linalg.norm(state) ** 2)
    pref = 4 * np.pi * (photon_ev / HARTREE_EV) / (3 * C_LIGHT) * norm2 * AU_TO_MB
    return dict(cost=float(best.fun), theta=best.x, im_var=im_var, im_exact=im_exact,
                cond=float(np.linalg.cond(A)), sigma_var_mb=pref * im_var, sigma_exact_mb=pref * im_exact)


def response_scan(dvr, state, e1, photon_ev, fwhm_ev, layers=6, maxiter=3000, rng=None):
    """Route 2c over a list of photon energies, warm-starting each from the previous one.

    Parameters
    ----------
    dvr, state, e1, fwhm_ev, layers, maxiter, rng
        As in :func:`variational_response`.
    photon_ev : array_like
        Photon energies (eV), best in increasing order.

    Returns
    -------
    list of dict
        One result per energy, with ``photon_ev`` and ``fwhm_ev`` added.
    """
    rng = np.random.default_rng() if rng is None else rng
    theta, rows = None, []
    for w in photon_ev:
        res = variational_response(dvr, state, e1, w, fwhm_ev, layers, theta0=theta, restarts=1,
                                   maxiter=maxiter, rng=rng)
        theta = res["theta"]
        rows.append(dict(photon_ev=float(w), fwhm_ev=fwhm_ev, **{k: v for k, v in res.items() if k != "theta"}))
    return rows
