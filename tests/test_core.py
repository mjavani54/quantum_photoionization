"""Fast tests of the building blocks, against exact or analytic results (no atoms_at_fullerene needed)."""

import numpy as np
import pytest

from quantum_photoionization import (SineDVR, PlasmonToyModel, continuum_cross_section, cumulative_density,
                                     compress_states, cage_field_cross_section, exact_cage_field_cross_section,
                                     exact_grid_cross_section, hadamard_sample, krylov_ritz,
                                     lines_from_autocorrelation, remove_ghost_lines, route2a_time_domain,
                                     route2b_krylov, variational_response, vqd, AU_TO_MB, C_LIGHT)
from quantum_photoionization.toy import lanczos_pseudostates


def hydrogen_sigma_mb(photon_au):
    """Analytic H 1s photoionization cross section (Mb), photon energy in hartree."""
    k = np.sqrt(2 * (photon_au - 0.5))
    return (2**9 * np.pi**2 / (3 * C_LIGHT)) * (0.5 / photon_au) ** 4 * np.exp(-4 * np.arctan(k) / k) / (
        1 - np.exp(-2 * np.pi / k)) * AU_TO_MB


def test_sine_transform_is_orthonormal_and_involutive():
    g = SineDVR(5, 10.0, lambda r: 0 * r)
    assert np.allclose(g.S @ g.S, np.eye(g.N), atol=1e-12)
    assert np.allclose(g.S, g.S.T)


def test_harmonic_oscillator_levels():
    # s-wave 3D oscillator: E = 2n + 3/2
    g = SineDVR(7, 12.0, lambda r: 0.5 * r**2, l=0)
    e = np.linalg.eigvalsh(g.H)[:3]
    assert np.allclose(e, [1.5, 3.5, 5.5], atol=1e-8)


def test_box_continuum_matches_analytic_hydrogen():
    g = SineDVR(11, 400.0, lambda r: -1 / r)
    r = np.linspace(1e-4, 60, 60001)
    b = g.dipole_state(r, 2 * r * np.exp(-r))
    E, w = g.exact_lines(b)
    w_ev = np.arange(16.0, 60.0, 2.0)
    sig = continuum_cross_section(E, w, np.linalg.norm(b) ** 2, -0.5, w_ev) * AU_TO_MB
    ref = hydrogen_sigma_mb(w_ev / 27.2116)
    assert np.max(np.abs(sig / ref - 1)) < 0.02


def test_cumulative_density_recovers_smooth_density():
    E = 0.01 * np.arange(1, 401)
    w = np.exp(-E) * 0.01
    dens, emax = cumulative_density(E, w)
    x = np.linspace(0.05, 3.0, 50)
    assert np.max(np.abs(dens(x) / np.exp(-x) - 1)) < 0.02


def synthetic_C(E, w, dt, n):
    t = dt * np.arange(n)
    return np.exp(-1j * np.outer(t, E)) @ w


def test_fourier_lines_recover_synthetic_spectrum():
    E0, w0 = np.array([-0.2, 0.1, 0.35, 0.8]), np.array([0.4, 0.3, 0.2, 0.1])
    C = synthetic_C(E0, w0, 0.04, 60001)
    E, w = lines_from_autocorrelation(C, 0.04)
    E, w = remove_ghost_lines(C, 0.04, E, w)
    assert len(E) == 4
    assert np.allclose(np.sort(E), E0, atol=2e-4) and np.allclose(w[np.argsort(E)], w0, atol=1e-4)


def test_krylov_is_exact_for_few_lines():
    E0, w0 = np.array([-0.2, 0.1, 0.35, 0.8]), np.array([0.4, 0.3, 0.2, 0.1])
    C = synthetic_C(E0, w0, 0.2, 22)
    E, w = krylov_ritz(C, 0.2, 10, threshold=1e-10)
    keep = w > 1e-8
    o = np.argsort(E[keep])
    assert np.allclose(E[keep][o], E0, atol=1e-8) and np.allclose(w[keep][o], w0, atol=1e-8)


def test_hadamard_sampling_is_unbiased():
    rng = np.random.default_rng(1)
    C = np.full(20000, 0.3 - 0.2j)
    m = hadamard_sample(C, 100, rng).mean()
    assert abs(m - (0.3 - 0.2j)) < 5e-3


@pytest.fixture(scope="module")
def free_h():
    g = SineDVR(7, 30.0, lambda r: -1 / r)
    r = np.linspace(1e-4, 30, 30001)
    return g, g.dipole_state(r, 2 * r * np.exp(-r))


def test_route2a_and_2b_reproduce_their_grid(free_h):
    g, b = free_h
    w = np.arange(15.0, 55.0, 0.5)
    exact = exact_grid_cross_section(g, b, -0.5, w)
    s2a = route2a_time_domain(g, b, -0.5, w)["sigma_mb"]
    s2b = route2b_krylov(g, b, -0.5, w)["sigma_mb"]
    assert np.median(np.abs(s2a / exact - 1)) < 5e-3
    assert np.median(np.abs(s2b / exact - 1)) < 5e-3


def test_seven_qubit_grid_close_to_continuum(free_h):
    g, b = free_h
    w = np.arange(16.0, 55.0, 1.0)
    E, wt = g.exact_lines(b)
    sig = continuum_cross_section(E, wt, np.linalg.norm(b) ** 2, -0.5, w) * AU_TO_MB
    assert np.median(np.abs(sig / hydrogen_sigma_mb(w / 27.2116) - 1)) < 0.03


def test_vqe_finds_ground_state():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(8, 8))
    H = A + A.T
    (e, _), = vqd(H, 3, 4, starts=4)
    assert abs(e - np.linalg.eigvalsh(H)[0]) < 1e-8


def test_variational_response_broad_width(free_h):
    g = SineDVR(4, 30.0, lambda r: -1 / r)
    r = np.linspace(1e-4, 30, 30001)
    b = g.dipole_state(r, 2 * r * np.exp(-r))
    res = variational_response(g, b, -0.5, 30.0, 4.0, layers=6, restarts=2, rng=np.random.default_rng(0))
    assert abs(res["im_var"] / res["im_exact"] - 1) < 0.02


def test_qeom_on_exact_ground_state_is_exact(free_h):
    g, b = free_h
    eps, z = lanczos_pseudostates(g.H, b, 7)
    toy = PlasmonToyModel(-0.5, eps, z, omega=0.6, dipole=8.0, kappa=0.03)
    _, psi = toy.ground_state()
    q = toy.qeom(psi)
    ex = toy.exact_spectrum()
    # every qEOM state is an exact eigenstate with the exact dipole strength ...
    for e, f in q:
        i = np.argmin(np.abs(ex[:, 0] - e))
        assert abs(ex[i, 0] - e) < 1e-6 and abs(ex[i, 1] - f) < 1e-6 * max(1.0, f)
    # ... and every dipole-bright exact state is found (the rest are dark double excitations)
    bright = ex[ex[:, 1] > 1e-6 * ex[:, 1].max()]
    assert all(np.min(np.abs(q[:, 0] - e)) < 1e-6 for e in bright[:, 0])


def test_cage_field_route_matches_exact_grid():
    g = SineDVR(5, 30.0, lambda r: -1 / r)
    r = np.linspace(1e-4, 30, 30001)
    u = 2 * r * np.exp(-r)
    w = np.arange(15.0, 40.0, 0.5)
    Phi = np.array([g.dipole_state(r, u, r * (1 + 0.3 * np.exp(1j * 0.1 * x) * np.exp(-r / 3))) for x in w]).T
    U, ck, tr = compress_states(Phi, 4)
    assert tr < 1e-10
    q = cage_field_cross_section(g, Phi, w, -0.5, rank=4, t_max=2400.0)["sigma_mb"]
    ex = exact_cage_field_cross_section(g, Phi, w, -0.5)
    ok = ex > 0
    assert np.median(np.abs(q[ok] / ex[ok] - 1)) < 0.01
