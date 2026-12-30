"""Slow tests with the self-consistent LDA ground states of atoms_at_fullerene."""

import numpy as np
import pytest

pytest.importorskip("atoms_at_fullerene")

from quantum_photoionization import exact_grid_cross_section, route2a_time_domain
from quantum_photoionization.constants import HARTREE_EV
from quantum_photoionization.fullerene import OneElectronSystem, h_and_h_at_c60

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def systems(tmp_path_factory):
    gs = h_and_h_at_c60(workdir=tmp_path_factory.mktemp("runs"))
    return {s: OneElectronSystem(gs[s]) for s in ("H", "H@C60")}


def test_h_1s_energies(systems):
    assert abs(systems["H"].e1 * HARTREE_EV + 13.6058) < 2e-3
    assert abs(systems["H@C60"].e1 * HARTREE_EV + 11.7211) < 2e-3


def test_route2a_h_at_c60(systems):
    s = systems["H@C60"]
    g = s.dvr(7, 60.0)
    b = g.dipole_state(s.r, s.u)
    w = np.arange(13.0, 55.0, 0.5)
    exact = exact_grid_cross_section(g, b, s.e1, w)
    q = route2a_time_domain(g, b, s.e1, w)["sigma_mb"]
    assert np.median(np.abs(q / exact - 1)) < 1e-2


def test_grid_against_broadened_reference(systems):
    s = systems["H"]
    g = s.dvr(7, 30.0)
    b = g.dipole_state(s.r, s.u)
    w = np.arange(15.0, 55.0, 0.5)
    ref = s.broadened_reference(w)
    grid = exact_grid_cross_section(g, b, s.e1, w)
    assert np.median(np.abs(grid / ref - 1)) < 0.02
