"""Gate counts (needs qiskit)."""

import pytest

pytest.importorskip("qiskit")

from quantum_photoionization.circuits import (controlled_split_operator_step_cx, diagonal_cx, qft_cx,
                                              route_resources)


def test_counts_are_positive_and_consistent():
    q, d = qft_cx(8), diagonal_cx(8)
    assert q > 0 and d > 0
    assert controlled_split_operator_step_cx(7) == 2 * q + 2 * d
    res = route_resources(7)
    assert res["route2a_max"] == 120000 * res["step"]
    assert res["route2b_max"] == 6000 * res["step"]
