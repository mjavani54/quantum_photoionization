"""Gate counts of the circuits behind each route (Qiskit transpiler, CNOT + single-qubit basis).

These are resource estimates: the algorithms in this package are simulated with exact
statevectors, and the circuits here are built only to count two-qubit gates.

Split-operator step on n system qubits, controlled by one Hadamard-test ancilla:
the sine transform S is embedded in a QFT on n + 1 qubits and, since S S = 1, only the
diagonal phases need the control. With the half potential steps of neighbouring steps
merged, one controlled step costs

    2 x QFT(n + 1)  +  2 x Diagonal(n + 1)      (a controlled n-qubit diagonal is an
                                                 (n + 1)-qubit diagonal).

The bookkeeping that turns the (n + 1)-qubit QFT into the DST-I is not counted.
"""

from __future__ import annotations

import numpy as np

BASIS = ["cx", "u"]


def _cx(circuit, optimization_level=1):
    """Number of CNOTs after transpiling to the CNOT + U basis."""
    from qiskit import transpile
    return int(transpile(circuit, basis_gates=BASIS, optimization_level=optimization_level).count_ops().get("cx", 0))


def qft_cx(n_qubits):
    """CNOTs of an n-qubit quantum Fourier transform (with its final swaps).

    Parameters
    ----------
    n_qubits : int

    Returns
    -------
    int
    """
    from qiskit import QuantumCircuit
    try:
        from qiskit.circuit.library import QFTGate
        qc = QuantumCircuit(n_qubits)
        qc.append(QFTGate(n_qubits), range(n_qubits))
    except ImportError:                                   # qiskit < 1.2
        from qiskit.circuit.library import QFT
        qc = QFT(n_qubits)
    return _cx(qc)


def diagonal_cx(n_qubits, seed=0):
    """CNOTs of a generic n-qubit diagonal unitary (random phases).

    Parameters
    ----------
    n_qubits : int
    seed : int

    Returns
    -------
    int
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import DiagonalGate
    phases = np.exp(1j * np.random.default_rng(seed).uniform(0, 2 * np.pi, 2**n_qubits))
    qc = QuantumCircuit(n_qubits)
    qc.append(DiagonalGate(list(phases)), range(n_qubits))
    return _cx(qc)


def real_amplitudes_cx(n_qubits, reps):
    """CNOTs of RealAmplitudes(n_qubits, reps, entanglement="reverse_linear").

    Parameters
    ----------
    n_qubits, reps : int

    Returns
    -------
    int
    """
    try:
        from qiskit.circuit.library import real_amplitudes
        qc = real_amplitudes(n_qubits, reps=reps, entanglement="reverse_linear")
    except ImportError:                                   # qiskit < 1.3
        from qiskit.circuit.library import RealAmplitudes
        qc = RealAmplitudes(n_qubits, reps=reps, entanglement="reverse_linear")
    return _cx(qc)


def controlled_split_operator_step_cx(n_qubits):
    """CNOTs of one controlled split-operator step (see the module docstring).

    Parameters
    ----------
    n_qubits : int
        System qubits.

    Returns
    -------
    int
    """
    return 2 * qft_cx(n_qubits + 1) + 2 * diagonal_cx(n_qubits + 1)


def route_resources(n_qubits=7, dt=0.02, t_max_2a=2400.0, tau=0.2, krylov_dim=300):
    """Two-qubit gate counts of the deepest circuits of routes 2a and 2b.

    Parameters
    ----------
    n_qubits : int
        System qubits.
    dt : float
        Split-operator step.
    t_max_2a : float
        Longest evolution of route 2a.
    tau, krylov_dim : float, int
        Krylov step and dimension of route 2b (longest evolution 2 K tau).

    Returns
    -------
    dict
        cx per step, deepest route 2a circuit, deepest route 2b circuit, QFT and diagonal counts.
    """
    step = controlled_split_operator_step_cx(n_qubits)
    return dict(qft=qft_cx(n_qubits + 1), diagonal=diagonal_cx(n_qubits + 1), step=step,
                route2a_max=int(round(t_max_2a / dt)) * step,
                route2b_max=int(round(2 * krylov_dim * tau / dt)) * step)
