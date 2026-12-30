# quantum_photoionization

Photoionization cross sections of free H and H@C60 computed with quantum algorithms, simulated on a classical computer and checked against exact results.

The photoelectron (H 1s → εp) moves in the self-consistent LDA potential of free H or of H@C60, taken from [atoms_at_fullerene](https://github.com/mjavani54/atoms_at_fullerene). Its continuum is placed on n qubits as a sine discrete-variable grid in a spherical box. Every quantum route is simulated with exact statevectors, plus binomial shot noise on request. No quantum hardware is used.

## Routes

| Route | Method | Module |
|---|---|---|
| 1 | VQE bound state + exact classical continuum | `routes.route1_vqe` |
| 2a | Time-domain dipole autocorrelation (Hadamard test, split-operator evolution, Fourier lines) | `routes.route2a_time_domain` |
| 2b | Unitary (real-time) Krylov diagonalization from the same correlation function | `routes.route2b_krylov` |
| 2c | Frequency-domain variational linear response | `response.response_scan` |
| Cage field | C60 plasmon through the classical TDLDA field, with the photoelectron's dynamics on the quantum computer (8 principal states, 64 correlation functions) | `cage_field.cage_field_cross_section` |
| 3 | qEOM on a correlated VQE ground state of a 4-qubit H + plasmon model; TDA for comparison | `toy.PlasmonToyModel` |

### Converting box lines to a continuum

A box that fits on a few qubits has continuum levels farther apart than any useful broadening width. Broadening the lines directly therefore gives a comb, not the continuum. `broadening.lines_to_cross_section` fixes this before broadening:

1. it fits the cumulative line strength with a monotone cubic (Stieltjes-type);
2. it differentiates the fit to get a strength density;
3. it broadens only that density.

Every route therefore returns line positions and strengths.

## Installation

Install the classical package first, then this one:

```bash
git clone https://github.com/mjavani54/atoms_at_fullerene.git
pip install -e atoms_at_fullerene
git clone https://github.com/mjavani54/quantum_photoionization.git
pip install -e "quantum_photoionization[qiskit,examples,test]"
```

Requirements:

- **Core:** Python ≥ 3.10, numpy and scipy.
- **`fullerene` module:** atoms_at_fullerene, which brings numba.
- **`circuits` module (gate counts):** qiskit.
- **Examples:** pandas and matplotlib.

## Quick start

```python
import numpy as np
from quantum_photoionization import SineDVR, route2a_time_domain, exact_grid_cross_section

r = np.linspace(1e-4, 30, 30001)
grid = SineDVR(7, 30.0, lambda x: -1 / x)            # free H, p wave, 7 qubits, 30-bohr box
b = grid.dipole_state(r, 2 * r * np.exp(-r))          # r P_1s on the grid
w = np.arange(15.0, 55.0, 0.5)                        # photon energies (eV)
quantum = route2a_time_domain(grid, b, -0.5, w)["sigma_mb"]               # 0.5 eV FWHM, Mb
exact = exact_grid_cross_section(grid, b, -0.5, w)
```

For H and H@C60 in the self-consistent LDA potential:

```python
from quantum_photoionization.fullerene import h_and_h_at_c60, OneElectronSystem
gs = h_and_h_at_c60(workdir="runs")                   # free H, C60, H@C60 ground states
hc = OneElectronSystem(gs["H@C60"])                   # H 1s at -11.72 eV
grid = hc.dvr(7, 60.0)
b = grid.dipole_state(hc.r, hc.u)
sigma = route2a_time_domain(grid, b, hc.e1, w)["sigma_mb"]
reference = hc.broadened_reference(w)                 # exact continuum, same broadening
```

## Tutorial

`notebooks/tutorial.ipynb` walks through every calculation step by step, with explanations, figures and saved outputs. It runs in about 20 minutes, most of it the 0.1 eV TDLDA scan of part 6:

1. the continuum on qubits, and why lines must be converted before broadening;
2. routes 2a and 2b, with and without shot noise;
3. route 1, VQE with the exact continuum;
4. route 2c and conditioning;
5. H@C60 in the self-consistent LDA potential;
6. the plasmon through the TDLDA cage field;
7. route 3, qEOM on a correlated ground state;
8. gate counts.

`notebooks/make_tutorial.py` regenerates the notebook from source, without outputs; run it in Jupyter afterwards.

## Examples

- `examples/free_h_quickstart.py` runs routes 2a and 2b for free H against the exact grid, in under a minute.
- `examples/reproduce_paper.py` runs every route for H and H@C60. It takes about 1.5 hours; add `--quick` for a few minutes. It writes `cross_sections.csv`, `route2c.csv`, `route3.csv`, `resources.csv` and `summary.png`.

## Tests

```bash
pytest -m "not slow"     # building blocks against exact and analytic results (~30 s)
pytest                   # adds the self-consistent H and H@C60 checks (needs atoms_at_fullerene; ~30 s more)
```

## Layout

```
python/quantum_photoionization/
    dvr.py          sine-DVR grid, Hamiltonian, Pauli operator
    evolution.py    split-operator evolution, correlation functions
    spectral.py     Fourier lines, ghost removal, Krylov diagonalization
    broadening.py   line-to-continuum conversion, Lorentzian broadening
    noise.py        Hadamard-test shot noise
    vqe.py          RealAmplitudes VQE/VQD, Pauli-group sampling, SPSA
    routes.py       route 1, 2a, 2b drivers
    response.py     route 2c, variational linear response
    cage_field.py   TDLDA cage field + quantum evolution of principal states
    toy.py          route 3, H + plasmon model, qEOM and TDA
    circuits.py     Qiskit gate counts
    fullerene.py    interface to atoms_at_fullerene (ground states, references, TDLDA field)
examples/  tests/
```

## Scope and limits

- **One electron:** one active electron in routes 1 and 2. Many-electron correlation beyond TDLDA appears only in the route 3 model.
- **Noise:** shot noise only, with no gate errors or decoherence.
- **Circuit depth:** the circuits of routes 2a and 2b (up to about 10⁷–10⁸ CNOTs at 7 qubits) are resource estimates, far beyond present hardware.
- **Private API:** `fullerene.py` uses the internal solver `atoms_at_fullerene.photo._Photo` for continuum waves and the TDLDA response.

## License

GNU Affero General Public License v3.0 only (see `LICENSE`), as atoms_at_fullerene.
