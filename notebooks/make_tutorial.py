"""Build notebooks/tutorial.ipynb (run from the repository root: python notebooks/make_tutorial.py)."""

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Tutorial: photoionization cross sections with quantum algorithms

This notebook shows, step by step, how to compute the 1s photoionization cross section of **free H** and of **H@C60** with the quantum routes of `quantum_photoionization`, and how to check each result against an exact calculation.

All quantum algorithms are simulated on a classical computer with exact statevectors; shot noise is added where stated. No quantum hardware is used.

| Part | What you learn | Time |
|---|---|---|
| 1 | Put the photoelectron continuum on qubits; why plain broadening fails and how the line-to-continuum conversion fixes it | seconds |
| 2 | Route 2a (time domain) and route 2b (Krylov), with and without shot noise | ~10 s |
| 3 | Route 1: VQE bound state with the exact continuum | ~10 s |
| 4 | Route 2c: variational linear response, and why conditioning matters | ~1 min |
| 5 | H@C60 in the self-consistent LDA potential (needs atoms_at_fullerene) | ~10 s |
| 6 | The C60 plasmon through the TDLDA cage field | ~20 min (0.1 eV grid) |
| 7 | Route 3: qEOM on a correlated VQE ground state of an H + plasmon model | ~10 s |
| 8 | Gate counts (needs qiskit) | seconds |

**Units.** Atomic units (hartree, bohr) inside the code; photon energies in eV and cross sections in megabarn (Mb) at the interfaces."""))

cells.append(md("""## 0. Setup

Install the classical package and this one (see the README):

```bash
pip install -e path/to/atoms_at_fullerene
pip install -e "path/to/quantum_photoionization[qiskit,examples]"
```

Parts 1–4 need only numpy and scipy. The cell below also works from a source checkout without installing."""))

cells.append(code("""import sys, pathlib
try:
    import quantum_photoionization as qp
except ImportError:                                   # running from a source checkout
    sys.path.insert(0, str(pathlib.Path.cwd().parent / "python"))
    import quantum_photoionization as qp

import numpy as np
import matplotlib.pyplot as plt
from quantum_photoionization import (SineDVR, broaden_lines_directly, lines_to_cross_section, continuum_cross_section,
                                     exact_grid_cross_section, route2a_time_domain, route2b_krylov,
                                     HARTREE_EV, AU_TO_MB)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(7)
print("quantum_photoionization", qp.__version__)"""))

cells.append(md("""## 1. The continuum on qubits

### 1.1 The physical problem

The 1s electron absorbs a photon of energy ω and leaves in a p wave of energy ε = ω + ε₁ₛ. In the dipole approximation, with energy-normalized radial functions P,

$$\\sigma(\\omega) = \\frac{4\\pi^2\\omega}{3c}\\left|\\int_0^\\infty P_{\\varepsilon p}(r)\\, r\\, P_{1s}(r)\\, dr\\right|^2 .$$

For free H the potential is −1/r and P₁ₛ = 2r e⁻ʳ, so we can start without any classical package. The analytic cross section serves as the exact reference."""))

cells.append(code("""def hydrogen_sigma_mb(photon_ev):
    \"\"\"Analytic H 1s photoionization cross section (Mb).\"\"\"
    w = np.asarray(photon_ev) / HARTREE_EV
    k = np.sqrt(2 * (w - 0.5))
    return (2**9 * np.pi**2 / (3 * qp.C_LIGHT)) * (0.5 / w)**4 * np.exp(-4 * np.arctan(k) / k) / (1 - np.exp(-2 * np.pi / k)) * AU_TO_MB

r = np.linspace(1e-4, 30, 30001)          # fine radial grid (bohr)
u1s = 2 * r * np.exp(-r)                  # P_1s(r) = r R_1s(r)
e1 = -0.5                                 # 1s energy (hartree)
print(f"threshold {-e1 * HARTREE_EV:.3f} eV, sigma at threshold {hydrogen_sigma_mb(13.6117):.2f} Mb")"""))

cells.append(md("""### 1.2 A sine-DVR grid on 7 qubits

`SineDVR(n, R, V)` places N = 2ⁿ grid points rⱼ = jh in a box of radius R; qubit basis state |j⟩ labels point j. The kinetic energy is diagonal after a sine transform (a QFT circuit on n + 1 qubits), and the potential plus the centrifugal term 1/r² (l = 1) is diagonal on the grid:

$$H = S\\,\\mathrm{diag}(k_m^2/2)\\,S + \\mathrm{diag}\\big(V(r_j) + 1/r_j^2\\big).$$

The initial state is the dipole-excited orbital |b⟩ ∝ r P₁ₛ, sampled on the grid."""))

cells.append(code("""grid = SineDVR(7, 30.0, lambda x: -1 / x)        # free H, p wave, 128 points, 30-bohr box
b = grid.dipole_state(r, u1s)                    # sqrt(h) r_j P_1s(r_j)
norm2 = np.linalg.norm(b)**2                     # <1s| r^2 |1s> = 3 bohr^2 for exact H
E, w = grid.exact_lines(b)                       # exact lines on the grid: what every route aims at
print(f"{grid.N} grid points, spacing {grid.h:.3f} bohr; ||r P_1s||^2 = {norm2:.4f} (exact 3)")
om = (E - e1) * HARTREE_EV                       # photon energy of each line (eV)
print("bound 1s -> np lines (photon eV):", np.round(om[E < 0], 2))
print("continuum lines between 20 and 45 eV:", np.round(om[(om > 20) & (om < 45)], 1))"""))

cells.append(md("""### 1.3 Lines to a continuum

In this 30-bohr box the continuum lines near 30 eV are about 3 eV apart, six times the 0.5 eV broadening. Broadening the lines directly therefore gives a comb. `lines_to_cross_section` first fits the cumulative line strength with a monotone cubic, differentiates it to get a continuous strength density, and broadens only that density. Bound 1s → np lines stay lines."""))

cells.append(code("""W = np.arange(10.0, 60.0, 0.05)
naive = broaden_lines_directly(E, w, norm2, e1, W, fwhm=0.5)
converted = lines_to_cross_section(E, w, norm2, e1, W, fwhm=0.5)

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.semilogy(W, converted, "k", lw=1.8, label="7-qubit grid, lines converted to a continuum")
ax.semilogy(W, naive, color="0.55", ls="--", lw=1, label="7-qubit grid, lines broadened directly")
ax.semilogy(W[W > 13.7], hydrogen_sigma_mb(W[W > 13.7]), color="tab:orange", lw=1, label="analytic continuum (unbroadened)")
ax.set(xlabel="photon energy (eV)", ylabel="cross section (Mb)", title="Free H, 0.5 eV FWHM")
ax.legend(frameon=False, fontsize=8); plt.show()
band = (W > 16) & (W < 55)
density = continuum_cross_section(E, w, norm2, e1, W) * AU_TO_MB      # converted, before broadening
ana = hydrogen_sigma_mb(W[band])
print(f"median deviation from the analytic continuum, 16-55 eV: converted density {100*np.median(np.abs(density[band]/ana-1)):.1f}%; "
      f"lines broadened directly {100*np.median(np.abs(naive[band]/ana-1)):.0f}%")"""))

cells.append(md("""Before broadening, the converted strength density follows the analytic continuum to a few percent, the error of a 128-point, 30-bohr box. The directly broadened lines oscillate by tens of percent around it. (The broadened curves also carry the Lorentzian tails of the bound 1s → np lines, so compare them with broadened references, as in part 5.) **Every quantum route therefore has to deliver line positions and strengths**, not just a smeared spectrum."""))

cells.append(md("""## 2. Routes 2a and 2b: spectra from time evolution

### 2.1 Route 2a, the dipole autocorrelation

A quantum computer prepares |b⟩, evolves it with U(t) = e⁻ⁱᴴᵗ (second-order split-operator steps) and measures

$$C(t) = \\langle b|e^{-iHt}|b\\rangle = \\sum_n w_n e^{-iE_n t}$$

with a Hadamard test. A windowed Fourier transform of C(t) gives the lines; the weights are refitted by least squares. The result then goes through the same conversion as above.

`route2a_time_domain` does all of this; `t_max` sets the energy resolution."""))

cells.append(code("""W = np.arange(14.0, 60.0, 0.1)
exact = exact_grid_cross_section(grid, b, e1, W)               # exact diagonalization on the same grid
r2a = route2a_time_domain(grid, b, e1, W, dt=0.02, t_max=2400.0)
dev = lambda s: 100 * np.median(np.abs(s[(W >= 14.5) & (W <= 55)] / exact[(W >= 14.5) & (W <= 55)] - 1))
print(f"route 2a: {r2a['n_time_points']} time points, {len(r2a['energies'])} lines; "
      f"median deviation from the exact grid {dev(r2a['sigma_mb']):.2f}%")"""))

cells.append(md("""### 2.2 Shot noise

On hardware each C(tₖ) is estimated from a finite number of Hadamard-test shots. Pass `shots=` (per time point and per real or imaginary part); reuse the exact C(t) with `C=` to avoid re-running the evolution."""))

cells.append(code("""for shots in (10**3, 10**4, 10**5):
    noisy = route2a_time_domain(grid, b, e1, W, shots=shots, rng=rng, C=r2a["C"])
    total = 2 * r2a["n_time_points"] * shots
    print(f"{shots:>7} shots per point ({total:.1e} in all): median deviation {dev(noisy['sigma_mb']):.2f}%")"""))

cells.append(md("""### 2.3 Route 2b, unitary Krylov diagonalization

Krylov diagonalization uses the same C(t), but only at 2K + 2 points spaced τ apart. The overlap matrices of the time-evolved states |φₖ⟩ = U(kτ)|b⟩ are Toeplitz in C, and a small generalized eigenproblem gives Ritz energies and weights. With K = 300 and τ = 0.2 the longest evolution is 120, twenty times shorter than in route 2a, but noise is amplified."""))

cells.append(code("""r2b = route2b_krylov(grid, b, e1, W, tau=0.2, K=300)
print(f"route 2b noiseless: longest evolution {r2b['longest_time']:.0f} a.u., median deviation {dev(r2b['sigma_mb']):.2f}%")
for shots in (10**5, 10**6, 10**7):
    print(f"route 2b, {shots:.0e} shots per point: {dev(route2b_krylov(grid, b, e1, W, shots=shots, rng=rng)['sigma_mb']):.2f}%")

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.semilogy(W, exact, "k", lw=1.8, label="exact, 7-qubit grid")
ax.semilogy(W, r2a["sigma_mb"], lw=1, label="route 2a")
ax.semilogy(W, r2b["sigma_mb"], ls=":", lw=1.4, label="route 2b")
ax.set(xlabel="photon energy (eV)", ylabel="cross section (Mb)", title="Free H, 0.5 eV FWHM, noiseless")
ax.legend(frameon=False, fontsize=8); plt.show()"""))

cells.append(md("""## 3. Route 1: a VQE bound state with the exact continuum

Route 1 asks how errors in a quantum-prepared bound state propagate into the cross section. The 1s orbital is found by VQE in a small Gaussian basis on 4 qubits and combined with the exact continuum. For free H the exact continuum is the analytic one; we evaluate the dipole integral against an exact Coulomb wave by building it on a large box."""))

cells.append(code("""from quantum_photoionization import gaussian_basis, vqd
from quantum_photoionization.vqe import basis_hamiltonian, ansatz_state, gate_list

rf = np.linspace(1e-3, 30, 30000); drf = rf[1] - rf[0]
nq, reps = 4, 5
Hm, phi = basis_hamiltonian(gaussian_basis(rf, 2**nq), -1 / rf, drf, nq)     # 16 x 16 matrix on 4 qubits
(e_vqe, theta), = vqd(Hm, nq, reps, starts=6)
psi = ansatz_state(theta, nq, gate_list(nq, reps)[0])[: phi.shape[0]]
u_vqe = psi @ phi; u_vqe *= np.sign(u_vqe @ (2 * rf * np.exp(-rf)))
print(f"VQE energy {e_vqe:.8f} Ha; exact energy of the basis {np.linalg.eigvalsh(Hm)[0]:.8f} Ha; exact H -0.5 Ha")
fid = (np.trapezoid(u_vqe * 2 * rf * np.exp(-rf), rf))**2
print(f"state infidelity against the exact 1s: {1 - fid:.1e}")

# Cross section with the exact continuum: use a 12-qubit, 600-bohr grid as the continuum
big = SineDVR(12, 600.0, lambda x: -1 / x)
Wq = np.arange(16.0, 60.0, 1.0)
s_vqe = continuum_cross_section(*big.exact_lines(big.dipole_state(rf, u_vqe)), np.linalg.norm(big.dipole_state(rf, u_vqe))**2, e_vqe, Wq) * AU_TO_MB
print(f"route 1 cross section vs analytic, 16-60 eV: max deviation {100*np.max(np.abs(s_vqe/hydrogen_sigma_mb(Wq)-1)):.1f}%")"""))

cells.append(md("""With exact gradients, VQE reaches the exact energy of its basis, and the cross-section error is the basis error alone. Add shot noise with `measurement_groups` / `sampled_energy` and minimize with `spsa` (in `quantum_photoionization.vqe`). In our tests, chemical accuracy in the energy still left the cross section 20–47% off. A ~5% cross section needs state infidelities of 10⁻⁴ (free H) to 10⁻⁵ (H@C60)."""))

cells.append(md("""## 4. Route 2c: variational linear response

In the frequency domain the broadened spectrum follows from one linear system per photon energy,

$$\\big(H - \\varepsilon_{1s} - \\omega - i\\eta\\big)|x\\rangle = |b\\rangle, \\qquad \\sigma_\\Gamma(\\omega) \\propto \\omega\\, \\mathrm{Im}\\langle b|x\\rangle, \\quad \\eta = \\Gamma/2 .$$

`response_scan` solves it variationally with a hardware-efficient ansatz, warm-starting each energy from the previous one. The condition number of A controls the accuracy, and it grows as the broadening narrows. Here we use 4 qubits to keep it fast."""))

cells.append(code("""from quantum_photoionization import response_scan
g4 = SineDVR(4, 30.0, lambda x: -1 / x)
b4 = g4.dipole_state(r, u1s)
for fwhm in (4.0, 1.0):
    rows = response_scan(g4, b4, e1, [20.0, 30.0, 40.0], fwhm, layers=6, maxiter=1500, rng=rng)
    for row in rows:
        print(f"FWHM {fwhm} eV, {row['photon_ev']:.0f} eV: condition number {row['cond']:6.0f}, "
              f"Im<b|x> variational {row['im_var']:.4f} vs exact {row['im_exact']:.4f} "
              f"({100*abs(row['im_var']/row['im_exact']-1):.2f}%)")"""))

cells.append(md("""## 5. H@C60 in the self-consistent LDA potential

From here on we need `atoms_at_fullerene`. `h_and_h_at_c60` runs the self-consistent LDA+SIC ground states of free H, the empty C60 jellium cage and H@C60 (241 electrons). `OneElectronSystem` picks out the H 1s orbital, its potential and the exact continuum solver."""))

cells.append(code("""from quantum_photoionization.fullerene import h_and_h_at_c60, OneElectronSystem
gs = h_and_h_at_c60(workdir="tutorial_runs")              # three SCF runs, a few seconds each
H, HC = OneElectronSystem(gs["H"]), OneElectronSystem(gs["H@C60"])
print(f"H 1s: free H {H.e1 * HARTREE_EV:.4f} eV, H@C60 {HC.e1 * HARTREE_EV:.4f} eV")"""))

cells.append(md("""The cage structures the continuum, so H@C60 needs a larger box: 7 qubits and R = 60 bohr. `broadened_reference` gives the exact continuum with the same 0.5 eV broadening."""))

cells.append(code("""Wc = np.arange(12.0, 60.0, 0.1)
gc = HC.dvr(7, 60.0)
bc = gc.dipole_state(HC.r, HC.u)
ref_c = HC.broadened_reference(Wc)
grid_c = exact_grid_cross_section(gc, bc, HC.e1, Wc)
q2a_c = route2a_time_domain(gc, bc, HC.e1, Wc)["sigma_mb"]
band = (Wc >= 13) & (Wc <= 60)
m = lambda s, t: 100 * np.median(np.abs(s[band] / t[band] - 1))
print(f"route 2a vs exact grid {m(q2a_c, grid_c):.2f}%;  grid vs exact continuum {m(grid_c, ref_c):.1f}% (the 7-qubit box error)")

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.semilogy(Wc, ref_c, "k", lw=1.8, label="exact continuum")
ax.semilogy(Wc, grid_c, color="0.55", ls="--", label="exact, 7-qubit grid")
ax.semilogy(Wc, q2a_c, lw=1, label="route 2a")
ax.set(xlabel="photon energy (eV)", ylabel="cross section (Mb)", title="H@C60 (LDA), 0.5 eV FWHM")
ax.legend(frameon=False, fontsize=8); plt.show()"""))

cells.append(md("""## 6. The C60 plasmon through the TDLDA cage field

In TDLDA, the photon field acting on H 1s is screened by the 240 cage electrons: z → V_scf(r, ω). The cage response is computed classically; the quantum computer only treats the photoelectron.

Because V_scf depends on ω, the initial state does too. The states at all energies are compressed into 8 principal states, and a quantum computer measures their 64 correlation functions once. The cross section at every energy then follows classically.

We use a 0.1 eV photon-energy grid, as in the paper, so that the narrow resonances below 30 eV are resolved. The TDLDA solve takes about 1.5 s per energy, so this cell runs for about 17 minutes; set the step to 0.5 or 1 eV for a quick look."""))

cells.append(code("""from quantum_photoionization import cage_field_cross_section, exact_cage_field_cross_section
Ev = np.arange(12.0, 80.0001, 0.1)                           # photon energies (eV); 681 TDLDA solves
r2, field = HC.tdlda_field(Ev)                                # classical TDLDA screened field
td = HC.tdlda_cross_section(Ev, field)                        # classical TDLDA H 1s cross section
Phi = np.array([gc.dipole_state(HC.r, HC.u, np.interp(HC.r, r2, f.real, right=0) + 1j * np.interp(HC.r, r2, f.imag, right=0))
                for f in field]).T                            # V_scf(omega) P_1s on the grid, one column per energy
q = cage_field_cross_section(gc, Phi, Ev, HC.e1, occ=HC.occ, rank=8, t_max=2400.0)
free = H.exact_cross_section(Ev) * AU_TO_MB
print(f"rank-8 truncation error {q['truncation']:.1e}; {q['n_correlation_functions']} correlation functions")
for lo, hi in ((13.7, 30), (30, 50), (50, 80)):
    s = (Ev >= lo) & (Ev <= hi)
    print(f"H@C60 / free H, {lo}-{hi} eV: classical TDLDA {np.median(td[s]/free[s]):.2f}, quantum + cage field {np.median(q['sigma_mb'][s]/free[s]):.2f}")

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.semilogy(Ev, td, "k", lw=1, label="H@C60, classical TDLDA")
ax.semilogy(Ev, q["sigma_mb"], lw=1, label="H@C60, quantum + cage field")
ax.semilogy(Ev[free > 0], free[free > 0], color="0.55", ls="--", label="free H")
ax.set(xlabel="photon energy (eV)", ylabel="H 1s cross section (Mb)", title="Plasmon-driven enhancement (unbroadened, 0.1 eV grid)")
ax.legend(frameon=False, fontsize=8); plt.show()"""))

cells.append(md("""Below 30 eV the plasmon raises the H 1s cross section several-fold; above the plasmon it falls below the free-atom value. The quantum calculation reproduces both. The narrow resonances below 30 eV, which a coarse grid only samples, are resolved here and reproduced by the quantum calculation. The remaining difference from classical TDLDA is the 7-qubit box error."""))

cells.append(md("""## 7. Route 3: correlated excitations in an H + plasmon model

Route 3 tests correlation beyond TDLDA. Three qubits hold H 1s and seven Lanczos pseudo-states of the H@C60 p continuum; one qubit holds a two-level plasmon mode, fitted to the TDLDA screening factor. VQE finds the correlated ground state, and qEOM gives the excitation spectrum. TDA and qEOM on the uncorrelated reference show what ground-state correlation contributes."""))

cells.append(code("""from scipy.ndimage import median_filter
from quantum_photoionization import PlasmonToyModel, fit_plasmon_mode, lanczos_pseudostates

wgt = np.abs(np.interp(r2, HC.r, HC.u)); wgt /= wgt.sum()
screen = np.array([np.sum(wgt * r2 * f) / np.sum(wgt * r2**2) for f in field])        # V_scf / r near the centre
mode = fit_plasmon_mode(Ev, median_filter(screen.real, 31) + 1j * median_filter(screen.imag, 31))
e_n, U = gc.eigen(); occ_p = U[:, e_n < HC.e1]                                           # occupied cage p levels
eps, z = lanczos_pseudostates(gc.H, bc - occ_p @ (occ_p.T @ bc), 7)
toy = PlasmonToyModel(HC.e1, eps, z, mode["omega"], mode["dipole"], mode["kappa"])
print(f"plasmon {mode['omega']*HARTREE_EV:.1f} eV, strength {mode['strength']:.0f}, coupling {mode['kappa']*HARTREE_EV:.2f} eV; {toy.n_qubits} qubits")

(e_vqe, th), = vqd(toy.H, toy.n_qubits, 4, starts=6)
psi = ansatz_state(th, toy.n_qubits, gate_list(toy.n_qubits, 4)[0])
e0, _ = toy.ground_state()
print(f"VQE ground energy error {abs(e_vqe - e0):.1e} Ha; correlation energy {1000*(e0 - toy.reference @ toy.H @ toy.reference):.2f} mHa")
ex = toy.exact_spectrum(); bright = ex[ex[:, 1] > 1e-3][:3]
for name, spec in (("exact", bright), ("qEOM on VQE", toy.qeom(psi)), ("qEOM on reference", toy.qeom(toy.reference)),
                   ("TDA", toy.qeom(toy.reference, tda=True))):
    sel = [spec[np.argmin(np.abs(spec[:, 0] - e))] for e in bright[:, 0]]
    print(f"{name:18s}", "  ".join(f"{e:6.2f} eV: {f:8.3f}" for e, f in sel))"""))

cells.append(md("""qEOM on the VQE ground state reproduces exact diagonalization. TDA misses the line strengths, and qEOM on the uncorrelated reference shifts the lines. The H line below the plasmon is screened and the one above it enhanced: the TDLDA mechanism of part 6, in miniature."""))

cells.append(md("""## 8. Gate counts

`quantum_photoionization.circuits` builds the circuits in Qiskit and counts CNOTs after transpiling to a CNOT + single-qubit basis. One controlled split-operator step costs two (n+1)-qubit QFTs and two (n+1)-qubit diagonals."""))

cells.append(code("""try:
    from quantum_photoionization.circuits import route_resources, real_amplitudes_cx
    res = route_resources(7)
    print(f"QFT on 8 qubits: {res['qft']} CNOTs; 8-qubit diagonal: {res['diagonal']}; controlled step: {res['step']}")
    print(f"deepest route 2a circuit: {res['route2a_max']:.1e} CNOTs; route 2b: {res['route2b_max']:.1e}; "
          f"route 1 ansatz (4 qubits, 5 reps): {real_amplitudes_cx(4, 5)}")
except ImportError:
    print("install qiskit for gate counts: pip install qiskit")"""))

cells.append(md("""## Where to go next

- **Paper results:** `examples/reproduce_paper.py` runs every route at production settings (about 1.5 h; `--quick` for a few minutes).
- **Convergence:** change the qubit number and box radius in `SineDVR` (or `OneElectronSystem.dvr`) to see the discretization error shrink.
- **Other atoms:** any potential works. `SineDVR` takes any V(r), and `OneElectronSystem` works with other atoms_at_fullerene ground states whose photoelectron starts from a singly occupied s level.
- **Limits:** one active electron in routes 1 and 2; shot noise only, with no gate errors; the circuits of routes 2a and 2b are far beyond present hardware."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "notebooks/tutorial.ipynb")
print("wrote notebooks/tutorial.ipynb with", len(cells), "cells")
