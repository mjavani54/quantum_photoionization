#!/usr/bin/env python3
"""Reproduce the main results for H and H@C60 with every quantum route (simulated).

    python examples/reproduce_paper.py            # about 1.5 h on 4 cores
    python examples/reproduce_paper.py --quick    # a few minutes: shorter runs, fewer energies

Writes cross_sections.csv, route2c.csv, route3.csv, resources.csv and summary.png into --out.
The route-1 shot-noise study (SPSA) and the convergence scans are not repeated here.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from quantum_photoionization import (PlasmonToyModel, cage_field_cross_section, endohedral_basis,
                                     exact_cage_field_cross_section, exact_grid_cross_section,
                                     fit_plasmon_mode, gaussian_basis, lanczos_pseudostates, response_scan,
                                     route1_vqe, route2a_time_domain, route2b_krylov, vqd)
from quantum_photoionization.constants import HARTREE_EV
from quantum_photoionization.fullerene import OneElectronSystem, h_and_h_at_c60
from quantum_photoionization.vqe import ansatz_state, gate_list

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="paper_out")
ap.add_argument("--quick", action="store_true")
A = ap.parse_args()
out = Path(A.out)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
T2A = 600.0 if A.quick else 2400.0

# ------------------------------------------------------------------ classical model
gs = h_and_h_at_c60(workdir=out / "runs")
sysm = {s: OneElectronSystem(gs[s]) for s in ("H", "H@C60")}
print("H 1s (eV):", {s: round(m.e1 * HARTREE_EV, 4) for s, m in sysm.items()})
W = np.arange(8.0, 80.0001, 0.05)
grids = {"H": sysm["H"].dvr(7, 30.0), "H@C60": sysm["H@C60"].dvr(7, 60.0)}
rows = []


def add(system, quantity, method, w, sig):
    """Append one curve to the long-format table."""
    rows.extend(dict(system=system, quantity=quantity, method=method, photon_eV=a, sigma_Mb=b) for a, b in zip(w, sig))


# ------------------------------------------------------------------ routes 2a, 2b
for s, m in sysm.items():
    g = grids[s]
    b = g.dipole_state(m.r, m.u)
    ref = m.broadened_reference(W)
    curves = {"exact continuum": ref, "7-qubit grid, exact": exact_grid_cross_section(g, b, m.e1, W)}
    r2a = route2a_time_domain(g, b, m.e1, W, t_max=T2A)
    curves["route 2a"] = r2a["sigma_mb"]
    curves["route 2a, 1e5 shots"] = route2a_time_domain(g, b, m.e1, W, t_max=T2A, shots=10**5, rng=rng, C=r2a["C"])["sigma_mb"]
    curves["route 2b"] = route2b_krylov(g, b, m.e1, W)["sigma_mb"]
    curves["route 2b, 1e7 shots"] = route2b_krylov(g, b, m.e1, W, shots=10**7, rng=rng)["sigma_mb"]
    band = (W >= -m.e1 * HARTREE_EV + 1.0) & (W <= 55)
    for k, v in curves.items():
        add(s, "photoabsorption, 0.5 eV FWHM", k, W, v)
        print(f"{s:6s} {k:22s} median deviation from exact continuum to 55 eV: {100 * np.median(np.abs(v[band] / ref[band] - 1)):.2f}%")

# ------------------------------------------------------------------ route 1
wq = np.arange(15.0, 80.01, 0.5)
for s, m in sysm.items():
    exact = m.exact_cross_section(wq)
    for nq, reps in ((4, 5), (5, 9)):
        if s == "H":
            basis, block = gaussian_basis(m.r, 2**nq), None
        else:
            basis = endohedral_basis(m.r, m.dr, gs["C60"].orbitals[0].v, 2**nq)
            block = [gs[s].orbitals[0].u, gs[s].orbitals[1].u]
        res = route1_vqe(m, basis, nq, reps, block=block, starts=3 if A.quick else 6)
        sig = m.exact_cross_section(wq, res["u"], res["energy"])
        add(s, "H 1s photoionization, unbroadened", f"route 1, {nq} qubits", wq, sig * 28.0028)
        print(f"route 1 {s} {nq} qubits: max deviation {100 * np.max(np.abs(sig / exact - 1)):.2f}%")

# ------------------------------------------------------------------ route 2c (5 qubits, free H)
g5 = sysm["H"].dvr(5, 30.0)
b5 = g5.dipole_state(sysm["H"].r, sysm["H"].u)
w2c = np.array([20.0, 45.0]) if A.quick else np.arange(15.0, 61.0, 5.0)
rows2c = []
for fwhm in (2.0, 0.5):
    rows2c += response_scan(g5, b5, sysm["H"].e1, w2c, fwhm, maxiter=300 if A.quick else 3000, rng=rng)
d2c = pd.DataFrame(rows2c)
d2c["rel_err"] = np.abs(d2c.im_var / d2c.im_exact - 1)
d2c.to_csv(out / "route2c.csv", index=False)
print(d2c.groupby("fwhm_ev").rel_err.median())

# ------------------------------------------------------------------ plasmon through the TDLDA cage field
m = sysm["H@C60"]
g = grids["H@C60"]
Ev = np.arange(12.0, 80.0001, 0.5 if A.quick else 0.1)
r2, field = m.tdlda_field(Ev)
td = m.tdlda_cross_section(Ev, field)
Phi = np.array([g.dipole_state(m.r, m.u, np.interp(m.r, r2, field[j].real, right=0.0)
                               + 1j * np.interp(m.r, r2, field[j].imag, right=0.0)) for j in range(len(Ev))]).T
quantum = cage_field_cross_section(g, Phi, Ev, m.e1, occ=m.occ, t_max=2400.0)   # dense H@C60 lines: always 2400
grid_exact = exact_cage_field_cross_section(g, Phi, Ev, m.e1, occ=m.occ)
free = sysm["H"].exact_cross_section(Ev) * 28.0028
add("H@C60", "H 1s with plasmon (TDLDA), unbroadened", "classical TDLDA", Ev, td)
add("H@C60", "H 1s with plasmon (TDLDA), unbroadened", "quantum + cage field", Ev, quantum["sigma_mb"])
add("H@C60", "H 1s with plasmon (TDLDA), unbroadened", "7-qubit grid, exact", Ev, grid_exact)
for lo, hi in ((13.7, 30), (30, 50), (50, 80)):
    band = (Ev >= lo) & (Ev <= hi)
    print(f"H@C60 / free H, {lo}-{hi} eV: TDLDA {np.median(td[band] / free[band]):.2f}, "
          f"quantum {np.median(quantum['sigma_mb'][band] / free[band]):.2f}")

# ------------------------------------------------------------------ route 3 (4-qubit toy)
wgt = np.abs(np.interp(r2, m.r, m.u))
wgt /= wgt.sum()
screen = np.array([np.sum(wgt * r2 * field[j]) / np.sum(wgt * r2**2) for j in range(len(Ev))])
k = 7 if A.quick else 31
mode = fit_plasmon_mode(Ev, median_filter(screen.real, k) + 1j * median_filter(screen.imag, k))
e_n, U = g.eigen()
occ_p = U[:, e_n < m.e1]
b = g.dipole_state(m.r, m.u)
eps, z = lanczos_pseudostates(g.H, b - occ_p @ (occ_p.T @ b), 7)
toy = PlasmonToyModel(m.e1, eps, z, mode["omega"], mode["dipole"], mode["kappa"])
(e_vqe, th), = vqd(toy.H, toy.n_qubits, 4, starts=6)
psi = ansatz_state(th, toy.n_qubits, gate_list(toy.n_qubits, 4)[0])
e0, _ = toy.ground_state()
print(f"route 3: plasmon {mode['omega'] * HARTREE_EV:.2f} eV, F = {mode['strength']:.1f}; VQE error {abs(e_vqe - e0):.1e} Ha")
t3 = []
for name, spec in (("exact", toy.exact_spectrum(6)), ("qEOM on VQE", toy.qeom(psi)),
                   ("qEOM on reference", toy.qeom(toy.reference)), ("TDA", toy.qeom(toy.reference, tda=True))):
    t3 += [dict(method=name, energy_eV=e, strength=f) for e, f in spec[:6]]
pd.DataFrame(t3).to_csv(out / "route3.csv", index=False)

# ------------------------------------------------------------------ resources and outputs
try:
    from quantum_photoionization.circuits import route_resources
    pd.DataFrame([route_resources(7)]).to_csv(out / "resources.csv", index=False)
except ImportError:
    print("qiskit not installed: resources.csv skipped")
pd.DataFrame(rows).to_csv(out / "cross_sections.csv", index=False, float_format="%.6e")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.DataFrame(rows)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
for a, s in zip(axs[:2], ("H", "H@C60")):
    q = d[(d.system == s) & (d.quantity == "photoabsorption, 0.5 eV FWHM")]
    for meth, grp in q.groupby("method", sort=False):
        a.semilogy(grp.photon_eV, grp.sigma_Mb, lw=2 if meth == "exact continuum" else 1, label=meth)
    a.set_title(s, loc="left")
    a.set_xlabel("photon energy (eV)")
    a.set_ylabel("cross section (Mb)")
    a.legend(frameon=False, fontsize=7)
axs[2].semilogy(Ev, td, "k", lw=0.8, label="classical TDLDA")
axs[2].semilogy(Ev, quantum["sigma_mb"], lw=0.8, label="quantum + cage field")
axs[2].semilogy(Ev, free, "--", color="0.5", label="free H")
axs[2].set_title("H@C60 with the plasmon", loc="left")
axs[2].set_xlabel("photon energy (eV)")
axs[2].set_ylabel("H 1s cross section (Mb)")
axs[2].legend(frameon=False, fontsize=7)
fig.savefig(out / "summary.png", dpi=200)
print("wrote", out)
