#!/usr/bin/env python3
"""Free hydrogen on 7 qubits: routes 2a and 2b against the exact grid and the analytic continuum.

Needs only numpy, scipy and matplotlib (no atoms_at_fullerene): the free-H potential -1/r and
1s orbital 2 r exp(-r) are exact. Runs in under a minute.

    python examples/free_h_quickstart.py
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantum_photoionization import (SineDVR, broaden_lines_directly, exact_grid_cross_section,
                                     route2a_time_domain, route2b_krylov)

r = np.linspace(1e-4, 30, 30001)
grid = SineDVR(7, 30.0, lambda x: -1 / x)
b = grid.dipole_state(r, 2 * r * np.exp(-r))
w = np.arange(12.0, 60.0, 0.1)
rng = np.random.default_rng(7)

exact = exact_grid_cross_section(grid, b, -0.5, w)
naive = broaden_lines_directly(*grid.exact_lines(b), np.linalg.norm(b) ** 2, -0.5, w)
r2a = route2a_time_domain(grid, b, -0.5, w)
r2a_shots = route2a_time_domain(grid, b, -0.5, w, shots=10**5, rng=rng, C=r2a["C"])
r2b = route2b_krylov(grid, b, -0.5, w)

band = (w >= 14.5) & (w <= 55)
for name, s in (("plain broadening", naive), ("route 2a", r2a["sigma_mb"]),
                ("route 2a, 1e5 shots", r2a_shots["sigma_mb"]), ("route 2b", r2b["sigma_mb"])):
    print(f"{name:22s} median deviation from the exact grid: {100 * np.median(np.abs(s[band] / exact[band] - 1)):.2f}%")

fig, ax = plt.subplots(figsize=(5, 3.4), layout="constrained")
ax.semilogy(w, exact, "k", lw=2, label="exact, 7-qubit grid")
ax.semilogy(w, naive, color="0.6", ls="--", label="lines broadened directly")
ax.semilogy(w, r2a["sigma_mb"], label="route 2a")
ax.semilogy(w, r2b["sigma_mb"], ls=":", label="route 2b")
ax.set_xlabel("photon energy (eV)")
ax.set_ylabel("cross section (Mb), 0.5 eV FWHM")
ax.legend(frameon=False)
fig.savefig("free_h_quickstart.png", dpi=200)
print("wrote free_h_quickstart.png")
