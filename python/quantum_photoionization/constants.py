"""Physical constants and unit conversions (atomic units unless stated).

The values match those of atoms_at_fullerene, so cross sections computed here and there
agree to the printed digits.
"""

HARTREE_EV = 27.2116
"""Hartree in eV (the value used by atoms_at_fullerene)."""

AU_TO_MB = 28.0028
"""One atomic unit of area (bohr^2) in megabarn."""

C_LIGHT = 137.036
"""Speed of light in atomic units."""

DIPOLE_PREFACTOR = 4.0 * 3.141592653589793**2 / (3.0 * C_LIGHT)
"""4 pi^2 / (3 c): sigma = DIPOLE_PREFACTOR * occ * omega * |<eps p| r |1s>|^2 (energy-normalized)."""
