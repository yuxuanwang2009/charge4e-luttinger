# Compressibility of the lattice SYK$_{4e}$ model

Code and data for the compressibility check in "Luttinger relation in weak- and strong-coupling charge-4e superconductors" by Y. Wang and N. V. Gnezdilov.

The homogeneous large-N solution of the lattice SYK_4e model is solved at fixed density
n = 0.5268757 (both spins), hopping t = 0.025 J, beta J = 1200, a 60x60 lattice and 8192
fermionic Matsubara frequencies, warm-started in Delta_4e. The compressibility is the centred
difference d mu/d n from solves at n +/- 0.002.

| file | content |
|---|---|
| `syk4e_solver.py` | self-consistent Schwinger-Dyson solver for the lattice model |
| `compressibility.py` | warm-started fixed-density chains, `python compressibility.py <chain> <outdir>`; chains `r1_m2`, `r1_0`, `r1_p2` give n - 0.002, n, n + 0.002 |
| `analyze.py` | centred differences and summary from the chain outputs |
| `compressibility_n0527.json` | d mu/d n against Delta_4e (units of J), plus a check at beta J = 2400 |
| `plot_compressibility.py` | draws `compressibility.pdf` / `.png` from the JSON |
| `companion_note.pdf` | companion note on the Luttinger correction in the non-Fermi-liquid window (Ref. [50] of the paper) |
| `eq39_first_correction_note.pdf` | note on the first correction to Eq. (39) and the lattice Fermi volume at long windows |
| `fast_solver/` | faster C++ (DLR) solver for the same lattice model, with build script and README |

Requirements: Python 3, numpy, scipy, matplotlib.
