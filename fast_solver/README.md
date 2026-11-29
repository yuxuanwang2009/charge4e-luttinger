# Fast lattice SYK$_{4e}$ solver (C++)

A faster solver for the same lattice SYK$_{4e}$ model as `../syk4e_solver.py`:
$G(i\omega,\mathbf k)=1/(i\omega+\mu-\epsilon_{\mathbf k}-\Sigma(i\omega,\mathbf k))$, $\epsilon_{\mathbf k}=-2t(\cos k_x+\cos k_y)$,
$\Sigma(\tau,\mathbf r)=-J^2G(\tau,\mathbf r)^2G(-\tau,\mathbf r)-\Delta_{4e}^2G(-\tau,\mathbf r)^3$, on an $L\times L$ torus, in units of $J$;
$n$ counts both spins. Imaginary time and frequency use the discrete Lehmann representation (DLR); momentum sums run
on the irreducible 1/8 wedge of the square lattice, and all transforms are BLAS-3 calls.

The code in the top-level directory is the code behind the compressibility check of the paper. This directory adds
the faster solver and does not replace it.

## Build

    ./build.sh            # needs g++ with OpenMP and OpenBLAS; set BLAS=... to point at another BLAS

## Run

    OMP_NUM_THREADS=8 ./syk4e_dlr_fast_v2 t beta n0 dn L wmax eps tol mix D1 [D2 ...]

`t` hopping, `beta` inverse temperature, `n0` target density (both spins), `dn` density step for the
compressibility, `L` linear lattice size, `wmax` and `eps` DLR cutoff and accuracy, `tol` convergence tolerance,
`mix` mixing parameter, `D1 D2 ...` values of $\Delta_{4e}$, solved in sequence with warm starts. One JSON line per
$\Delta_{4e}$ is written to stdout. The solver anneals in $\beta$ and ends at the target $\beta$.

Options are environment variables: `SYK_ABORT`, `SYK_AF`, `SYK_AMIN`, `SYK_AREG`, `SYK_ARESET`, `SYK_COLD`, `SYK_DUMP`, `SYK_FMU`, `SYK_FMU_NTOL`, `SYK_GRID`, `SYK_JAC`, `SYK_JACEPS`, `SYK_JACOUT`, `SYK_LOAD`, `SYK_MAW`, `SYK_MAXIT`, `SYK_NC`, `SYK_NEWTON`, `SYK_NO`, `SYK_PROJ`, `SYK_SAVE`, `SYK_TEST`, `SYK_TFIX`, `SYK_TMU`, `SYK_VERBOSE`. Examples: `SYK_SAVE`/`SYK_LOAD` write and read converged states (saved files
carry their DLR grid and are resampled on load; the residual of the loaded state is printed), `SYK_FMU_NTOL` sets the
density tolerance of the fixed-$\mu$ loop (use `1e-10` for agreement to about $10^{-9}$ in $I_2$), `SYK_TEST=1` checks
the free density and $G(\tau)$ against exact values, `SYK_VERBOSE=1` prints progress.

## Validation

Against the earlier C++ DLR solver on the same machine: $V_{\rm FS}$, $I_2$ and $\mu$ agree to $10^{-11}$-$5\times10^{-9}$
in the reference runs ($L_{\rm log}$ = 8.8 and 10.15 windows, with and without $\Delta_{4e}$), at 4-9 times the speed on
one core.
