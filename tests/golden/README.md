# Reference values

`tests/test_golden.py` compares every file of `data/` with the file of the same name
here. The references are fixed: no script of this repository writes them. They have the
same keys and shapes as the files the experiment scripts write, and

    python scripts/plot_figures.py --data tests/golden

draws the 28 panels from them.

## Conventions

- **NaN** marks an entry without a reference value (a chain of sectors that stopped
  earlier); the test skips it.
- **`route`** applies the fallback rule of this code (an eigenvalue of Sigma in
  [1e-14, 1e-12) lambda_max) to the eigenvalues of the reference Sigma.
- **`D`** (truncation degree in `dt_sweep.npz`) depends on the truncation rule and
  is not compared.
- **Sigma^+ cutoff.** The references keep eigenvalues above 1e-10 lambda_max at the
  reference point, for the system sizes, the reset reservoir and the IPCs, and above
  1e-14 lambda_max elsewhere; the code uses 1e-14 everywhere. Every kept eigenvalue lies far from both cutoffs, so the
  capacities do not depend on the choice.

## Tolerances

| Quantity | Tolerance |
|---|---|
| R, R_O, route, other integers and strings | equality |
| spr(T), trajectory scores | 1e-6 absolute |
| means, standard deviations, profiles, classes, C_O, C_Xi, R_Xi, IPCs | 1e-6 relative, 1e-4 at factor-route points |
| Kernel, Individual (NARMA) | 1e-5 relative |
| parameter grids | 1e-12 relative |
| kappa; eps2 | 1e-3 relative (eps2: absolute floor 1e-9) |
| Chebyshev error | within a factor 2 |

A relative tolerance rtol bounds |data - reference| by rtol (|reference| + max|reference|),
the maximum taken over the array: every capacity is a trace against the same Sigma^+, so
its rounding error scales with the largest one. This matters at the ill-conditioned
points of the closed-form route (kappa(Sigma) up to 1e12 near dt = 8), where the last
class of Fig. 11, R minus the other classes, differs from the reference by 2e-5.
