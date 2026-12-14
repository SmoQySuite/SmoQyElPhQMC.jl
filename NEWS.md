# SmoQyElPhQMC.jl Release Notes

This file records the notable changes in each release of SmoQyElPhQMC.jl, starting with v1.1.0.
Release notes for earlier versions are available on the
[GitHub releases page](https://github.com/SmoQySuite/SmoQyElPhQMC.jl/releases).

## v1.1.0

This release adds support for complex hopping amplitudes, for example from twisted boundary conditions or magnetic fields, and fixes a large number of bugs, several of which affect measured values. Please read the sections on behaviour changes and on fixes that change measurement results before upgrading existing simulations.

### Requirements

- Updated minimum versions of the dependencies: SmoQyDQMC 2.1.1, JDQMCFramework 1.3.1, JDQMCMeasurements 1.10, Checkerboard 1.3, LatticeUtilities 2.1, MuTuner 1.3 and SmoQyKPMCore 0.2.1.
- The unused CircularArrays and TestItemRunner dependencies were removed.

### New features

- **Complex hopping amplitudes** are now supported throughout: `FermionDetMatrix`, `KPMPreconditioner`, `GreensEstimator`, the EFA-PFF-HMC, reflection, swap and radial updates, `make_measurements!` and `update_chemical_potential!`. Previously, a `FermionPathIntegral` with complex hoppings matched no method, threw a `MethodError`, or built the preconditioner from the conjugated hoppings.
- `make_measurements!` now supports the `greens_tautau` correlation, standard and composite, estimated from the equal-time Green's function.
- `ldiv!` for a `FermionDetMatrix` accepts an `update_preconditioner` keyword, `true` by default, so the preconditioner can be updated once and reused for several right-hand sides.
- The `KPMPreconditioner` now only requires finite eigenvalue bounds with 0 < ϵ_min < ϵ_max, rather than 0 < ϵ_min < 1 < ϵ_max < 2, and warns when invalid bounds disable it.

### Changes that may affect existing scripts

- **Correlation measurements that SmoQyElPhQMC does not support now throw an `ArgumentError`** in `make_measurements!`. Previously they were silently left at zero.
- **`GreensEstimator` requires `Nrv ≥ 2`** and throws an `ArgumentError` otherwise. The correlation estimators average over pairs of distinct random vectors, so `Nrv = 1` gave NaN.
- **`PFFCalculator` rejects spin-dependent electron-phonon couplings** with an `ArgumentError`. Previously, only the spin-up Holstein and SSH couplings were used, and the spin-down couplings were silently ignored.
- `EFAPFFHMCUpdater` gains the hopping type as its first type parameter, as it now stores copies of the hoppings and on-site energies to restore when an update is rejected.
- Invalid array sizes in the checkerboard multiplications, the Holstein shift matrix and `reshaped` now throw a `DimensionMismatch` rather than reading out of bounds.

### Fixes that change measurement results

Results from earlier versions for the following quantities may be wrong and should be recomputed.

- **Green's function:** the standard `greens` correlation measured G(pair[1]|pair[2]) rather than G(pair[2]|pair[1]), transposing it relative to SmoQyDQMC and to the composite measurement. This changes the results for pairs of different orbitals.
- **Current correlations:** two of the equal-spin exchange terms used the wrong orbitals, so the current correlations were wrong for models with more than one orbital per unit cell.
- **Current correlations at τ = 0 and τ = β:** the boundary terms of the weighted Green's function contractions evaluated the hopping amplitudes at the wrong sites. This biased the current correlations at these two imaginary times whenever the hoppings vary in space or imaginary time, for example with SSH couplings.
- **Hopping energies:** the bare and total hopping energies were divided by the number of sites rather than the number of bonds, so they were too small by a factor of the number of orbitals per unit cell.
- **Double occupancy:** the per-orbital double occupancy was too small by a factor of the number of orbitals per unit cell.
- **Holstein energy:** the cubic coupling α₃ multiplied X² rather than X³, and displaced Holstein couplings used the density on the phonon's own site rather than on the site the coupling acts on.

### Other bug fixes

- **Default keyword arguments:** calling the updates, the fermionic action and force, or `make_measurements!` without explicit `tol` and `maxiter` threw a `FieldError`. The default `maxiter` of `ConjugateGradientSolver` also referred to an undefined variable.
- **Diverging HMC trajectories:** a rejected EFA-PFF-HMC update whose trajectory diverged filled the hoppings and on-site energies with NaN, which ruined the rest of the simulation. They are now restored from copies, and updates with a non-finite energy change are rejected.
- **Holstein force:** for a `SymFermionDetMatrix` without SSH couplings, the Holstein force was inexact (about 0.5% relative error at Δτ = 0.1). Sampling was unaffected, but the HMC acceptance rate was reduced.
- **`AsymKPMPreconditioner`:** the preconditioner was not Hermitian, as conjugate gradient requires.
- **Float32:** `FourierTransformer`, the EFA-PFF-HMC update and the fermionic force now work with `Float32` phonon fields.
- **Conjugate gradient:** `cg_solve!` returns zero immediately for a zero right-hand side.

### Performance

- `update_greens_estimator!` updates the preconditioner once per call, rather than once per random vector, and starts each solve from zero, which needs about 3–7% fewer conjugate gradient iterations.
- The G(Δ,Δ)⋅G(0,0) contraction uses 2⋅Nrv − 1 FFTs in total, rather than three per pair of random vectors.
- The double occupancy measurement is about 15–45 times faster.
- The `KPMPreconditioner` no longer allocates memory when applied.

### Documentation

- Documented the `GreensEstimator`, the correlation measurements, `make_measurements!` and `update_chemical_potential!`, including the conventions and Wick decompositions they use.
- The density tuning tutorial passes `update_greens_estimator = false` to `update_chemical_potential!`, reusing the Green's function estimate just made by `make_measurements!` rather than repeating the linear solves on every measurement step.
- The home page cites the article introducing the algorithm and lists it in a References section.
- Added this Release Notes page.
- Fixed many docstrings, comments and typos throughout the source code, tutorials and documentation.
