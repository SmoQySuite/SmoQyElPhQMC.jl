# Tests for the EFA-PFF-HMC update, using the 3×2 square lattice models of DerivativeSetup.
# After an update, the fermion path integral and fermion determinant matrix must reflect the
# phonon fields, whether the update was accepted or rejected.
@testsnippet HMCSetup begin

    # model with both Holstein and SSH couplings and everything needed to perform an HMC update
    function build_hmc(FDM; complex_hoppings)
        tight_binding_parameters, electron_phonon_parameters = build_model(
            complex_hoppings = complex_hoppings, holstein = true, ssh = true
        )
        fermion_path_integral = fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters)
        fdm = FDM(fermion_path_integral, tol = 1e-10)
        pff = PFFCalculator(electron_phonon_parameters, fdm)
        hmc_updater = EFAPFFHMCUpdater(electron_phonon_parameters = electron_phonon_parameters, Nt = 10)
        return tight_binding_parameters, electron_phonon_parameters, fermion_path_integral, fdm, pff, hmc_updater
    end

    # M⋅v for a fixed random vector v, to compare fermion determinant matrices
    function M_times_random(fdm)
        v = randn(Xoshiro(0), ComplexF64, size(fdm.expnΔτV))
        w = similar(v)
        mul_M!(w, fdm, v)
        return w
    end
end

@testitem "EFA-PFF-HMC update keeps the fermion path integral consistent with the phonon fields" tags=[:unit] setup=[DerivativeSetup, HMCSetup] begin

    for complex_hoppings in (false, true), FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        tight_binding_parameters, electron_phonon_parameters, fermion_path_integral, fdm, pff, hmc_updater = build_hmc(
            FDM, complex_hoppings = complex_hoppings
        )
        # a small time step, so the update is accepted
        accepted, iters = hmc_update!(
            electron_phonon_parameters, hmc_updater,
            fermion_path_integral = fermion_path_integral, fermion_det_matrix = fdm,
            pff_calculator = pff, rng = Xoshiro(3), Δt = 0.02
        )
        @test accepted
        @test iters > 0

        # compare against the fermion path integral and fermion determinant matrix built from scratch
        fresh_path_integral = fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters)
        @test fermion_path_integral.t ≈ fresh_path_integral.t rtol = 1e-12
        @test fermion_path_integral.V ≈ fresh_path_integral.V rtol = 1e-12
        @test M_times_random(fdm) ≈ M_times_random(FDM(fresh_path_integral)) rtol = 1e-12
    end
end

@testitem "Rejected EFA-PFF-HMC update with diverging phonon fields restores the initial state" tags=[:unit] setup=[DerivativeSetup, HMCSetup] begin

    for complex_hoppings in (false, true), FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        tight_binding_parameters, electron_phonon_parameters, fermion_path_integral, fdm, pff, hmc_updater = build_hmc(
            FDM, complex_hoppings = complex_hoppings
        )
        x0 = copy(electron_phonon_parameters.x)
        t0 = copy(fermion_path_integral.t)
        V0 = copy(fermion_path_integral.V)
        Mv0 = M_times_random(fdm)

        # a time step so large that the phonon fields diverge, which warns about the numerical failure
        accepted, iters = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            hmc_update!(
                electron_phonon_parameters, hmc_updater,
                fermion_path_integral = fermion_path_integral, fermion_det_matrix = fdm,
                pff_calculator = pff, rng = Xoshiro(3), Δt = 2.0
            )
        end
        @test !accepted
        @test electron_phonon_parameters.x == x0
        @test fermion_path_integral.t == t0
        @test fermion_path_integral.V == V0
        @test M_times_random(fdm) == Mv0
    end
end
