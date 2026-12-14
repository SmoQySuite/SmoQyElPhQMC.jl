# Tests for updating the chemical potential with a MuTuner chemical potential tuner.
@testitem "update_chemical_potential! updates μ and the fermion determinant matrix" tags=[:unit] setup=[GreensSetup] begin

    using SmoQyElPhQMC: measure_n, measure_Nsqrd
    import SmoQyDQMC.MuTuner as mt

    for complex_hoppings in (false, true), complex_sign_problem in (false, true)
        model_geometry, fpi, tbp = build_greens_path_integral(norbitals = 2, complex_hoppings = complex_hoppings)
        fdm = SymFermionDetMatrix(fpi, tol = 1e-10)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2, rng = Xoshiro(1))

        # two identical tuners, one updated by update_chemical_potential! and one directly
        new_tuner() = mt.init_mutunerlogger(
            target_density = 1.0, inverse_temperature = 0.4, system_size = 12,
            initial_chemical_potential = tbp.μ, complex_sign_problem = complex_sign_problem
        )
        tuner = new_tuner()
        reference_tuner = new_tuner()

        μ′ = tbp.μ
        V′ = copy(fpi.V)

        # reuse the estimate of the GreensEstimator constructor
        n = real(2 * measure_n(ge))
        Nsqrd = real(measure_Nsqrd(ge))
        iters = update_chemical_potential!(
            fdm, ge,
            chemical_potential_tuner = tuner,
            tight_binding_parameters = tbp,
            fermion_path_integral = fpi,
            update_greens_estimator = false
        )
        μ = mt.update!(reference_tuner, n, Nsqrd, 1.0)

        @test iters == 0
        @test tbp.μ ≈ μ
        @test fpi.V ≈ V′ .+ (μ′ - μ)
        @test fdm.expnΔτV ≈ exp.(-fpi.Δτ .* fpi.V')

        # updating the estimator first returns the number of conjugate gradient iterations
        iters = update_chemical_potential!(
            fdm, ge,
            chemical_potential_tuner = tuner,
            tight_binding_parameters = tbp,
            fermion_path_integral = fpi
        )
        @test iters > 0
    end
end
