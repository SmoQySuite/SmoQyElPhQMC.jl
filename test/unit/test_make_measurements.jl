# Tests for making measurements with SmoQyDQMC measurement containers.
@testsnippet MakeMeasurementsSetup begin

    using SmoQyElPhQMC: make_correlation_measurements!, make_composite_correlation_measurements!

    # measurement container with the standard and composite Green's function correlations of the given pairs of
    # orbitals, each pair (ν, η) with the orbital η at τ and ν at time zero
    function greens_measurement_container(model_geometry, pairs; β = 0.4, Δτ = 0.1)
        measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
        for correlation in ("greens", "greens_tautau")
            initialize_correlation_measurements!(
                measurement_container = measurement_container, model_geometry = model_geometry,
                correlation = correlation, pairs = pairs, time_displaced = true
            )
            for (n, pair) in enumerate(pairs)
                initialize_composite_correlation_measurement!(
                    measurement_container = measurement_container, model_geometry = model_geometry,
                    name = "$(correlation)_$n", correlation = correlation, id_pairs = [pair],
                    displacement_vecs = [[0.0, 0.0]], coefficients = [0.7], time_displaced = true
                )
            end
        end
        return measurement_container
    end
end

@testitem "Green's function correlations match a dense reference" tags=[:unit] setup=[GreensSetup, MakeMeasurementsSetup] begin

    # G(a,i+r,τ|b,i,τ) averaged over time slices and unit cells, in the layout (L..., Lτ+1), the same for every τ
    function reference_Gττ(ge, Gm, a, b)
        C = reference_GΔ0(ge, Gm, a, b)
        for l in 2:ge.Lτ+1
            C[:, :, l] .= C[:, :, 1]
        end
        return C
    end

    rng = Xoshiro(26)
    pairs = [(1, 2), (2, 1), (2, 2)]
    for complex_hoppings in (false, true)
        model_geometry, fermion_path_integral, tight_binding_parameters = build_greens_path_integral(norbitals = 2, complex_hoppings = complex_hoppings)
        fdm = SymFermionDetMatrix(fermion_path_integral, tol = 1e-12)
        G = dense_inverse(fdm)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2)
        R = cis.(2π .* rand(rng, ge.V))
        set_random_vectors!(ge, [R R], G)
        Ĝ = (G * R) * R'

        mc = greens_measurement_container(model_geometry, pairs)
        make_correlation_measurements!(mc, ge, model_geometry, tight_binding_parameters, fermion_path_integral)
        make_composite_correlation_measurements!(mc, ge, model_geometry, tight_binding_parameters, fermion_path_integral)

        # the orbital pair[2] is at τ and pair[1] at time zero
        for (n, (b, a)) in enumerate(pairs)
            Gτ0 = reference_GΔ0(ge, Ĝ, a, b)
            Gττ = reference_Gττ(ge, Ĝ, a, b)
            @test mc.time_displaced_correlations["greens"].correlations[n] ≈ Gτ0 atol = 1e-12
            @test mc.time_displaced_correlations["greens_tautau"].correlations[n] ≈ Gττ atol = 1e-12
            @test mc.time_displaced_composite_correlations["greens_$n"].correlations ≈ 0.7 .* Gτ0 atol = 1e-12
            @test mc.time_displaced_composite_correlations["greens_tautau_$n"].correlations ≈ 0.7 .* Gττ atol = 1e-12
        end
    end
end

@testitem "make_measurements! supports real and complex hoppings" tags=[:unit] setup=[GreensSetup, MakeMeasurementsSetup] begin

    for complex_hoppings in (false, true)
        model_geometry, fermion_path_integral, tight_binding_parameters, tight_binding_model = build_greens_path_integral(
            norbitals = 2, complex_hoppings = complex_hoppings
        )

        # electron-phonon parameters of a model without phonons
        electron_phonon_model = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tight_binding_model)
        electron_phonon_parameters = ElectronPhononParameters(
            β = 0.4, Δτ = 0.1, electron_phonon_model = electron_phonon_model,
            tight_binding_parameters = tight_binding_parameters, model_geometry = model_geometry, rng = Xoshiro(1)
        )

        fdm = SymFermionDetMatrix(fermion_path_integral, tol = 1e-10)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2, rng = Xoshiro(2))
        mc = greens_measurement_container(model_geometry, [(1, 2)])
        initialize_measurements!(mc, tight_binding_model)
        initialize_measurements!(mc, electron_phonon_model)

        iters = make_measurements!(
            mc, fdm, ge,
            model_geometry = model_geometry,
            fermion_path_integral = fermion_path_integral,
            tight_binding_parameters = tight_binding_parameters,
            electron_phonon_parameters = electron_phonon_parameters,
            rng = Xoshiro(3)
        )
        @test iters > 0
        @test isfinite(mc.global_measurements["density"]) && real(mc.global_measurements["density"]) > 0
        @test all(isfinite, mc.time_displaced_correlations["greens"].correlations[1])
        @test any(!iszero, mc.time_displaced_correlations["greens"].correlations[1])
    end
end

@testitem "Unsupported correlation measurements throw an ArgumentError" tags=[:errors] setup=[GreensSetup, MakeMeasurementsSetup] begin

    model_geometry, fermion_path_integral, tight_binding_parameters = build_greens_path_integral(norbitals = 2, complex_hoppings = false)
    fdm = SymFermionDetMatrix(fermion_path_integral, tol = 1e-10)
    ge = GreensEstimator(fdm, model_geometry, Nrv = 2)

    # a standard correlation measurement renamed to a correlation that is not supported
    mc = greens_measurement_container(model_geometry, [(1, 2)])
    mc.time_displaced_correlations["not_a_correlation"] = pop!(mc.time_displaced_correlations, "greens")
    @test_throws ArgumentError make_correlation_measurements!(mc, ge, model_geometry, tight_binding_parameters, fermion_path_integral)

    # a composite correlation measurement of a correlation that is not supported
    mc = greens_measurement_container(model_geometry, [(1, 2)])
    container = mc.time_displaced_composite_correlations["greens_1"]
    C = typeof(container)
    mc.time_displaced_composite_correlations["greens_1"] = C(
        (f == :correlation ? "not_a_correlation" : getfield(container, f) for f in fieldnames(C))...
    )
    @test_throws ArgumentError make_composite_correlation_measurements!(mc, ge, model_geometry, tight_binding_parameters, fermion_path_integral)
end
