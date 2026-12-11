# Tests for the reflection, swap and radial updates, using the 3×2 square lattice models of DerivativeSetup.
# After each update the fermion path integral and fermion determinant matrix must reflect the phonon
# fields, whether the update was accepted or rejected.
@testsnippet LocalUpdateSetup begin

    # M⋅v for a fixed random vector v, to compare fermion determinant matrices
    function M_times_random(fdm)
        v = randn(Xoshiro(0), ComplexF64, size(fdm.expnΔτV))
        w = similar(v)
        mul_M!(w, fdm, v)
        return w
    end

    # perform a sequence of updates, checking after each one that the fermion path integral and fermion
    # determinant matrix match ones built from the phonon fields, and that a rejected update leaves the
    # phonon fields unchanged (to within rounding for the radial update, which divides by exp(γ))
    function check_local_update(update!, FDM; complex_hoppings, nupdates = 20)
        tight_binding_parameters, electron_phonon_parameters = build_model(
            complex_hoppings = complex_hoppings, holstein = true, ssh = true
        )
        fermion_path_integral = fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters)
        fdm = FDM(fermion_path_integral, tol = 1e-10)
        pff = PFFCalculator(electron_phonon_parameters, fdm)
        x = electron_phonon_parameters.x
        rng = Xoshiro(5)
        naccepted = 0
        for _ in 1:nupdates
            x0 = copy(x)
            accepted, iters = update!(
                electron_phonon_parameters, pff,
                fermion_path_integral = fermion_path_integral, fermion_det_matrix = fdm, rng = rng
            )
            naccepted += accepted
            @test iters > 0
            if !accepted
                @test x ≈ x0 atol = 1e-14
            end
            fresh_path_integral = fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters)
            @test fermion_path_integral.t ≈ fresh_path_integral.t atol = 1e-12
            @test fermion_path_integral.V ≈ fresh_path_integral.V atol = 1e-12
            @test M_times_random(fdm) ≈ M_times_random(FDM(fresh_path_integral)) rtol = 1e-12
        end
        # both accepted and rejected updates were checked
        @test 0 < naccepted < nupdates
        return nothing
    end
end

@testitem "Reflection update keeps the fermion path integral consistent with the phonon fields" tags=[:unit] setup=[DerivativeSetup, LocalUpdateSetup] begin

    for complex_hoppings in (false, true), FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        check_local_update(reflection_update!, FDM, complex_hoppings = complex_hoppings)
    end
end

@testitem "Swap update keeps the fermion path integral consistent with the phonon fields" tags=[:unit] setup=[DerivativeSetup, LocalUpdateSetup] begin

    for complex_hoppings in (false, true), FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        check_local_update(swap_update!, FDM, complex_hoppings = complex_hoppings)
    end
end

@testitem "Radial update keeps the fermion path integral consistent with the phonon fields" tags=[:unit] setup=[DerivativeSetup, LocalUpdateSetup] begin

    for complex_hoppings in (false, true), FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        check_local_update(radial_update!, FDM, complex_hoppings = complex_hoppings)
    end
end
