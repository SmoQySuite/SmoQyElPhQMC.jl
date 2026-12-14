# Tests for the pseudo-fermion field calculator, using the 3×2 square lattice models of DerivativeSetup.
# With A = M⋅Λ, the pseudo-fermion fields are sampled as Φ = Aᵀ⋅R, and the fermionic action is
# Sf = Φᵀ⋅[Aᵀ⋅A]⁻¹⋅Φ, so immediately after sampling Sf = |R|².
@testsnippet PFFSetup begin

    using SmoQyElPhQMC: sample_pseudofermion_fields!, calculate_fermionic_action!, calculate_derivative_fermionic_action!

    # model with both Holstein and SSH couplings, its fermion determinant matrix with a tight
    # conjugate gradient tolerance, and a pseudo-fermion field calculator
    function build_pff(FDM; complex_hoppings)
        tight_binding_parameters, electron_phonon_parameters = build_model(
            complex_hoppings = complex_hoppings, holstein = true, ssh = true
        )
        fdm = FDM(fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters), tol = 1e-13)
        pff = PFFCalculator(electron_phonon_parameters, fdm)
        return tight_binding_parameters, electron_phonon_parameters, fdm, pff
    end
end

@testitem "Fermionic action equals |R|² after sampling the pseudo-fermion fields" tags=[:unit] setup=[DerivativeSetup, PFFSetup] begin

    for complex_hoppings in (false, true), FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        _, electron_phonon_parameters, fdm, pff = build_pff(FDM, complex_hoppings = complex_hoppings)
        rng = Xoshiro(1)
        R2 = sample_pseudofermion_fields!(pff, electron_phonon_parameters, fdm, rng)
        Sf, iters, ϵ = calculate_fermionic_action!(pff, electron_phonon_parameters, fdm, I, rng)
        @test Sf ≈ R2 rtol = 1e-10
    end
end

@testitem "Fermionic action derivative matches finite differences" tags=[:unit] setup=[DerivativeSetup, PFFSetup] begin

    for complex_hoppings in (false, true), FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        tight_binding_parameters, electron_phonon_parameters, fdm, pff = build_pff(FDM, complex_hoppings = complex_hoppings)
        rng = Xoshiro(1)
        sample_pseudofermion_fields!(pff, electron_phonon_parameters, fdm, rng)
        x = electron_phonon_parameters.x
        x0 = copy(x)

        # fermionic action for phonon fields x′ and the fixed pseudo-fermion fields
        function Sf(x′)
            x .= x′
            update!(fdm, fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))
            return calculate_fermionic_action!(pff, electron_phonon_parameters, fdm, I, rng)[1]
        end

        h = 1e-4
        fd = zeros(size(x0))
        for k in eachindex(x0)
            xp = copy(x0); xp[k] += h
            xm = copy(x0); xm[k] -= h
            fd[k] = (Sf(xp) - Sf(xm)) / (2h)
        end

        # Sf modifies the phonon fields and the fermion determinant matrix, so reset both to x0
        x .= x0
        update!(fdm, fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))

        # the derivative is added to the output array
        ∂Sf∂x = fill(0.5, size(x0))
        calculate_derivative_fermionic_action!(∂Sf∂x, pff, electron_phonon_parameters, fdm, I, rng)
        @test ∂Sf∂x .- 0.5 ≈ fd rtol = 1e-6
    end
end

@testitem "PFFCalculator rejects spin-dependent electron-phonon couplings" tags=[:errors] setup=[DerivativeSetup] begin

    # chain of 4 sites with spin-dependent Holstein or SSH couplings
    function spin_dependent_model(; holstein::Bool)
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
        model_geometry = ModelGeometry(unit_cell, lu.Lattice(L = [4], periodic = [true]))
        bond = lu.Bond(orbitals = (1,1), displacement = [1])
        add_bond!(model_geometry, bond)
        tight_binding_model = TightBindingModel(
            model_geometry = model_geometry, t_bonds = [bond], t_mean = [1.0], μ = 0.0, ϵ_mean = [0.0]
        )
        electron_phonon_model = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tight_binding_model)
        phonon_id = add_phonon_mode!(
            electron_phonon_model = electron_phonon_model,
            phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0)
        )
        if holstein
            holstein_coupling(α) = HolsteinCoupling(
                model_geometry = model_geometry, phonon_id = phonon_id, orbital_id = 1, displacement = [0], α_mean = α
            )
            add_holstein_coupling!(
                electron_phonon_model = electron_phonon_model,
                holstein_coupling_up = holstein_coupling(1.0),
                holstein_coupling_dn = holstein_coupling(0.5),
                model_geometry = model_geometry
            )
        else
            ssh_coupling(α) = SSHCoupling(
                model_geometry = model_geometry, tight_binding_model = tight_binding_model,
                phonon_ids = (phonon_id, phonon_id), bond = bond, α_mean = α
            )
            add_ssh_coupling!(
                electron_phonon_model = electron_phonon_model,
                tight_binding_model_up = tight_binding_model,
                tight_binding_model_dn = tight_binding_model,
                ssh_coupling_up = ssh_coupling(0.4),
                ssh_coupling_dn = ssh_coupling(0.2)
            )
        end
        rng = Xoshiro(2)
        tight_binding_parameters = TightBindingParameters(tight_binding_model = tight_binding_model, model_geometry = model_geometry, rng = rng)
        electron_phonon_parameters = ElectronPhononParameters(
            β = 0.4, Δτ = 0.1,
            electron_phonon_model = electron_phonon_model,
            tight_binding_parameters = tight_binding_parameters,
            model_geometry = model_geometry, rng = rng
        )
        return tight_binding_parameters, electron_phonon_parameters
    end

    for holstein in (true, false), FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        tight_binding_parameters, electron_phonon_parameters = spin_dependent_model(holstein = holstein)
        fdm = FDM(fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))
        @test_throws ArgumentError PFFCalculator(electron_phonon_parameters, fdm)
    end
end
