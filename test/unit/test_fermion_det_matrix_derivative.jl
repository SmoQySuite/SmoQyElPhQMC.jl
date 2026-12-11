# Models on a 3×2 square lattice with one phonon mode per site, optionally with
#   - a particle-hole symmetric Holstein coupling with α, α₂, α₃ and α₄ all nonzero,
#   - optical SSH couplings on the x bonds (with α, α₂, α₃ and α₄) and on the y bonds,
#   - complex hoppings, which arise from twisted boundary conditions. The twist multiplies each
#     hopping and its SSH couplings by the same phase, so the phase of a hopping is independent of x.
# The derivative ν⋅Re[⟨u|∂M/∂x|v⟩] is compared against central finite differences of
# ν⋅Re[⟨u|M(x)|v⟩], rebuilding the fermion determinant matrix from the phonon fields.
@testsnippet DerivativeSetup begin

    using SmoQyElPhQMC
    using SmoQyElPhQMC: mul_M!, mul_νRe∂M∂x!, update!
    using SmoQyDQMC
    import SmoQyDQMC.LatticeUtilities as lu
    using LinearAlgebra
    using Random

    function build_model(; complex_hoppings::Bool, holstein::Bool, ssh::Bool)

        rng = Xoshiro(11)
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0]])
        model_geometry = ModelGeometry(unit_cell, lu.Lattice(L = [3, 2], periodic = [true, true]))
        bond_x = lu.Bond(orbitals = (1,1), displacement = [1, 0])
        bond_y = lu.Bond(orbitals = (1,1), displacement = [0, 1])
        add_bond!(model_geometry, bond_x)
        add_bond!(model_geometry, bond_y)
        tight_binding_model = TightBindingModel(
            model_geometry = model_geometry,
            t_bonds = [bond_x, bond_y], t_mean = [1.0, 0.8],
            μ = 0.2, ϵ_mean = [0.0],
            η = complex_hoppings ? [0.7, -0.4] : nothing
        )
        electron_phonon_model = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tight_binding_model)
        phonon_id = add_phonon_mode!(
            electron_phonon_model = electron_phonon_model,
            phonon_mode = PhononMode(basis_vec = [0.0, 0.0], Ω_mean = 1.0)
        )
        if holstein
            add_holstein_coupling!(
                electron_phonon_model = electron_phonon_model,
                holstein_coupling = HolsteinCoupling(
                    model_geometry = model_geometry, phonon_id = phonon_id, orbital_id = 1, displacement = [0, 0],
                    α_mean = 1.1, α2_mean = 0.3, α3_mean = 0.2, α4_mean = 0.1, ph_sym_form = true
                ),
                model_geometry = model_geometry
            )
        end
        if ssh
            add_ssh_coupling!(
                electron_phonon_model = electron_phonon_model,
                tight_binding_model = tight_binding_model,
                ssh_coupling = SSHCoupling(
                    model_geometry = model_geometry, tight_binding_model = tight_binding_model,
                    phonon_ids = (phonon_id, phonon_id), bond = bond_x,
                    α_mean = 0.4, α2_mean = 0.1, α3_mean = 0.05, α4_mean = 0.02
                )
            )
            add_ssh_coupling!(
                electron_phonon_model = electron_phonon_model,
                tight_binding_model = tight_binding_model,
                ssh_coupling = SSHCoupling(
                    model_geometry = model_geometry, tight_binding_model = tight_binding_model,
                    phonon_ids = (phonon_id, phonon_id), bond = bond_y, α_mean = 0.3
                )
            )
        end
        tight_binding_parameters = TightBindingParameters(tight_binding_model = tight_binding_model, model_geometry = model_geometry, rng = rng)
        electron_phonon_parameters = ElectronPhononParameters(
            β = 0.6, Δτ = 0.1,
            electron_phonon_model = electron_phonon_model,
            tight_binding_parameters = tight_binding_parameters,
            model_geometry = model_geometry, rng = rng
        )
        electron_phonon_parameters.x .= 0.5 .* randn(rng, size(electron_phonon_parameters.x)...)
        @assert (eltype(tight_binding_parameters.t) <: Complex) == complex_hoppings

        return tight_binding_parameters, electron_phonon_parameters
    end

    # fermion path integral for the current phonon fields
    function fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters)
        (; β, Δτ) = electron_phonon_parameters
        fermion_path_integral = FermionPathIntegral(tight_binding_parameters = tight_binding_parameters, β = β, Δτ = Δτ)
        initialize!(fermion_path_integral, electron_phonon_parameters)
        return fermion_path_integral
    end

    # check ν⋅Re[⟨u|∂M/∂x|v⟩] against finite differences for both forms of the fermion determinant matrix
    function check_derivative(; kwargs...)

        tight_binding_parameters, electron_phonon_parameters = build_model(; kwargs...)
        x = electron_phonon_parameters.x
        x0 = copy(x)
        ν = -2.0
        errors = Float64[]

        for FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)

            fdm = FDM(fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))
            rng = Xoshiro(3)
            u = randn(rng, ComplexF64, size(fdm.expnΔτV))
            v = randn(rng, ComplexF64, size(fdm.expnΔτV))
            w = similar(u)

            # ν⋅Re[⟨u|M(x′)|v⟩]
            function f(x′)
                x .= x′
                update!(fdm, fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))
                mul_M!(w, fdm, v)
                return ν * real(dot(u, w))
            end

            h = 1e-6
            fd = zeros(size(x0))
            for k in eachindex(x0)
                xp = copy(x0); xp[k] += h
                xm = copy(x0); xm[k] -= h
                fd[k] = (f(xp) - f(xm)) / (2h)
            end

            # f modifies the phonon fields and the fermion determinant matrix, so reset both to x0
            # before evaluating the analytic derivative at x0
            x .= x0
            update!(fdm, fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))

            g = zeros(size(x0))
            mul_νRe∂M∂x!(g, ν, u, v, fdm, electron_phonon_parameters)
            push!(errors, maximum(abs, g - fd))
        end

        return errors
    end
end

@testitem "∂M/∂x matches finite differences for Holstein couplings" tags=[:unit] setup=[DerivativeSetup] begin

    @test all(<(1e-7), check_derivative(complex_hoppings = false, holstein = true, ssh = false))
end

@testitem "∂M/∂x matches finite differences for SSH couplings" tags=[:unit] setup=[DerivativeSetup] begin

    @test all(<(1e-7), check_derivative(complex_hoppings = false, holstein = false, ssh = true))
end

@testitem "∂M/∂x matches finite differences for Holstein and SSH couplings" tags=[:unit] setup=[DerivativeSetup] begin

    @test all(<(1e-7), check_derivative(complex_hoppings = false, holstein = true, ssh = true))
end

@testitem "∂M/∂x matches finite differences for complex hoppings" tags=[:unit] setup=[DerivativeSetup] begin

    @test all(<(1e-7), check_derivative(complex_hoppings = true, holstein = true, ssh = false))
    @test all(<(1e-7), check_derivative(complex_hoppings = true, holstein = false, ssh = true))
    @test all(<(1e-7), check_derivative(complex_hoppings = true, holstein = true, ssh = true))
end

@testitem "∂M/∂x is added to the output array" tags=[:unit] setup=[DerivativeSetup] begin

    tight_binding_parameters, electron_phonon_parameters = build_model(complex_hoppings = false, holstein = true, ssh = true)
    for FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        fdm = FDM(fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))
        u = randn(Xoshiro(1), ComplexF64, size(fdm.expnΔτV))
        v = randn(Xoshiro(2), ComplexF64, size(fdm.expnΔτV))
        g = zeros(size(electron_phonon_parameters.x))
        mul_νRe∂M∂x!(g, -2.0, u, v, fdm, electron_phonon_parameters)
        offset = 0.3
        g′ = fill(offset, size(g))
        mul_νRe∂M∂x!(g′, -2.0, u, v, fdm, electron_phonon_parameters)
        @test g′ .- offset ≈ g
    end
end

@testitem "∂M/∂x does not allocate" tags=[:unit] setup=[DerivativeSetup] begin

    # measure inside a function so only the call itself is counted
    derivative_allocations(g, u, v, fdm, epp) = @allocated mul_νRe∂M∂x!(g, -2.0, u, v, fdm, epp)

    for complex_hoppings in (false, true)
        tight_binding_parameters, electron_phonon_parameters = build_model(complex_hoppings = complex_hoppings, holstein = true, ssh = true)
        for FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
            fdm = FDM(fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))
            u = randn(ComplexF64, size(fdm.expnΔτV))
            g = zeros(size(electron_phonon_parameters.x))
            derivative_allocations(g, u, u, fdm, electron_phonon_parameters) # compile
            @test derivative_allocations(g, u, u, fdm, electron_phonon_parameters) == 0
        end
    end
end

@testitem "∂M/∂x rejects inputs sharing memory with scratch arrays" tags=[:errors] setup=[DerivativeSetup] begin

    tight_binding_parameters, electron_phonon_parameters = build_model(complex_hoppings = false, holstein = true, ssh = false)
    for FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        fdm = FDM(fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))
        u = randn(ComplexF64, size(fdm.expnΔτV))
        g = zeros(size(electron_phonon_parameters.x))
        @test_throws ArgumentError mul_νRe∂M∂x!(g, -2.0, fdm.tmp1, u, fdm, electron_phonon_parameters)
        @test_throws ArgumentError mul_νRe∂M∂x!(g, -2.0, u, fdm.tmp2, fdm, electron_phonon_parameters)
        @test_throws ArgumentError mul_νRe∂M∂x!(g, -2.0, u, vec(fdm.tmp1), fdm, electron_phonon_parameters)
    end
end
