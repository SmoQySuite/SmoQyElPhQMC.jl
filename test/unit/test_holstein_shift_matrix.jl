# A chain of 3 unit cells with two orbitals per cell and one phonon mode per orbital, with
#   1. a particle-hole symmetric coupling of phonon 1 to orbital 1 in the same cell, with α = 1.2, α₃ = 0.3,
#   2. a non-particle-hole symmetric coupling of phonon 2 to orbital 2 in the same cell, with α = 0.8,
#   3. a particle-hole symmetric coupling of phonon 2 to orbital 1 in the next cell, with α = 0.5,
# so orbital 1 has two particle-hole symmetric couplings and orbital 2 has none.
# Orbital o in cell c is site 2(c-1) + o, and phonon mode m in cell c is phonon 3(m-1) + c.
@testsnippet TwoOrbitalHolsteinChain begin

    using SmoQyElPhQMC
    using SmoQyElPhQMC: update_Λ!, mul_Λ!, ldiv_Λ!, mul_Λᵀ!, ldiv_Λᵀ!, mul_νRe∂Λ∂x!
    using SmoQyDQMC
    import SmoQyDQMC.LatticeUtilities as lu
    using LinearAlgebra
    using Random

    rng = Xoshiro(7)
    Lcells = 3
    β, Δτ = 0.5, 0.1
    Lτ = round(Int, β/Δτ)
    N = 2 * Lcells

    unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0], [0.5]])
    model_geometry = ModelGeometry(unit_cell, lu.Lattice(L = [Lcells], periodic = [true]))
    bond = lu.Bond(orbitals = (1,2), displacement = [0])
    add_bond!(model_geometry, bond)
    tight_binding_model = TightBindingModel(
        model_geometry = model_geometry,
        t_bonds = [bond], t_mean = [1.0],
        μ = 0.1, ϵ_mean = [0.0, 0.0]
    )
    electron_phonon_model = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tight_binding_model)
    phonon_1 = add_phonon_mode!(electron_phonon_model = electron_phonon_model, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0))
    phonon_2 = add_phonon_mode!(electron_phonon_model = electron_phonon_model, phonon_mode = PhononMode(basis_vec = [0.5], Ω_mean = 1.0))
    for (phonon_id, orbital_id, displacement, α, α3, ph_sym_form) in (
        (phonon_1, 1, [0], 1.2, 0.3, true),
        (phonon_2, 2, [0], 0.8, 0.0, false),
        (phonon_2, 1, [1], 0.5, 0.0, true)
    )
        add_holstein_coupling!(
            electron_phonon_model = electron_phonon_model,
            holstein_coupling = HolsteinCoupling(
                model_geometry = model_geometry, phonon_id = phonon_id, orbital_id = orbital_id,
                displacement = displacement, α_mean = α, α3_mean = α3, ph_sym_form = ph_sym_form
            ),
            model_geometry = model_geometry
        )
    end
    tight_binding_parameters = TightBindingParameters(tight_binding_model = tight_binding_model, model_geometry = model_geometry, rng = rng)
    electron_phonon_parameters = ElectronPhononParameters(
        β = β, Δτ = Δτ,
        electron_phonon_model = electron_phonon_model,
        tight_binding_parameters = tight_binding_parameters,
        model_geometry = model_geometry, rng = rng
    )
    x = electron_phonon_parameters.x
    x .= randn(rng, size(x)...)

    site(cell, orbital) = 2 * (mod1(cell, Lcells) - 1) + orbital
    phonon(mode, cell) = Lcells * (mode - 1) + mod1(cell, Lcells)

    # expected diagonal factor D, with Λ = P⋅D for the cyclic shift (P⋅w)[l] = w[l+1]
    function expected_D(x)
        D = [l == 1 ? 1.0 : -1.0 for l in 1:Lτ, i in 1:N]
        for c in 1:Lcells, l in 1:Lτ
            x1 = x[phonon(1, c), l]
            x2 = x[phonon(2, c - 1), l]
            D[l, site(c, 1)] *= exp(Δτ/2 * (1.2 * x1 + 0.3 * x1^3)) * exp(Δτ/2 * 0.5 * x2)
        end
        return D
    end

    # dense Λ = P⋅D, indexed with imaginary time running fastest
    function dense_Λ(Λ)
        P = zeros(Lτ * N, Lτ * N)
        for i in 1:N, l in 1:Lτ
            P[l + (i-1)*Lτ, mod1(l+1, Lτ) + (i-1)*Lτ] = 1.0
        end
        return P * Diagonal(vec(Λ))
    end

    Λ = zeros(Lτ, N)
    update_Λ!(Λ, electron_phonon_parameters)
    u = randn(rng, ComplexF64, Lτ, N)
end

@testitem "update_Λ! computes the Holstein shift matrix" tags=[:unit] setup=[TwoOrbitalHolsteinChain] begin

    @test Λ ≈ expected_D(x)
    # orbital 2 only has a non-particle-hole symmetric coupling
    @test all(Λ[1, site(c, 2)] == 1.0 for c in 1:Lcells)
    @test all(Λ[l, site(c, 2)] == -1.0 for c in 1:Lcells, l in 2:Lτ)
end

@testitem "Holstein shift matrix multiplies match dense matrices" tags=[:unit] setup=[TwoOrbitalHolsteinChain] begin

    A = dense_Λ(Λ)
    for (f!, B) in ((mul_Λ!, A), (ldiv_Λ!, inv(A)), (mul_Λᵀ!, transpose(A)), (ldiv_Λᵀ!, inv(transpose(A))))
        w = similar(u)
        f!(w, Λ, u)
        @test vec(w) ≈ B * vec(u)
    end
end

@testitem "Holstein shift matrix multiplies work in place" tags=[:unit] setup=[TwoOrbitalHolsteinChain] begin

    for f! in (mul_Λ!, ldiv_Λ!, mul_Λᵀ!, ldiv_Λᵀ!)
        w = similar(u)
        f!(w, Λ, u)
        w′ = copy(u)
        f!(w′, Λ, w′)
        @test w′ == w
    end
end

@testitem "mul_νRe∂Λ∂x! matches finite differences" tags=[:unit] setup=[TwoOrbitalHolsteinChain] begin

    ν = -2.0
    u′ = randn(rng, ComplexF64, Lτ, N)

    # ν⋅Re⟨u′|Λ(x)|u⟩ as a function of the phonon fields
    function f(x′)
        x .= x′
        update_Λ!(Λ, electron_phonon_parameters)
        w = similar(u)
        mul_Λ!(w, Λ, u)
        return ν * real(dot(u′, w))
    end

    x0 = copy(x)
    h = 1e-6
    fd = zeros(size(x0))
    for k in eachindex(x0)
        xp = copy(x0); xp[k] += h
        xm = copy(x0); xm[k] -= h
        fd[k] = (f(xp) - f(xm)) / (2h)
    end
    x .= x0
    update_Λ!(Λ, electron_phonon_parameters)

    # the derivative is added to the existing contents of the output array
    offset = 0.3
    g = fill(offset, size(x))
    mul_νRe∂Λ∂x!(g, ν, u′, u, Λ, electron_phonon_parameters)
    @test g .- offset ≈ fd atol = 1e-8
end

@testitem "Holstein shift matrix functions do not allocate" tags=[:unit] setup=[TwoOrbitalHolsteinChain] begin

    # measure inside functions, passing every array as an argument,
    # so only the call itself is counted
    update_allocations(Λ, epp) = @allocated update_Λ!(Λ, epp)
    mul_allocations(f!, w, Λ, u) = @allocated f!(w, Λ, u)
    derivative_allocations(g, u′, u, Λ, epp) = @allocated mul_νRe∂Λ∂x!(g, -2.0, u′, u, Λ, epp)

    w = similar(u)
    g = zeros(size(x))
    update_allocations(Λ, electron_phonon_parameters) # compile
    derivative_allocations(g, w, u, Λ, electron_phonon_parameters) # compile
    @test update_allocations(Λ, electron_phonon_parameters) == 0
    @test derivative_allocations(g, w, u, Λ, electron_phonon_parameters) == 0
    for f! in (mul_Λ!, ldiv_Λ!, mul_Λᵀ!, ldiv_Λᵀ!)
        mul_allocations(f!, w, Λ, u) # compile
        @test mul_allocations(f!, w, Λ, u) == 0
    end
end

@testitem "mul_νRe∂Λ∂x! rejects inconsistent sizes" tags=[:errors] setup=[TwoOrbitalHolsteinChain] begin

    # output array not the same size as the phonon fields
    @test_throws DimensionMismatch mul_νRe∂Λ∂x!(zeros(size(x, 1), Lτ + 1), -2.0, u, u, Λ, electron_phonon_parameters)
    # Λ with the wrong number of imaginary-time slices
    Λ′ = zeros(Lτ + 1, N)
    u′ = zeros(ComplexF64, Lτ + 1, N)
    @test_throws DimensionMismatch mul_νRe∂Λ∂x!(zeros(size(x)), -2.0, u′, u′, Λ′, electron_phonon_parameters)
    # Λ with too few orbitals
    Λ″ = zeros(Lτ, N - 1)
    u″ = zeros(ComplexF64, Lτ, N - 1)
    @test_throws DimensionMismatch mul_νRe∂Λ∂x!(zeros(size(x)), -2.0, u″, u″, Λ″, electron_phonon_parameters)
end
