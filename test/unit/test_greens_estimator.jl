# Tests for the GreensEstimator, comparing its estimates with ones built from the dense inverse of the
# fermion determinant matrix, for disordered tight-binding models on a 3×2 lattice.
@testsnippet GreensSetup begin

    using SmoQyElPhQMC
    using SmoQyElPhQMC: mul_M!, measure_GΔ0!, measure_GΔ0_GΔ0!, measure_GΔΔ_G00!, measure_G0Δ_GΔ0!
    using SmoQyDQMC
    import SmoQyDQMC.LatticeUtilities as lu
    using LinearAlgebra
    using Random

    # model geometry, fermion path integral, tight-binding parameters and tight-binding model for a tight-binding model
    # with disordered on-site energies and hoppings, so that it has no translation symmetry, on a 3×2 lattice with one
    # or two orbitals per unit cell
    function build_greens_path_integral(; norbitals::Int, complex_hoppings::Bool)

        rng = Xoshiro(7)
        if norbitals == 1
            unit_cell = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0]])
            bonds = [lu.Bond(orbitals = (1,1), displacement = [1, 0]), lu.Bond(orbitals = (1,1), displacement = [0, 1])]
        else
            unit_cell = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0], [0.5, 0.5]])
            bonds = [
                lu.Bond(orbitals = (1,2), displacement = [0, 0]),
                lu.Bond(orbitals = (2,1), displacement = [1, 0]),
                lu.Bond(orbitals = (1,1), displacement = [0, 1])
            ]
        end
        model_geometry = ModelGeometry(unit_cell, lu.Lattice(L = [3, 2], periodic = [true, true]))
        for bond in bonds
            add_bond!(model_geometry, bond)
        end
        nbonds = length(bonds)
        tight_binding_model = TightBindingModel(
            model_geometry = model_geometry, μ = 0.2,
            ϵ_mean = [0.1, -0.2][1:norbitals], ϵ_std = fill(0.3, norbitals),
            t_bonds = bonds, t_mean = [1.0, 0.8, 0.6][1:nbonds], t_std = fill(0.2, nbonds),
            η = complex_hoppings ? [0.7, -0.4] : nothing
        )
        tight_binding_parameters = TightBindingParameters(
            tight_binding_model = tight_binding_model, model_geometry = model_geometry, rng = rng
        )
        @assert (eltype(tight_binding_parameters.t) <: Complex) == complex_hoppings
        fermion_path_integral = FermionPathIntegral(
            tight_binding_parameters = tight_binding_parameters, β = 0.4, Δτ = 0.1
        )

        return model_geometry, fermion_path_integral, tight_binding_parameters, tight_binding_model
    end

    # fermion determinant matrix for the model of build_greens_path_integral
    function build_greens_model(FDM; norbitals::Int, complex_hoppings::Bool)
        model_geometry, fermion_path_integral, _ = build_greens_path_integral(; norbitals, complex_hoppings)
        return model_geometry, FDM(fermion_path_integral, tol = 1e-12)
    end

    # dense inverse of the fermion determinant matrix, G = M⁻¹
    function dense_inverse(fdm)
        V = size(fdm, 1)
        M = zeros(ComplexF64, V, V)
        e = zeros(ComplexF64, V)
        w = similar(e)
        for j in 1:V
            fill!(e, 0)
            e[j] = 1
            mul_M!(w, fdm, e)
            M[:, j] .= w
        end
        return inv(M)
    end

    # V unit-modulus Fourier vectors, for which (1/V)⋅∑ₙRₙRₙᵀ = I exactly
    fourier_vectors(V) = [cis(2π * j * k / V) for j in 0:V-1, k in 0:V-1]

    # replace the random vectors R of the estimator, and set G⋅R using the dense G
    function set_random_vectors!(ge, R, G)
        reshape(ge.Rt, ge.V, :) .= conj.(R)
        reshape(ge.GR, ge.V, :) .= G * R
        return nothing
    end

    # index of orbital a in unit cell x (wrapped) at time slice τ, in the vectors of the estimator
    site_index(ge, τ, a, x) = 1 + τ + ge.Lτ * ((a - 1) + ge.n * (mod(x[1], ge.L[1]) + ge.L[1] * mod(x[2], ge.L[2])))

    # G(a,x,τ₁|b,y,τ₂) for time slices τ₁, τ₂ ∈ [0,Lτ), with the equal-time convention G(τ|τ) = ⟨c⋅cᵀ⟩
    Gel(ge, Gm, τ1, a, x, τ2, b, y) = Gm[site_index(ge, τ1, a, x), site_index(ge, τ2, b, y)]

    # δ(a,b)⋅δ(x,y), with x and y wrapped
    δ(ge, a, x, b, y) = (a == b && mod.(x .- y, ge.L) == (0, 0)) ? 1 : 0

    # G(a,x,τ₀+τ|b,y,τ₀) for τ ∈ [0,Lτ], with G(β|0) = δ - G(0|0)
    function GΔ0(ge, Gm, τ0, τ, a, x, b, y)
        τ == ge.Lτ && return δ(ge, a, x, b, y) - Gel(ge, Gm, τ0, a, x, τ0, b, y)
        τ1 = τ0 + τ
        return τ1 < ge.Lτ ? Gel(ge, Gm, τ1, a, x, τ0, b, y) : -Gel(ge, Gm, τ1 - ge.Lτ, a, x, τ0, b, y)
    end

    # G(a,x,τ₀|b,y,τ₀+τ) for τ ∈ [0,Lτ], with G(0|0⁺) = G(0|0) - δ and G(0|β) = -G(0|0)
    function G0Δ(ge, Gm, τ0, τ, a, x, b, y)
        τ == 0 && return Gel(ge, Gm, τ0, a, x, τ0, b, y) - δ(ge, a, x, b, y)
        τ == ge.Lτ && return -Gel(ge, Gm, τ0, a, x, τ0, b, y)
        τ2 = τ0 + τ
        return τ2 < ge.Lτ ? Gel(ge, Gm, τ0, a, x, τ2, b, y) : -Gel(ge, Gm, τ0, a, x, τ2 - ge.Lτ, b, y)
    end

    # reference G(a,i+r,τ|b,i,0), averaged over time slices and unit cells i, in the layout (L..., Lτ+1)
    function reference_GΔ0(ge, Gm, a, b)
        (; Lτ, L) = ge
        C = zeros(ComplexF64, L..., Lτ+1)
        for τ in 0:Lτ, rx in 0:L[1]-1, ry in 0:L[2]-1, τ0 in 0:Lτ-1, ix in 0:L[1]-1, iy in 0:L[2]-1
            C[rx+1, ry+1, τ+1] += GΔ0(ge, Gm, τ0, τ, a, (ix+rx, iy+ry), b, (ix, iy))
        end
        return C ./ (Lτ * prod(L))
    end

    # reference contraction, averaged over time slices τ₀ and unit cells i, with the weights tΔ[τ₀+τ, i+r]
    # and t0[τ₀, i], in the layout (L..., Lτ+1)
    function reference_contraction(kind, ge, Gm, orbitals, r1, r2, r3, r4, tΔ, t0, conj_tΔ, conj_t0)
        (; Lτ, L) = ge
        a, b, c, d = orbitals
        weight(t, τ, x, conj_t) = isnothing(t) ? 1 : bconj(t[mod(τ, Lτ)+1, mod(x[1], L[1])+1, mod(x[2], L[2])+1], conj_t)
        bconj(x, b) = b ? conj(x) : x
        C = zeros(ComplexF64, L..., Lτ+1)
        for τ in 0:Lτ, rx in 0:L[1]-1, ry in 0:L[2]-1, τ0 in 0:Lτ-1, ix in 0:L[1]-1, iy in 0:L[2]-1
            i = (ix, iy)
            ir = (ix + rx, iy + ry)
            w = weight(tΔ, τ0 + τ, ir, conj_tΔ) * weight(t0, τ0, i, conj_t0)
            value = if kind == :GΔ0_GΔ0
                # G(a,i+r+r₁,τ|b,i+r₂,0)⋅G(c,i+r+r₃,τ|d,i+r₄,0)
                GΔ0(ge, Gm, τ0, τ, a, ir .+ r1, b, i .+ r2) * GΔ0(ge, Gm, τ0, τ, c, ir .+ r3, d, i .+ r4)
            elseif kind == :GΔΔ_G00
                # G(a,i+r+r₁,τ|b,i+r+r₂,τ)⋅G(c,i+r₃,0|d,i+r₄,0)
                τ1 = mod(τ0 + τ, Lτ)
                Gel(ge, Gm, τ1, a, ir .+ r1, τ1, b, ir .+ r2) * Gel(ge, Gm, τ0, c, i .+ r3, τ0, d, i .+ r4)
            else
                # G(a,i+r₁,0|b,i+r+r₂,τ)⋅G(c,i+r+r₃,τ|d,i+r₄,0)
                G0Δ(ge, Gm, τ0, τ, a, i .+ r1, b, ir .+ r2) * GΔ0(ge, Gm, τ0, τ, c, ir .+ r3, d, i .+ r4)
            end
            C[rx+1, ry+1, τ+1] += w * value
        end
        return C ./ (Lτ * prod(L))
    end
end

@testitem "GreensEstimator gives the exact G(Δ,0) from a complete set of random vectors" tags=[:unit] setup=[GreensSetup] begin

    for norbitals in (1, 2), complex_hoppings in (false, true), FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)

        model_geometry, fdm = build_greens_model(FDM, norbitals = norbitals, complex_hoppings = complex_hoppings)
        G = dense_inverse(fdm)
        V = size(G, 1)
        ge = GreensEstimator(fdm, model_geometry, Nrv = V, rng = Xoshiro(3))

        # the random vectors drawn have unit modulus, and the conjugate gradient solves give G⋅R
        R = conj.(reshape(ge.Rt, V, V))
        @test all(x -> abs(x) ≈ 1, R)
        @test reshape(ge.GR, V, V) ≈ G * R rtol = 1e-8

        # with a complete set of Fourier vectors the estimate of G(Δ,0) is exact, including at τ = β
        set_random_vectors!(ge, fourier_vectors(V), G)
        for a in 1:norbitals, b in 1:norbitals
            C = zeros(ComplexF64, ge.L..., ge.Lτ+1)
            measure_GΔ0!(C, ge, (a, b))
            @test C ≈ reference_GΔ0(ge, G, a, b) atol = 1e-12
        end
    end
end

@testitem "Green's function pair contractions match a dense reference" tags=[:unit] setup=[GreensSetup] begin

    rng = Xoshiro(17)
    measure! = (GΔ0_GΔ0 = measure_GΔ0_GΔ0!, GΔΔ_G00 = measure_GΔΔ_G00!, G0Δ_GΔ0 = measure_G0Δ_GΔ0!)

    for norbitals in (1, 2)

        model_geometry, fdm = build_greens_model(SymFermionDetMatrix, norbitals = norbitals, complex_hoppings = true)
        G = dense_inverse(fdm)
        V = size(G, 1)

        # with two identical random vectors the pair estimates are those of the fixed matrix Ĝ = (G⋅R)⋅Rᵀ
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2)
        R = cis.(2π .* rand(rng, V))
        set_random_vectors!(ge, [R R], G)
        Ĝ = (G * R) * R'
        (; Lτ, L) = ge

        for kind in keys(measure!), weighted in (false, true), trial in 1:6

            # equal orbitals in pairs for the first trials, so that the δ-function terms at the
            # boundaries appear, and r₂-r₁ = r₄-r₃ in the first, so that the constant term appears
            orbitals = trial <= 2 ? (1, 1, norbitals, norbitals) : Tuple(rand(rng, 1:norbitals, 4))
            r1, r3, s = (Tuple(rand(rng, -2:2, 2)) for _ in 1:3)
            r2, r4 = trial == 1 ? (r1 .+ s, r3 .+ s) : (Tuple(rand(rng, -2:2, 2)), Tuple(rand(rng, -2:2, 2)))

            # random complex weights
            tΔ = weighted ? randn(rng, ComplexF64, Lτ, L...) : nothing
            t0 = weighted ? randn(rng, ComplexF64, Lτ, L...) : nothing
            conj_tΔ, conj_t0 = weighted ? (rand(rng, Bool), rand(rng, Bool)) : (false, false)

            # the contraction, multiplied by the coefficient, is added to the correlation
            C0 = randn(rng, ComplexF64, L..., Lτ+1)
            C = copy(C0)
            measure![kind](C, ge, orbitals, r1, r2, r3, r4, 0.7, tΔ, t0, conj_tΔ, conj_t0)
            reference = reference_contraction(kind, ge, Ĝ, orbitals, r1, r2, r3, r4, tΔ, t0, conj_tΔ, conj_t0)
            @test C - C0 ≈ 0.7 * reference atol = 1e-12
        end
    end
end

@testitem "GreensEstimator requires at least two random vectors" tags=[:errors] setup=[GreensSetup] begin

    model_geometry, fdm = build_greens_model(SymFermionDetMatrix, norbitals = 1, complex_hoppings = false)
    @test_throws ArgumentError GreensEstimator(fdm, model_geometry, Nrv = 1)
end
