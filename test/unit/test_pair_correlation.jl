# Tests for the pair correlation. With two identical random vectors R, the estimate equals its Wick decomposition
# evaluated with Ĝ = (G⋅R)⋅R† in place of G, which is compared with a dense reference.
@testitem "Pair correlations match a dense reference" tags=[:unit] setup=[GreensSetup] begin

    using SmoQyElPhQMC: measure_pair_correlation!

    # reference ⟨Δ_{i+r}(τ)⋅Δᵀ_i(0)⟩, averaged over time slices τ₀ and unit cells i, in the layout (L..., Lτ+1),
    # where the bond (b → a, r′) defines Δᵀ_i = aᵀ_{₊,i+r′}⋅bᵀ_{₋,i}, so that the correlation is
    # G(a,i+r+r′,τ|c,i+r″,0)⋅G(b,i+r,τ|d,i,0) for the bonds bτ = (b → a, r′) and b0 = (d → c, r″)
    function reference_pair_correlation(ge, Gm, bτ, b0)
        (; Lτ, L) = ge
        b, a = bτ.orbitals
        d, c = b0.orbitals
        r′, r″ = Tuple(bτ.displacement), Tuple(b0.displacement)
        C = zeros(ComplexF64, L..., Lτ+1)
        for τ in 0:Lτ, rx in 0:L[1]-1, ry in 0:L[2]-1, τ0 in 0:Lτ-1, ix in 0:L[1]-1, iy in 0:L[2]-1
            i = (ix, iy)
            ir = (ix + rx, iy + ry)
            C[rx+1, ry+1, τ+1] += GΔ0(ge, Gm, τ0, τ, a, ir .+ r′, c, i .+ r″) * GΔ0(ge, Gm, τ0, τ, b, ir, d, i)
        end
        return C ./ (Lτ * prod(L))
    end

    rng = Xoshiro(22)
    for norbitals in (1, 2), complex_hoppings in (false, true)
        model_geometry, fdm = build_greens_model(SymFermionDetMatrix; norbitals, complex_hoppings)
        G = dense_inverse(fdm)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2)
        R = cis.(2π .* rand(rng, ge.V))
        set_random_vectors!(ge, [R R], G)
        Ĝ = (G * R) * R'
        coef = 0.7

        # bonds between every pair of orbitals, with zero and nonzero displacements
        bonds = [
            lu.Bond(orbitals = (o1, o2), displacement = r)
            for o1 in 1:norbitals, o2 in 1:norbitals, r in ([0, 0], [1, 0], [-1, 1])
        ]
        for trial in 1:6
            bτ, b0 = rand(rng, bonds), rand(rng, bonds)
            PP = zeros(ComplexF64, ge.L..., ge.Lτ + 1)
            measure_pair_correlation!(PP, ge, bτ, b0, coef)
            @test PP ≈ coef .* reference_pair_correlation(ge, Ĝ, bτ, b0) atol = 1e-12
        end
    end
end
