# Tests for the bond correlation. With two identical random vectors R, the estimate equals its Wick decomposition
# evaluated with Ĝ = (G⋅R)⋅R† in place of G, which is compared with a dense reference.
@testitem "Bond correlations match a dense reference" tags=[:unit] setup=[GreensSetup] begin

    using SmoQyElPhQMC: measure_bond_correlation!

    # direct and exchange Wick terms of ⟨(-y⋅xᵀ)(τ)⋅(-w⋅zᵀ)(0)⟩ for sites x, y at τ and z, w at zero,
    # each given as (orbital, unit cell)
    function wick_terms(ge, Gm, τ0, τ, x, y, z, w)
        τ1 = mod(τ0 + τ, ge.Lτ)
        direct = Gel(ge, Gm, τ1, y..., τ1, x...) * Gel(ge, Gm, τ0, w..., τ0, z...)
        exchange = -G0Δ(ge, Gm, τ0, τ, w..., x...) * GΔ0(ge, Gm, τ0, τ, y..., z...)
        return direct, exchange
    end

    # references ⟨B_{σ′}(i+r,τ)⋅B_{σ″}(i,0)⟩ for σ′ = σ″ and σ′ ≠ σ″, and their sum over spin species, averaged over
    # time slices τ₀ and unit cells i, in the layout (L..., Lτ+1), with B_σ(i) = -(a_{σ,i+r′}⋅bᵀ_{σ,i} + b_{σ,i}⋅aᵀ_{σ,i+r′})
    # for the bond (b → a, r′)
    function reference_bond_correlations(ge, Gm, bτ, b0)
        (; Lτ, L) = ge
        b, a = bτ.orbitals
        d, c = b0.orbitals
        r′, r″ = Tuple(bτ.displacement), Tuple(b0.displacement)
        same = zeros(ComplexF64, L..., Lτ+1)
        opposite = zeros(ComplexF64, L..., Lτ+1)
        for τ in 0:Lτ, rx in 0:L[1]-1, ry in 0:L[2]-1, τ0 in 0:Lτ-1, ix in 0:L[1]-1, iy in 0:L[2]-1
            i = (ix, iy)
            ir = (ix + rx, iy + ry)
            A, B, C, D = (a, ir .+ r′), (b, ir), (c, i .+ r″), (d, i)
            for (x, y) in ((A, B), (B, A)), (z, w) in ((C, D), (D, C))
                direct, exchange = wick_terms(ge, Gm, τ0, τ, x, y, z, w)
                same[rx+1, ry+1, τ+1] += direct + exchange
                opposite[rx+1, ry+1, τ+1] += direct
            end
        end
        same ./= Lτ * prod(L)
        opposite ./= Lτ * prod(L)
        return same, opposite, 2 .* (same .+ opposite)
    end

    rng = Xoshiro(24)
    for norbitals in (1, 2), complex_hoppings in (false, true)
        model_geometry, fdm = build_greens_model(SymFermionDetMatrix; norbitals, complex_hoppings)
        G = dense_inverse(fdm)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2)
        R = cis.(2π .* rand(rng, ge.V))
        set_random_vectors!(ge, [R R], G)
        Ĝ = (G * R) * R'
        coef = 0.7

        # bonds between every pair of orbitals, with zero and nonzero displacements, including on-site bonds
        bonds = [
            lu.Bond(orbitals = (o1, o2), displacement = r)
            for o1 in 1:norbitals, o2 in 1:norbitals, r in ([0, 0], [1, 0], [-1, 1])
        ]
        onsite = lu.Bond(orbitals = (norbitals, norbitals), displacement = [0, 0])
        pairs = [(rand(rng, bonds), rand(rng, bonds)) for _ in 1:6]
        push!(pairs, (onsite, rand(rng, bonds)), (rand(rng, bonds), onsite))
        for (bτ, b0) in pairs
            same, opposite, total = reference_bond_correlations(ge, Ĝ, bτ, b0)
            for (spins, reference) in (((+1, +1), same), ((+1, -1), opposite), ((), total))
                BB = zeros(ComplexF64, ge.L..., ge.Lτ + 1)
                measure_bond_correlation!(BB, ge, bτ, b0, spins..., coef)
                @test BB ≈ coef .* reference atol = 1e-12
            end
        end
    end
end
