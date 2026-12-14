# Tests for the density, double occupancy and ⟨N²⟩ measurements. With two identical random vectors R, each
# estimate equals its formula evaluated with Ĝ = (G⋅R)⋅Rᵀ in place of G, which is compared with a dense reference.
@testsnippet ScalarSetup begin

    using SmoQyElPhQMC: measure_n, measure_double_occ, measure_Nsqrd

    # estimator with two identical random vectors R, and the corresponding Ĝ = (G⋅R)⋅Rᵀ
    function identical_vector_estimator(fdm, model_geometry, G, rng)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2)
        R = cis.(2π .* rand(rng, ge.V))
        set_random_vectors!(ge, [R R], G)
        return ge, (G * R) * R'
    end

    # indices of the sites of orbital a in the vectors of the estimator, for which the time slice varies fastest
    orbital_sites(ge, a) = [r for r in 1:ge.V if mod((r - 1) ÷ ge.Lτ, ge.n) + 1 == a]

    # ⟨N²⟩ = 4⋅(Tr[I]-Tr[G])²/Lτ² + 2⋅(Tr[G] - Tr[G²])/Lτ², with the traces over all of space-time
    reference_Nsqrd(G, Lτ) = (4 * (size(G, 1) - tr(G))^2 + 2 * (tr(G) - tr(G * G))) / Lτ^2
end

@testitem "Density and double occupancy match a dense reference" tags=[:unit] setup=[GreensSetup, ScalarSetup] begin

    rng = Xoshiro(11)
    for norbitals in (1, 2), complex_hoppings in (false, true)
        model_geometry, fdm = build_greens_model(SymFermionDetMatrix; norbitals, complex_hoppings)
        G = dense_inverse(fdm)
        ge, Ĝ = identical_vector_estimator(fdm, model_geometry, G, rng)

        # global averages over all sites
        @test measure_n(ge) ≈ 1 - tr(Ĝ) / ge.V atol = 1e-12
        @test measure_double_occ(ge) ≈ sum((1 - Ĝ[r, r])^2 for r in 1:ge.V) / ge.V atol = 1e-12

        # averages over the sites of each orbital species
        for a in 1:norbitals
            sites = orbital_sites(ge, a)
            @test measure_n(ge, a) ≈ 1 - sum(Ĝ[r, r] for r in sites) / length(sites) atol = 1e-12
            @test measure_double_occ(ge, a) ≈ sum((1 - Ĝ[r, r])^2 for r in sites) / length(sites) atol = 1e-12
        end
    end
end

@testitem "⟨N²⟩ matches a dense reference" tags=[:unit] setup=[GreensSetup, ScalarSetup] begin

    rng = Xoshiro(12)
    for norbitals in (1, 2), complex_hoppings in (false, true)
        model_geometry, fdm = build_greens_model(SymFermionDetMatrix; norbitals, complex_hoppings)
        G = dense_inverse(fdm)
        ge, Ĝ = identical_vector_estimator(fdm, model_geometry, G, rng)
        @test measure_Nsqrd(ge) ≈ reference_Nsqrd(Ĝ, ge.Lτ) rtol = 1e-12
    end
end

@testitem "⟨N²⟩ averaged over imaginary time equals the equal-time ⟨N²⟩ on every time slice" tags=[:unit] setup=[GreensSetup, ScalarSetup] begin

    # as each propagator conserves the number of electrons, the space-time formula used by measure_Nsqrd
    # equals 4⋅(Tr[I]-Tr[G(τ,τ)])² + 2⋅(Tr[G(τ,τ)] - Tr[G(τ,τ)²]) for every time slice τ
    for norbitals in (1, 2), complex_hoppings in (false, true)
        model_geometry, fdm = build_greens_model(SymFermionDetMatrix; norbitals, complex_hoppings)
        G = dense_inverse(fdm)
        Lτ = size(G, 1) ÷ (norbitals * 6)
        Nsqrd = reference_Nsqrd(G, Lτ)
        for τ in 1:Lτ
            Gτ = G[τ:Lτ:end, τ:Lτ:end]
            @test Nsqrd ≈ reference_Nsqrd(Gτ, 1) rtol = 1e-10
        end
    end
end
