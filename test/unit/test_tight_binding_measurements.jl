# Tests for the on-site and hopping energy measurements. With two identical random vectors R, each estimate equals
# its formula evaluated with Ĝ = (G⋅R)⋅R† in place of G, which is compared with a dense reference.
@testsnippet TightBindingSetup begin

    using SmoQyElPhQMC: measure_onsite_energy, measure_bare_hopping_energy, measure_hopping_energy,
                        make_tight_binding_measurements!

    # model with the same parameters as build_greens_model, also returning the tight-binding parameters
    # and fermion path integral
    function build_tight_binding_model(; norbitals::Int, complex_hoppings::Bool)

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
        fermion_path_integral = FermionPathIntegral(
            tight_binding_parameters = tight_binding_parameters, β = 0.4, Δτ = 0.1
        )
        # modulate the hoppings so that they differ between imaginary-time slices, as with SSH couplings
        fermion_path_integral.t .*= 1 .+ 0.3 .* rand(rng, size(fermion_path_integral.t)...)
        fdm = SymFermionDetMatrix(fermion_path_integral, tol = 1e-12)

        return model_geometry, tight_binding_parameters, fermion_path_integral, fdm
    end

    # estimator with two identical random vectors R, and the corresponding Ĝ = (G⋅R)⋅R†
    function identical_vector_estimator(fdm, model_geometry, rng)
        G = dense_inverse(fdm)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2)
        R = cis.(2π .* rand(rng, ge.V))
        set_random_vectors!(ge, [R R], G)
        return ge, (G * R) * R'
    end

    # index of site s at imaginary-time slice l ∈ [1,Lτ], in the vectors of the estimator
    st_index(ge, l, s) = l + ge.Lτ * (s - 1)

    # reference hopping energy t⋅Ĝ[i,f] + tᵀ⋅Ĝ[f,i], averaged over the bonds of the hopping and the time slices
    function reference_hopping_energy(ge, Ĝ, tbp, hopping_id, t)
        bonds = tbp.hopping_slices[hopping_id]
        h = zero(ComplexF64)
        for (m, b) in enumerate(bonds), l in 1:ge.Lτ
            i, f = tbp.neighbor_table[1, b], tbp.neighbor_table[2, b]
            t_if = t(b, l)
            h += t_if * Ĝ[st_index(ge, l, i), st_index(ge, l, f)] + conj(t_if) * Ĝ[st_index(ge, l, f), st_index(ge, l, i)]
        end
        return h / (length(bonds) * ge.Lτ)
    end
end

@testitem "On-site and hopping energies match a dense reference" tags=[:unit] setup=[GreensSetup, TightBindingSetup] begin

    rng = Xoshiro(13)
    for norbitals in (1, 2), complex_hoppings in (false, true)
        model_geometry, tbp, fpi, fdm = build_tight_binding_model(; norbitals, complex_hoppings)
        ge, Ĝ = identical_vector_estimator(fdm, model_geometry, rng)

        # on-site energy (ϵ - μ)⋅(1 - Ĝ[i,i]), averaged over the sites of each orbital species and the time slices
        for a in 1:norbitals
            sites = a:norbitals:(norbitals * prod(ge.L))
            ref = sum((tbp.ϵ[s] - tbp.μ) * (1 - Ĝ[st_index(ge, l, s), st_index(ge, l, s)]) for s in sites, l in 1:ge.Lτ)
            @test measure_onsite_energy(ge, tbp, a) ≈ ref / (length(sites) * ge.Lτ) atol = 1e-12
        end

        # bare and modulated hopping energies
        for hopping_id in eachindex(tbp.bond_ids)
            ref_bare = reference_hopping_energy(ge, Ĝ, tbp, hopping_id, (b, l) -> tbp.t[b])
            ref_mod = reference_hopping_energy(ge, Ĝ, tbp, hopping_id, (b, l) -> fpi.t[b, l])
            @test measure_bare_hopping_energy(ge, tbp, hopping_id) ≈ ref_bare atol = 1e-12
            @test measure_hopping_energy(ge, fpi, tbp, hopping_id) ≈ ref_mod atol = 1e-12
        end
    end
end

@testitem "make_tight_binding_measurements! records both spin species and their total" tags=[:unit] setup=[GreensSetup, TightBindingSetup] begin

    using SmoQyDQMC: measure_hopping_amplitude, measure_hopping_inversion

    rng = Xoshiro(14)
    for complex_hoppings in (false, true)
        model_geometry, tbp, fpi, fdm = build_tight_binding_model(; norbitals = 2, complex_hoppings)
        ge, _ = identical_vector_estimator(fdm, model_geometry, rng)
        norbitals, nhopping = ge.n, length(tbp.bond_ids)

        # local measurements initialized to zero
        names = ("onsite_energy", "bare_hopping_energy", "hopping_energy", "hopping_amplitude", "hopping_inversion")
        local_measurements = Dict{String, Vector{ComplexF64}}()
        for name in names, suffix in ("", "_up", "_dn")
            local_measurements[name * suffix] = zeros(ComplexF64, name == "onsite_energy" ? norbitals : nhopping)
        end
        make_tight_binding_measurements!(local_measurements, tbp, fpi, ge)

        # energies are the same for both spin species, with the total their sum
        for a in 1:norbitals
            e = measure_onsite_energy(ge, tbp, a)
            @test local_measurements["onsite_energy_up"][a] ≈ e
            @test local_measurements["onsite_energy_dn"][a] ≈ e
            @test local_measurements["onsite_energy"][a] ≈ 2e
        end
        for hopping_id in 1:nhopping
            for (name, value) in (
                ("bare_hopping_energy", measure_bare_hopping_energy(ge, tbp, hopping_id)),
                ("hopping_energy", measure_hopping_energy(ge, fpi, tbp, hopping_id))
            )
                @test local_measurements[name * "_up"][hopping_id] ≈ value
                @test local_measurements[name * "_dn"][hopping_id] ≈ value
                @test local_measurements[name][hopping_id] ≈ 2value
            end
            # hopping amplitudes and inversions are the same for both spin species, with the total their average
            for (name, value) in (
                ("hopping_amplitude", measure_hopping_amplitude(tbp, fpi, hopping_id)),
                ("hopping_inversion", measure_hopping_inversion(tbp, fpi, hopping_id))
            )
                @test local_measurements[name * "_up"][hopping_id] ≈ value
                @test local_measurements[name * "_dn"][hopping_id] ≈ value
                @test local_measurements[name][hopping_id] ≈ value
            end
        end
    end
end
