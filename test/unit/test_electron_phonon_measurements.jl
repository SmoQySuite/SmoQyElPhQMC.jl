# Tests for the Holstein and SSH energy measurements. With two identical random vectors R, each estimate equals its
# formula evaluated with Ĝ = (G⋅R)⋅R† in place of G, which is compared with a dense reference.
@testsnippet ElectronPhononSetup begin

    using SmoQyElPhQMC: measure_holstein_energy, measure_ssh_energy, make_electron_phonon_measurements!
    using SmoQyDQMC: measure_phonon_kinetic_energy, measure_phonon_potential_energy, measure_phonon_position_moment

    # a chain with two orbitals per unit cell and two phonon modes, with a Holstein coupling to each orbital,
    # one of them displaced by a unit cell, and an SSH coupling, all with α, α₂, α₃ and α₄ nonzero
    function build_electron_phonon_model(; complex_hoppings::Bool)

        rng = Xoshiro(5)
        β, Δτ, Lc = 0.4, 0.1, 4
        unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0], [0.5]])
        model_geometry = ModelGeometry(unit_cell, lu.Lattice(L = [Lc], periodic = [true]))
        b12 = lu.Bond(orbitals = (1,2), displacement = [0])
        b21 = lu.Bond(orbitals = (2,1), displacement = [1])
        add_bond!(model_geometry, b12)
        add_bond!(model_geometry, b21)
        tight_binding_model = TightBindingModel(
            model_geometry = model_geometry, t_bonds = [b12, b21], t_mean = [1.0, 0.7],
            μ = 0.1, ϵ_mean = [0.2, -0.1], η = complex_hoppings ? [0.3] : nothing
        )
        electron_phonon_model = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tight_binding_model)
        p1 = add_phonon_mode!(electron_phonon_model = electron_phonon_model, phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = 1.0))
        p2 = add_phonon_mode!(electron_phonon_model = electron_phonon_model, phonon_mode = PhononMode(basis_vec = [0.5], Ω_mean = 1.3))
        add_holstein_coupling!(
            electron_phonon_model = electron_phonon_model, model_geometry = model_geometry,
            holstein_coupling = HolsteinCoupling(
                model_geometry = model_geometry, phonon_id = p1, orbital_id = 1, displacement = [0],
                α_mean = 0.7, α2_mean = 0.3, α3_mean = 0.4, α4_mean = 0.2, ph_sym_form = true
            )
        )
        add_holstein_coupling!(
            electron_phonon_model = electron_phonon_model, model_geometry = model_geometry,
            holstein_coupling = HolsteinCoupling(
                model_geometry = model_geometry, phonon_id = p1, orbital_id = 2, displacement = [1],
                α_mean = 0.5, α2_mean = 0.2, α3_mean = 0.3, α4_mean = 0.1, ph_sym_form = false
            )
        )
        add_ssh_coupling!(
            electron_phonon_model = electron_phonon_model, tight_binding_model = tight_binding_model,
            ssh_coupling = SSHCoupling(
                model_geometry = model_geometry, tight_binding_model = tight_binding_model,
                phonon_ids = (p1, p2), bond = b12,
                α_mean = complex_hoppings ? 0.4 + 0.2im : 0.4, α2_mean = 0.1, α3_mean = 0.2, α4_mean = 0.05
            )
        )
        tbp = TightBindingParameters(tight_binding_model = tight_binding_model, model_geometry = model_geometry, rng = rng)
        epp = ElectronPhononParameters(
            β = β, Δτ = Δτ, electron_phonon_model = electron_phonon_model,
            tight_binding_parameters = tbp, model_geometry = model_geometry, rng = rng
        )
        epp.x .= 0.5 .* randn(rng, size(epp.x)...)
        fpi = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ)
        initialize!(fpi, epp)
        fdm = SymFermionDetMatrix(fpi, tol = 1e-12)

        return model_geometry, epp, fdm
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

    # couplings of the specified ID, one per unit cell
    coupling_slice(id, Ncoupling, ncoupling) = (id-1)*(Ncoupling÷ncoupling)+1 : id*(Ncoupling÷ncoupling)

    # reference Holstein energy (α₂⋅x² + α₄⋅x⁴)⋅n + (α⋅x + α₃⋅x³)⋅(n - 1/2), with n = 1 - Ĝ[i,i]
    function reference_holstein_energy(ge, Ĝ, hp, x, holstein_id)
        slice = coupling_slice(holstein_id, hp.Nholstein, hp.nholstein)
        ϵ = zero(ComplexF64)
        for c in slice, l in 1:ge.Lτ
            xv = x[hp.coupling_to_phonon[c], l]
            i = hp.coupling_to_site[c]
            n = 1 - Ĝ[st_index(ge, l, i), st_index(ge, l, i)]
            ϵ += (hp.α2[c] * xv^2 + hp.α4[c] * xv^4) * n
            ϵ += (hp.α[c] * xv + hp.α3[c] * xv^3) * (hp.ph_sym_form[holstein_id] ? n - 0.5 : n)
        end
        return ϵ / (length(slice) * ge.Lτ)
    end

    # reference SSH energy -c⋅Ĝ[j,i] - conj(c)⋅Ĝ[i,j], with c = α⋅Δx + α₂⋅Δx² + α₃⋅Δx³ + α₄⋅Δx⁴
    function reference_ssh_energy(ge, Ĝ, sp, x, ssh_id)
        slice = coupling_slice(ssh_id, sp.Nssh, sp.nssh)
        ϵ = zero(ComplexF64)
        for c in slice, l in 1:ge.Lτ
            Δx = x[sp.coupling_to_phonon[2, c], l] - x[sp.coupling_to_phonon[1, c], l]
            cc = sp.α[c] * Δx + sp.α2[c] * Δx^2 + sp.α3[c] * Δx^3 + sp.α4[c] * Δx^4
            j, i = sp.neighbor_table[1, c], sp.neighbor_table[2, c]
            ϵ += -cc * Ĝ[st_index(ge, l, j), st_index(ge, l, i)] - conj(cc) * Ĝ[st_index(ge, l, i), st_index(ge, l, j)]
        end
        return ϵ / (length(slice) * ge.Lτ)
    end
end

@testitem "Holstein and SSH energies match a dense reference" tags=[:unit] setup=[GreensSetup, ElectronPhononSetup] begin

    rng = Xoshiro(15)
    for complex_hoppings in (false, true)
        model_geometry, epp, fdm = build_electron_phonon_model(; complex_hoppings)
        ge, Ĝ = identical_vector_estimator(fdm, model_geometry, rng)
        hp, sp, x = epp.holstein_parameters_up, epp.ssh_parameters_up, epp.x

        for holstein_id in 1:hp.nholstein
            @test measure_holstein_energy(hp, ge, x, holstein_id) ≈ reference_holstein_energy(ge, Ĝ, hp, x, holstein_id) atol = 1e-12
        end
        for ssh_id in 1:sp.nssh
            @test measure_ssh_energy(sp, ge, x, ssh_id) ≈ reference_ssh_energy(ge, Ĝ, sp, x, ssh_id) atol = 1e-12
        end
    end
end

@testitem "make_electron_phonon_measurements! records both spin species and their total" tags=[:unit] setup=[GreensSetup, ElectronPhononSetup] begin

    rng = Xoshiro(16)
    model_geometry, epp, fdm = build_electron_phonon_model(complex_hoppings = false)
    ge, _ = identical_vector_estimator(fdm, model_geometry, rng)
    hp, sp, x = epp.holstein_parameters_up, epp.ssh_parameters_up, epp.x
    nphonon = epp.phonon_parameters.nphonon

    # local measurements initialized to zero
    local_measurements = Dict{String, Vector{ComplexF64}}()
    for name in ("phonon_kin_energy", "phonon_pot_energy", "X", "X2", "X3", "X4")
        local_measurements[name] = zeros(ComplexF64, nphonon)
    end
    for suffix in ("", "_up", "_dn")
        local_measurements["holstein_energy" * suffix] = zeros(ComplexF64, hp.nholstein)
        local_measurements["ssh_energy" * suffix] = zeros(ComplexF64, sp.nssh)
    end
    local_measurements["dispersion_energy"] = zeros(ComplexF64, epp.dispersion_parameters.ndispersion)
    make_electron_phonon_measurements!(local_measurements, epp, ge)

    # phonon measurements are passed through from SmoQyDQMC
    for phonon_id in 1:nphonon
        @test local_measurements["phonon_kin_energy"][phonon_id] ≈ measure_phonon_kinetic_energy(epp, phonon_id)
        @test local_measurements["phonon_pot_energy"][phonon_id] ≈ measure_phonon_potential_energy(epp, phonon_id)
        for k in 1:4
            name = k == 1 ? "X" : "X$k"
            @test local_measurements[name][phonon_id] ≈ measure_phonon_position_moment(epp, phonon_id, k)
        end
    end

    # energies are the same for both spin species, with the total their sum
    for (name, values) in (
        ("holstein_energy", [measure_holstein_energy(hp, ge, x, id) for id in 1:hp.nholstein]),
        ("ssh_energy", [measure_ssh_energy(sp, ge, x, id) for id in 1:sp.nssh])
    )
        @test local_measurements[name * "_up"] ≈ values
        @test local_measurements[name * "_dn"] ≈ values
        @test local_measurements[name] ≈ 2 .* values
    end
end
