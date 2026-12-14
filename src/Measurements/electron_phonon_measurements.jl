# make the phonon, Holstein, SSH and dispersive phonon coupling measurements, recording the same value
# for both spin species as the electron-phonon couplings are spin-independent
function make_electron_phonon_measurements!(
    local_measurements::Dict{String, Vector{Complex{E}}},
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    greens_estimator::GreensEstimator{E},
) where {E<:AbstractFloat, T<:Number}

    x = electron_phonon_parameters.x
    nphonon = electron_phonon_parameters.phonon_parameters.nphonon::Int # number of phonon modes per unit cell
    nholstein = electron_phonon_parameters.holstein_parameters_up.nholstein::Int # number of types of holstein couplings
    nssh = electron_phonon_parameters.ssh_parameters_up.nssh::Int # number of types of ssh coupling
    ndispersion = electron_phonon_parameters.dispersion_parameters.ndispersion::Int # number of types of dispersive phonon couplings

    # make phonon mode related measurements
    for phonon_id in 1:nphonon
        local_measurements["phonon_kin_energy"][phonon_id] += measure_phonon_kinetic_energy(electron_phonon_parameters, phonon_id)
        local_measurements["phonon_pot_energy"][phonon_id] += measure_phonon_potential_energy(electron_phonon_parameters, phonon_id)
        local_measurements["X"][phonon_id]  += measure_phonon_position_moment(electron_phonon_parameters, phonon_id, 1)
        local_measurements["X2"][phonon_id] += measure_phonon_position_moment(electron_phonon_parameters, phonon_id, 2)
        local_measurements["X3"][phonon_id] += measure_phonon_position_moment(electron_phonon_parameters, phonon_id, 3)
        local_measurements["X4"][phonon_id] += measure_phonon_position_moment(electron_phonon_parameters, phonon_id, 4)
    end

    # make holstein coupling related measurements
    holstein_parameters = electron_phonon_parameters.holstein_parameters_up
    for holstein_id in 1:nholstein
        ϵ_hol = measure_holstein_energy(holstein_parameters, greens_estimator, x, holstein_id)
        local_measurements["holstein_energy_up"][holstein_id] += ϵ_hol
        local_measurements["holstein_energy_dn"][holstein_id] += ϵ_hol
        local_measurements["holstein_energy"][holstein_id] += 2 * ϵ_hol
    end

    # make ssh coupling related measurements
    ssh_parameters = electron_phonon_parameters.ssh_parameters_up
    for ssh_id in 1:nssh
        ϵ_ssh = measure_ssh_energy(ssh_parameters, greens_estimator, x, ssh_id)
        local_measurements["ssh_energy_up"][ssh_id] += ϵ_ssh
        local_measurements["ssh_energy_dn"][ssh_id] += ϵ_ssh
        local_measurements["ssh_energy"][ssh_id] += 2 * ϵ_ssh
    end

    # make dispersive phonon coupling related measurements
    for dispersion_id in 1:ndispersion
        local_measurements["dispersion_energy"][dispersion_id] += measure_dispersion_energy(electron_phonon_parameters, dispersion_id)
    end

    return nothing
end

# measure the Holstein interaction energy for a single spin species, averaged over the couplings of the specified
# holstein ID and over imaginary time. For the coupling of phonon mode p to the orbital at site i,
#   ϵ = (α₂⋅xₚ² + α₄⋅xₚ⁴)⋅⟨nᵢ⟩ + (α⋅xₚ + α₃⋅xₚ³)⋅(⟨nᵢ⟩ - 1/2),
# where the -1/2 shift is present only for the particle-hole symmetric form, and ⟨nᵢ⟩ = 1 - G[i,i].
function measure_holstein_energy(
    holstein_parameters::HolsteinParameters{E},
    greens_estimator::GreensEstimator{E},
    x::Matrix{E},
    holstein_id::Int
) where {E<:AbstractFloat}

    (; nholstein, Nholstein, α, α2, α3, α4, coupling_to_site, coupling_to_phonon, ph_sym_form) = holstein_parameters
    (; Nrv, N, n, Lτ) = greens_estimator

    # get views of the random vectors, indexed by imaginary-time slice, site and random vector
    GR = reshape(greens_estimator.GR, Lτ, N*n, Nrv)
    Rt = reshape(greens_estimator.Rt, Lτ, N*n, Nrv)

    # get the couplings associated with the holstein ID, one per unit cell
    Nunitcell = Nholstein ÷ nholstein
    slice = (holstein_id-1)*Nunitcell+1 : holstein_id*Nunitcell
    α′  = @view α[slice]
    α2′ = @view α2[slice]
    α3′ = @view α3[slice]
    α4′ = @view α4[slice]
    cts = @view coupling_to_site[slice]
    ctp = @view coupling_to_phonon[slice]

    # if using particle-hole symmetric form
    ph_sym = ph_sym_form[holstein_id]

    # initialize holstein electron-phonon coupling energy to zero
    ϵ_hol = zero(Complex{E})

    # iterate over couplings
    for u in eachindex(ctp)
        # get the phonon mode and the site of the orbital it couples to
        p = ctp[u]
        i = cts[u]
        # iterate over imaginary-time slices
        for l in 1:Lτ
            # estimate the density ⟨nᵢ⟩ = 1 - G[i,i] using all random vectors
            n_il = zero(Complex{E})
            for rv in 1:Nrv
                n_il += 1 - GR[l, i, rv] * Rt[l, i, rv]
            end
            n_il /= Nrv
            # get phonon field
            x_pl = x[p, l]
            # calculate holstein interaction energy
            ϵ_hol += (α2′[u]*x_pl^2 + α4′[u]*x_pl^4) * n_il
            ϵ_hol += (α′[u]*x_pl + α3′[u]*x_pl^3) * (ph_sym ? n_il - one(E)/2 : n_il)
        end
    end

    # normalize by the number of couplings and imaginary-time slices
    ϵ_hol /= (length(ctp) * Lτ)

    return ϵ_hol
end

# measure the SSH interaction energy for a single spin species, averaged over the couplings of the specified
# SSH ID and over imaginary time. For the coupling of phonon modes p and p′ to the bond from site j to site i,
#   ϵ = c⋅⟨cᵀᵢ⋅cⱼ⟩ + cᵀ⋅⟨cᵀⱼ⋅cᵢ⟩ = -c⋅G[j,i] - cᵀ⋅G[i,j],
# where c = α⋅Δx + α₂⋅Δx² + α₃⋅Δx³ + α₄⋅Δx⁴ with Δx = xₚ′ - xₚ, and i ≠ j.
function measure_ssh_energy(
    ssh_parameters::SSHParameters{T},
    greens_estimator::GreensEstimator{E},
    x::Matrix{E},
    ssh_id::Int
) where {T<:Number, E<:AbstractFloat}

    (; nssh, Nssh, α, α2, α3, α4) = ssh_parameters
    (; Nrv, N, n, Lτ) = greens_estimator

    # get views of the random vectors, indexed by imaginary-time slice, site and random vector
    GR = reshape(greens_estimator.GR, Lτ, N*n, Nrv)
    Rt = reshape(greens_estimator.Rt, Lτ, N*n, Nrv)

    # get the couplings associated with the SSH ID, one per unit cell
    Nunitcell = Nssh ÷ nssh
    slice = (ssh_id-1)*Nunitcell+1 : ssh_id*Nunitcell
    α′  = @view α[slice]
    α2′ = @view α2[slice]
    α3′ = @view α3[slice]
    α4′ = @view α4[slice]
    nt  = @view ssh_parameters.neighbor_table[:, slice]
    ctp = @view ssh_parameters.coupling_to_phonon[:, slice]

    # initialize ssh energy to zero
    ϵ_ssh = zero(Complex{E})

    # iterate over couplings
    for u in axes(ctp, 2)
        # get pair of sites
        j, i = nt[1,u], nt[2,u]
        # get pair of phonon modes
        p, p′ = ctp[1,u], ctp[2,u]
        # iterate over imaginary-time slices
        for l in 1:Lτ
            # get relative phonon displacement
            Δx = x[p′, l] - x[p, l]
            # calculate coupling
            c = α′[u] * Δx + α2′[u] * Δx^2 + α3′[u] * Δx^3 + α4′[u] * Δx^4
            # estimate ⟨cᵀᵢ⋅cⱼ⟩ = -G[j,i] and ⟨cᵀⱼ⋅cᵢ⟩ = -G[i,j] using all random vectors
            hij = zero(Complex{E})
            hji = zero(Complex{E})
            for rv in 1:Nrv
                hij -= GR[l, j, rv] * Rt[l, i, rv]
                hji -= GR[l, i, rv] * Rt[l, j, rv]
            end
            # calculate interaction energy
            ϵ_ssh += (c * hij + conj(c) * hji) / Nrv
        end
    end

    # normalize by the number of couplings and imaginary-time slices
    ϵ_ssh /= (size(ctp, 2) * Lτ)

    return ϵ_ssh
end
