# make the on-site energy, hopping energy, hopping amplitude and hopping inversion measurements,
# recording the same value for both spin species as the electron-phonon couplings are spin-independent
function make_tight_binding_measurements!(
    local_measurements::Dict{String, Vector{Complex{E}}},
    tight_binding_parameters::TightBindingParameters{T,E},
    fermion_path_integral::FermionPathIntegral{H,T},
    greens_estimator::GreensEstimator{E},
) where {E<:AbstractFloat, T<:Number, H<:Number}

    # number of orbitals in unit cell
    norbital = greens_estimator.n

    # measure on-site energy
    for orbital_id in 1:norbital
        ϵ_onsite = measure_onsite_energy(greens_estimator, tight_binding_parameters, orbital_id)
        local_measurements["onsite_energy_up"][orbital_id] += ϵ_onsite
        local_measurements["onsite_energy_dn"][orbital_id] += ϵ_onsite
        local_measurements["onsite_energy"][orbital_id] += 2 * ϵ_onsite
    end

    # number of types of hopping
    nhopping = length(tight_binding_parameters.bond_ids)

    # iterate over types of hopping
    for hopping_id in 1:nhopping

        # measure bare hopping energy
        ϵ_bare_hopping = measure_bare_hopping_energy(greens_estimator, tight_binding_parameters, hopping_id)
        local_measurements["bare_hopping_energy_up"][hopping_id] += ϵ_bare_hopping
        local_measurements["bare_hopping_energy_dn"][hopping_id] += ϵ_bare_hopping
        local_measurements["bare_hopping_energy"][hopping_id] += 2*ϵ_bare_hopping

        # measure hopping energy
        ϵ_hopping = measure_hopping_energy(greens_estimator, fermion_path_integral, tight_binding_parameters, hopping_id)
        local_measurements["hopping_energy_up"][hopping_id] += ϵ_hopping
        local_measurements["hopping_energy_dn"][hopping_id] += ϵ_hopping
        local_measurements["hopping_energy"][hopping_id] += 2*ϵ_hopping

        # measure hopping amplitude, where the total is the average over spin species
        tbar = measure_hopping_amplitude(tight_binding_parameters, fermion_path_integral, hopping_id)
        local_measurements["hopping_amplitude_up"][hopping_id] += tbar
        local_measurements["hopping_amplitude_dn"][hopping_id] += tbar
        local_measurements["hopping_amplitude"][hopping_id] += tbar

        # measure hopping inversion, where the total is the average over spin species
        tbar = measure_hopping_inversion(tight_binding_parameters, fermion_path_integral, hopping_id)
        local_measurements["hopping_inversion_up"][hopping_id] += tbar
        local_measurements["hopping_inversion_dn"][hopping_id] += tbar
        local_measurements["hopping_inversion"][hopping_id] += tbar
    end

    return nothing
end


# measure the on-site energy (ϵ - μ)⋅⟨n⟩ for a single spin species, averaged over the sites of the specified orbital species
function measure_onsite_energy(
    greens_estimator::GreensEstimator{E},
    tight_binding_parameters::TightBindingParameters{T,E},
    orbital::Int
) where {E<:AbstractFloat, T<:Number}

    (; GR, Rt, N, L, n) = greens_estimator

    # get the chemical potential
    μ = tight_binding_parameters.μ

    # get the on-site energy for each site
    ϵ = reshape(tight_binding_parameters.ϵ, n, L...)

    # get on-site energies for specified orbital species
    ϵ′ = selectdim(ϵ, 1, orbital)

    # get view into random vector based on orbital index
    GR′ = selectdim(GR, 2, orbital)
    Rt′ = selectdim(Rt, 2, orbital)

    # initialize on-site energy to zero
    e = zero(Complex{E})

    # iterate over unit cells
    for u in CartesianIndices(ϵ′)
        # get relevant views
        GR_u = @view GR′[:, u, :]
        Rt_u = @view Rt′[:, u, :]
        # measure on-site energy for current unit cell, with ⟨n⟩ = 1 - G[i,i] averaged over time slices and random vectors
        e += (ϵ′[u] - μ) * sum(1 - GR_u[i] * Rt_u[i] for i in eachindex(Rt_u)) / length(Rt_u)
    end

    # normalize measurement
    e /= N

    return e
end

# measure the bare hopping energy for a single spin species, averaged over the bonds of the specified hopping
# and over imaginary time, using the bare hopping amplitudes
function measure_bare_hopping_energy(
    greens_estimator::GreensEstimator{E},
    tight_binding_parameters::TightBindingParameters{T,E},
    hopping_id::Int
) where {T<:Number, E<:AbstractFloat}

    # get the bare hopping amplitudes associated with the hopping id
    t = @view tight_binding_parameters.t[tight_binding_parameters.hopping_slices[hopping_id]]

    return _measure_hopping_energy(greens_estimator, tight_binding_parameters, hopping_id, t)
end

# measure the hopping energy for a single spin species, averaged over the bonds of the specified hopping
# and over imaginary time, using the modulated hopping amplitudes for each imaginary-time slice
function measure_hopping_energy(
    greens_estimator::GreensEstimator{E},
    fermion_path_integral::FermionPathIntegral{H,T},
    tight_binding_parameters::TightBindingParameters{T,E},
    hopping_id::Int
) where {H<:Number, T<:Number, E<:AbstractFloat}

    # get the modulated hopping amplitudes associated with the hopping id
    t = @view fermion_path_integral.t[tight_binding_parameters.hopping_slices[hopping_id], :]

    return _measure_hopping_energy(greens_estimator, tight_binding_parameters, hopping_id, t)
end

# measure the hopping energy for a single spin species, averaged over the bonds of the specified hopping and over
# imaginary time, where t[m] or t[m,l] is the hopping amplitude for bond m on imaginary-time slice l. For a bond with
# hopping amplitude t from site i to site f, the hopping energy on imaginary-time slice l is
#   h = -t⋅⟨cᵀ(f)⋅c(i)⟩ - tᵀ⋅⟨cᵀ(i)⋅c(f)⟩
#     = +t⋅⟨c(i)⋅cᵀ(f)⟩ + tᵀ⋅⟨c(f)⋅cᵀ(i)⟩ = t⋅G[i,f] + tᵀ⋅G[f,i],
# where i ≠ f, and G[i,f] ≈ GR[i]⋅Rt[f] for each random vector.
function _measure_hopping_energy(
    greens_estimator::GreensEstimator{E},
    tight_binding_parameters::TightBindingParameters{T,E},
    hopping_id::Int,
    t::AbstractVecOrMat
) where {T<:Number, E<:AbstractFloat}

    (; N, n, Lτ, Nrv) = greens_estimator

    # get the neighbor table associated with the hopping id, with one column per bond
    neighbor_table = @view tight_binding_parameters.neighbor_table[:, tight_binding_parameters.hopping_slices[hopping_id]]

    # get views of the random vectors, indexed by imaginary-time slice, site and random vector
    GR = reshape(greens_estimator.GR, (Lτ, N * n, Nrv))
    Rt = reshape(greens_estimator.Rt, (Lτ, N * n, Nrv))

    # initialize hopping energy to zero
    h = zero(Complex{E})

    # iterate over random vectors
    @inbounds for rv in 1:Nrv
        # iterate over bonds
        for m in axes(neighbor_table, 2)
            # get the pair of sites connected by the bond
            i = neighbor_table[1,m] # initial site
            f = neighbor_table[2,m] # final site
            # iterate over imaginary-time slices
            for l in 1:Lτ
                # get the hopping amplitude
                t_if = _hopping_amplitude(t, m, l)
                # h = t⋅G[i,f] + tᵀ⋅G[f,i]
                h += t_if * GR[l,i,rv] * Rt[l,f,rv] + conj(t_if) * GR[l,f,rv] * Rt[l,i,rv]
            end
        end
    end

    # normalize by the number of imaginary-time slices, bonds and random vectors
    h /= (Lτ * size(neighbor_table, 2) * Nrv)

    return h
end

# hopping amplitude for bond m on imaginary-time slice l, for bare hoppings that are the same on every slice
# or for modulated hoppings that depend on the slice
_hopping_amplitude(t::AbstractVector, m::Int, l::Int) = t[m]
_hopping_amplitude(t::AbstractMatrix, m::Int, l::Int) = t[m, l]
