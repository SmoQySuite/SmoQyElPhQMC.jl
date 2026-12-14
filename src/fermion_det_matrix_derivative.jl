# Derivative of the fermion determinant matrix M with respect to the phonon fields x.
#
# M has the identity on its diagonal, -B[l] on its lower diagonal and +B[1] in its top-right corner,
# so for vectors u and v with imaginary time running fastest
#   ⟨u|∂M/∂x|v⟩ = Σ_l ⟨u[l]|∂B[l]/∂x|w[l]⟩,   w[l] = -v[l-1] for l > 1,   w[1] = +v[Lτ].
# The propagators are
#   Sym:  B[l] = Γ[l]⋅exp(-Δτ⋅V[l])⋅Γ[l]ᵀ,   Γ[l] = Γ_Nc[l]⋯Γ_1[l] ≈ exp(-Δτ⋅K[l]/2),
#   Asym: B[l] = exp(-Δτ⋅V[l])⋅Γ[l],          Γ[l] = Γ_Nc[l]⋯Γ_1[l] ≈ exp(-Δτ⋅K[l]),
# where Γ_c[l] is the Hermitian checkerboard matrix for color c. Holstein couplings enter through
# V[l] and SSH couplings through K[l], and ∂B[l]/∂x follows from the product rule, using
#   ∂Γ_c/∂x = -Δτ′⋅(∂K_c/∂x)⋅Γ_c,   Δτ′ = Δτ/2 (Sym) or Δτ (Asym).
# This identity is exact because the hoppings within a color act on disjoint pairs of orbitals,
# and on each pair ∂K_c/∂x commutes with K_c. That holds because the phase of each hopping is
# independent of x: SSH couplings only modulate the hopping amplitude, and a twist angle phase
# multiplies the bare hopping and its SSH couplings alike.
# The arrays fermion_det_matrix.tmp1 and tmp2 are used as scratch space.

# calculate ν⋅Re[⟨u|∂M/∂x|v⟩] and add it to νRe∂M∂x
function mul_νRe∂M∂x!(
    νRe∂M∂x::AbstractMatrix{E},
    ν::E,
    u::AbstractVecOrMat,
    v::AbstractVecOrMat,
    fermion_det_matrix::SymFermionDetMatrix{T,E},
    elph::ElectronPhononParameters{T,E},
) where {T<:Number, E<:AbstractFloat}

    (; expnΔτV, coshΔτt, sinhΔτt, checkerboard_neighbor_table,
       checkerboard_colors, checkerboard_perm) = fermion_det_matrix
    v′, u′ = fermion_det_matrix.tmp1, fermion_det_matrix.tmp2
    Δτ = elph.Δτ
    ssh_parameters = elph.ssh_parameters_up
    holstein_parameters = elph.holstein_parameters_up
    (; Nssh) = ssh_parameters
    (; Nholstein) = holstein_parameters

    # u and v must not share memory with the scratch arrays used below
    check_no_scratch_alias(fermion_det_matrix, u, v)

    u = reshaped(u, size(u′))
    v = reshaped(v, size(v′))

    # number of checkerboard colors
    Ncolors = length(checkerboard_colors)

    # v′[l] = v[l-1]
    circshift!(v′, v, (1,0))

    # v′[l] = w[l], where w[l] = -v[l-1] for l > 1 and w[1] = +v[Lτ]
    @views @. v′[2:end,:] = -v′[2:end,:]

    # v′[l] = Γ[l]ᵀ|w[l]⟩
    checkerboard_lmul!(v′, checkerboard_neighbor_table, coshΔτt, sinhΔτt, adjoint = true)

    # v′[l] = exp(-Δτ⋅V[l])⋅Γ[l]ᵀ|w[l]⟩
    @. v′ = expnΔτV * v′

    # v′[l] = B[l]|w[l]⟩ = Γ[l]⋅exp(-Δτ⋅V[l])⋅Γ[l]ᵀ|w[l]⟩
    checkerboard_lmul!(v′, checkerboard_neighbor_table, coshΔτt, sinhΔτt, adjoint = false)

    # u′[l] = u[l]
    copyto!(u′, u)

    # Γ[l] is not Hermitian, so Γ[l] and Γ[l]ᵀ must be distinguished, although each Γ_c[l] is Hermitian.

    # First, evaluate terms from ⟨u[l]|[∂Γ[l]/∂x]⋅exp(-Δτ⋅V[l])⋅Γ[l]ᵀ|w[l]⟩.
    # At this point |u′[l]⟩ = |u[l]⟩ and |v′[l]⟩ = B[l]|w[l]⟩ = Γ[l]⋅exp(-Δτ⋅V[l])⋅Γ[l]ᵀ|w[l]⟩.
    # Either branch below ends with |u′[l]⟩ = Γ[l]ᵀ|u[l]⟩ and |v′[l]⟩ = Γ[l]⁻¹⋅B[l]|w[l]⟩ = exp(-Δτ⋅V[l])⋅Γ[l]ᵀ|w[l]⟩.

    # check if there are any ssh couplings
    if Nssh > 0
        # iterate over checkerboard colors in reverse order, c = Nc, …, 1
        for color in Ncolors:-1:1
            # calculate -ν⋅Re[⟨u′|Δτ⋅∂Kc/∂x|v′⟩]
            _mul_νReΔτ∂Kc∂x!(νRe∂M∂x, -ν, u′, v′, fermion_det_matrix, elph, Δτ/2, color)
            # |u′⟩ := Γ_c|u′⟩ = Γ_cᵀ|u′⟩
            checkerboard_lmul!(
                u′, checkerboard_neighbor_table, coshΔτt, sinhΔτt,
                adjoint = false, interval = checkerboard_colors[color]
            )
            # |v′⟩ := Γ_c⁻¹|v′⟩
            checkerboard_ldiv!(
                v′, checkerboard_neighbor_table, coshΔτt, sinhΔτt,
                adjoint = false, interval = checkerboard_colors[color]
            )
        end
    else
        # |u′⟩ := Γᵀ|u′⟩
        checkerboard_lmul!(
            u′, checkerboard_neighbor_table, coshΔτt, sinhΔτt,
            adjoint = true
        )
        # |v′⟩ := Γ⁻¹|v′⟩
        checkerboard_ldiv!(
            v′, checkerboard_neighbor_table, coshΔτt, sinhΔτt,
            adjoint = false
        )
    end

    # Second, evaluate terms from ⟨u[l]|Γ[l]⋅[∂exp(-Δτ⋅V[l])/∂x]⋅Γ[l]ᵀ|w[l]⟩.
    # At this point |u′[l]⟩ = Γ[l]ᵀ|u[l]⟩ and |v′[l]⟩ = exp(-Δτ⋅V[l])⋅Γ[l]ᵀ|w[l]⟩.

    # check if there are any holstein couplings
    if Nholstein > 0
        # calculate -ν⋅Re[⟨u′|Δτ⋅∂V/∂x|v′⟩]
        _mul_νReΔτ∂V∂x!(νRe∂M∂x, -ν, u′, v′, elph)
    end

    # |u′[l]⟩ := exp(-Δτ⋅V[l])|u′[l]⟩ so that |u′[l]⟩ = exp(-Δτ⋅V[l])⋅Γ[l]ᵀ|u[l]⟩
    @. u′ *= expnΔτV

    # |v′[l]⟩ := exp(+Δτ⋅V[l])|v′[l]⟩ so that |v′[l]⟩ = Γ[l]ᵀ|w[l]⟩
    @. v′ *= inv(expnΔτV)

    # Lastly, evaluate terms from ⟨u[l]|Γ[l]⋅exp(-Δτ⋅V[l])⋅[∂Γ[l]ᵀ/∂x]|w[l]⟩, where Γ[l]ᵀ = Γ_1[l]⋯Γ_Nc[l].

    # check if there are any ssh couplings
    if Nssh > 0
        # iterate over checkerboard colors in order, c = 1, …, Nc
        for color in 1:Ncolors
            # calculate -ν⋅Re[⟨u′|Δτ⋅∂Kc/∂x|v′⟩]
            _mul_νReΔτ∂Kc∂x!(νRe∂M∂x, -ν, u′, v′, fermion_det_matrix, elph, Δτ/2, color)
            # |u′⟩ := Γ_c|u′⟩ = Γ_cᵀ|u′⟩
            checkerboard_lmul!(
                u′, checkerboard_neighbor_table, coshΔτt, sinhΔτt,
                adjoint = false, interval = checkerboard_colors[color]
            )
            # |v′⟩ := Γ_c⁻¹|v′⟩
            checkerboard_ldiv!(
                v′, checkerboard_neighbor_table, coshΔτt, sinhΔτt,
                adjoint = false, interval = checkerboard_colors[color]
            )
        end
    end

    return nothing
end

# calculate ν⋅Re[⟨u|∂M/∂x|v⟩] and add it to νRe∂M∂x
function mul_νRe∂M∂x!(
    νRe∂M∂x::AbstractMatrix{E},
    ν::E,
    u::AbstractVecOrMat,
    v::AbstractVecOrMat,
    fermion_det_matrix::AsymFermionDetMatrix{T,E},
    elph::ElectronPhononParameters{T,E}
) where {T<:Number, E<:AbstractFloat}

    (; expnΔτV, coshΔτt, sinhΔτt, checkerboard_neighbor_table,
       checkerboard_colors, checkerboard_perm) = fermion_det_matrix
    v′, u′ = fermion_det_matrix.tmp1, fermion_det_matrix.tmp2
    Δτ = elph.Δτ
    ssh_parameters = elph.ssh_parameters_up
    holstein_parameters = elph.holstein_parameters_up
    (; Nssh) = ssh_parameters
    (; Nholstein) = holstein_parameters

    # u and v must not share memory with the scratch arrays used below
    check_no_scratch_alias(fermion_det_matrix, u, v)

    u = reshaped(u, size(u′))
    v = reshaped(v, size(v′))

    # number of checkerboard colors
    Ncolors = length(checkerboard_colors)

    # v′[l] = v[l-1]
    circshift!(v′, v, (1,0))

    # v′[l] = w[l], where w[l] = -v[l-1] for l > 1 and w[1] = +v[Lτ]
    @views @. v′[2:end,:] = -v′[2:end,:]

    # v′[l] = Γ[l]|w[l]⟩
    checkerboard_lmul!(v′, checkerboard_neighbor_table, coshΔτt, sinhΔτt, adjoint = false)

    # v′[l] = B[l]|w[l]⟩ = exp(-Δτ⋅V[l])⋅Γ[l]|w[l]⟩
    @. v′ = expnΔτV * v′

    # u′[l] = u[l]
    copyto!(u′, u)

    # First, evaluate terms from ⟨u[l]|[∂exp(-Δτ⋅V[l])/∂x]⋅Γ[l]|w[l]⟩.
    # At this point |u′[l]⟩ = |u[l]⟩ and |v′[l]⟩ = B[l]|w[l]⟩ = exp(-Δτ⋅V[l])⋅Γ[l]|w[l]⟩.

    # check if there are any holstein couplings
    if Nholstein > 0
        # calculate -ν⋅Re[⟨u′|Δτ⋅∂V/∂x|v′⟩]
        _mul_νReΔτ∂V∂x!(νRe∂M∂x, -ν, u′, v′, elph)
    end

    # Second, evaluate terms from ⟨u[l]|exp(-Δτ⋅V[l])⋅[∂Γ[l]/∂x]|w[l]⟩.

    # check if there are any ssh couplings
    if Nssh > 0
        # |u′[l]⟩ := exp(-Δτ⋅V[l])|u′[l]⟩ so that |u′[l]⟩ = exp(-Δτ⋅V[l])|u[l]⟩
        @. u′ = expnΔτV * u′
        # |v′[l]⟩ := exp(+Δτ⋅V[l])|v′[l]⟩ so that |v′[l]⟩ = Γ[l]|w[l]⟩
        @. v′ = v′ / expnΔτV
        # iterate over checkerboard colors in reverse order, c = Nc, …, 1
        for color in Ncolors:-1:1
            # calculate -ν⋅Re[⟨u′|Δτ⋅∂Kc/∂x|v′⟩]
            _mul_νReΔτ∂Kc∂x!(νRe∂M∂x, -ν, u′, v′, fermion_det_matrix, elph, Δτ, color)
            # |u′⟩ := Γ_c|u′⟩ = Γ_cᵀ|u′⟩
            checkerboard_lmul!(
                u′, checkerboard_neighbor_table, coshΔτt, sinhΔτt,
                adjoint = false, interval = checkerboard_colors[color]
            )
            # |v′⟩ := Γ_c⁻¹|v′⟩
            checkerboard_ldiv!(
                v′, checkerboard_neighbor_table, coshΔτt, sinhΔτt,
                adjoint = false, interval = checkerboard_colors[color]
            )
        end
    end

    return nothing
end


# calculate ν⋅Re[⟨u′|Δτ⋅∂Kc/∂x|v′⟩] and add it to νRe∂M∂x, where Kc is the kinetic energy matrix
# associated with one of the checkerboard colors. Each SSH coupling c modulates the hopping
# t[j,i] = t̄[j,i] - Σₙ αₙ[c]⋅(x[p′] - x[p])ⁿ, so with K[j,i] = -t[j,i] and K[i,j] = K[j,i]*
# the derivative with respect to x[p′] is ∂K[j,i]/∂(x[p′] - x[p]) and with respect to x[p] its negative.
function _mul_νReΔτ∂Kc∂x!(
    νRe∂M∂x::AbstractMatrix{E},
    ν::E,
    u′::AbstractMatrix,
    v′::AbstractMatrix,
    fermion_det_matrix::FermionDetMatrix{T,E},
    elph::ElectronPhononParameters{T,E},
    Δτ::E,
    color::Int
) where {T<:Number, E<:AbstractFloat}

    (; checkerboard_neighbor_table, checkerboard_colors, checkerboard_perm) = fermion_det_matrix
    (; x, phonon_parameters) = elph
    ssh_parameters = elph.ssh_parameters_up
    (; α, α2, α3, α4, coupling_to_phonon, hopping_to_couplings) = ssh_parameters
    (; M) = phonon_parameters

    # iterate over hoppings in current checkerboard color
    for n in checkerboard_colors[color]
        # get hopping index
        h = checkerboard_perm[n]
        # get hopping to couplings map
        h_to_c = hopping_to_couplings[h]
        # check if there are any ssh couplings to current hopping
        if !isempty(h_to_c)
            # iterate over ssh couplings associated with hopping
            for c in h_to_c
                # get the pair of phonons getting coupled
                p  = coupling_to_phonon[1,c]
                p′ = coupling_to_phonon[2,c]
                # whether the mass is finite for the two phonon modes
                finite_mass_p  = isfinite(M[p])
                finite_mass_p′ = isfinite(M[p′])
                # get the pair of orbitals connected by the hopping
                i = checkerboard_neighbor_table[1,n]
                j = checkerboard_neighbor_table[2,n]
                # iterate over imaginary time slices
                for l in axes(x,2)
                    # calculate relative phonon position (x′ - x)
                    Δx = x[p′,l] - x[p,l]
                    # calculate Δτ⋅∂Kc[j,i]/∂(x′ - x)
                    ΔτdKcdx_ji = Δτ * (α[c] + 2*α2[c]*Δx + 3*α3[c]*Δx^2 + 4*α4[c]*Δx^3)
                    # calculate ν⋅Re[⟨u′|Δτ⋅∂Kc/∂x|v′⟩]
                    val = ν * real( conj(u′[l,j]) * ΔτdKcdx_ji * v′[l,i] + conj(u′[l,i]) * conj(ΔτdKcdx_ji) * v′[l,j] )
                    # record the derivative for phonon p if mass is finite
                    if finite_mass_p
                        νRe∂M∂x[p,l] -= val
                    end
                    # record the derivative for phonon p′ if mass is finite
                    if finite_mass_p′
                        νRe∂M∂x[p′,l] += val
                    end
                end
            end
        end
    end

    return nothing
end


# calculate ν⋅Re[⟨u′|Δτ⋅∂V/∂x|v′⟩] and add it to ν∂M∂x
function _mul_νReΔτ∂V∂x!(
    ν∂M∂x::AbstractMatrix{E},
    ν::E,
    u′::AbstractMatrix,
    v′::AbstractMatrix,
    elph::ElectronPhononParameters{T,E},
) where {T<:Number, E<:AbstractFloat}

    (; β, Δτ, x, phonon_parameters) = elph
    holstein_parameters = elph.holstein_parameters_up
    (; α, α2, α3, α4, coupling_to_phonon, coupling_to_site, Nholstein) = holstein_parameters
    (; M) = phonon_parameters

    # iterate over holstein couplings
    for c in 1:Nholstein
        # get the phonon associated with the coupling
        p = coupling_to_phonon[c]
        # get the orbital whose density is getting coupled to
        i = coupling_to_site[c]
        # if phonon mass is finite
        if isfinite(M[p])
            # iterate over imaginary time slices
            for l in axes(x,2)
                # calculate Δτ⋅∂V/∂x
                ΔτdVdx = Δτ * (α[c] + 2*α2[c]*x[p,l] + 3*α3[c]*x[p,l]^2 + 4*α4[c]*x[p,l]^3)
                # calculate ν⋅Re[⟨u′|Δτ⋅∂V/∂x|v′⟩]
                ν∂M∂x[p,l] += ν * real(conj(u′[l,i]) * ΔτdVdx * v′[l,i])
            end
        end
    end

    return nothing
end

# throw an error if any of the arrays share memory with the scratch arrays of the fermion determinant matrix
function check_no_scratch_alias(fermion_det_matrix::FermionDetMatrix, arrays::AbstractArray...)

    (; tmp1, tmp2) = fermion_det_matrix
    for a in arrays
        if Base.mightalias(a, tmp1) || Base.mightalias(a, tmp2)
            throw(ArgumentError("input arrays must not share memory with fermion_det_matrix.tmp1 or fermion_det_matrix.tmp2"))
        end
    end

    return nothing
end
