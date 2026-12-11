# Checkerboard matrix-vector multiplies.
#
# Each hopping h connects a pair of orbitals (i,j). On imaginary-time slice l it acts
# on the (i,j) subspace as the Hermitian 2×2 matrix
#
#   B_h = [ c   s ]      c = coshΔτt[l,h] = cosh(Δτ⋅|t|),
#         [ s*  c ],     s = sinhΔτt[l,h] = (t*/|t|)⋅sinh(Δτ⋅|t|),
#
# and as the identity on every other orbital, where t is the hopping amplitude on slice l.
# The checkerboard matrix applied to the hoppings h ∈ interval = [h₁, h₂] is
#
#   Γ = B_{h₂} ⋯ B_{h₁},
#
# so B_{h₁} is applied to a vector first. Since each B_h is Hermitian, the adjoint
# Γ† = B_{h₁} ⋯ B_{h₂} is applied by iterating over the hoppings in reverse order.
# Because c² - |s|² = 1, the inverse B_h⁻¹ is given by replacing s → -s, so that
# Γ⁻¹ = B_{h₁}⁻¹ ⋯ B_{h₂}⁻¹ and (Γ†)⁻¹ = B_{h₂}⁻¹ ⋯ B_{h₁}⁻¹.
#
# Vectors are stored as Lτ×N arrays, or as vectors of length Lτ⋅N with the imaginary-time
# index running fastest, where N is the number of orbitals. The same Γ (with time-dependent
# hoppings) is applied independently on every imaginary-time slice.

# evaluate v′ = Γ⋅v, or v′ = Γ†⋅v if adjoint = true
function checkerboard_mul!(
    v′::AbstractVecOrMat{T},
    v::AbstractVecOrMat{T},
    neighbor_table::Matrix{Int},
    coshΔτt::Matrix{E},
    sinhΔτt::Matrix{F};
    adjoint::Bool = false,
    interval::UnitRange{Int} = 1:size(neighbor_table,2)
) where {T<:Number, E<:Real, F<:Number}

    # copy vector over
    copyto!(v′, v)
    
    # perform checkerboard multiply
    checkerboard_lmul!(
        v′, neighbor_table, coshΔτt, sinhΔτt,
        adjoint = adjoint, interval = interval
    )

    return nothing
end


# evaluate v = Γ⋅v in-place, or v = Γ†⋅v if adjoint = true
function checkerboard_lmul!(
    v::AbstractVecOrMat{T},
    neighbor_table::Matrix{Int},
    coshΔτt::Matrix{E},
    sinhΔτt::Matrix{F};
    adjoint::Bool = false,
    interval::UnitRange{Int} = 1:size(neighbor_table,2)
) where {T<:Number, E<:Real, F<:Number}

    # number of imaginary-time slices
    Lτ = size(coshΔτt, 1)
    
    # number of orbitals in lattice
    N = length(v) ÷ Lτ

    # reshape vector into matrix if needed
    u = (ndims(v) == 2) ? v : reshaped(v, (Lτ, N))

    # check array sizes are consistent before using @inbounds
    check_checkerboard_sizes(u, neighbor_table, coshΔτt, sinhΔτt, interval)

    # Γ† = B_{h₁} ⋯ B_{h₂}, so reverse the order the hoppings are applied in
    if adjoint
        interval = reverse(interval)
    end

    # iterate over specified sequence of hoppings
    @inbounds for h in interval
        # get the pair of orbitals connected by hopping h
        i = neighbor_table[1, h]
        j = neighbor_table[2, h]
        # construct views
        u_i = @view u[:,i]
        u_j = @view u[:,j]
        c = @view coshΔτt[:,h]
        s = @view sinhΔτt[:,h]
        # iterate over imaginary-time slices
        @simd for l in eachindex(u_i)
            # apply B_h to the (i,j) pair of vector elements
            u_li = u_i[l]
            u_lj = u_j[l]
            c_ij = c[l]
            s_ij = s[l]
            u_i[l] = c_ij * u_li + s_ij * u_lj
            u_j[l] = c_ij * u_lj + conj(s_ij) * u_li
        end
    end

    return nothing
end


# evaluate v′ = Γ⁻¹⋅v, or v′ = (Γ†)⁻¹⋅v if adjoint = true
function checkerboard_ldiv!(
    v′::AbstractVecOrMat{T},
    v::AbstractVecOrMat{T},
    neighbor_table::Matrix{Int},
    coshΔτt::Matrix{E},
    sinhΔτt::Matrix{F};
    adjoint::Bool = false,
    interval::UnitRange{Int} = 1:size(neighbor_table,2)
) where {T<:Number, E<:Real, F<:Number}

    # copy vector
    copyto!(v′, v)

    # perform inverse checkerboard multiply
    checkerboard_ldiv!(
        v′, neighbor_table, coshΔτt, sinhΔτt,
        adjoint = adjoint, interval = interval
    )

    return nothing
end

# evaluate v = Γ⁻¹⋅v in-place, or v = (Γ†)⁻¹⋅v if adjoint = true
function checkerboard_ldiv!(
    v::AbstractVecOrMat{T},
    neighbor_table::Matrix{Int},
    coshΔτt::Matrix{E},
    sinhΔτt::Matrix{F};
    adjoint::Bool = false,
    interval::UnitRange{Int} = 1:size(neighbor_table,2)
) where {T<:Number, E<:Real, F<:Number}

    # number of imaginary-time slices
    Lτ = size(coshΔτt, 1)
    
    # number of orbitals in lattice
    N = length(v) ÷ Lτ

    # reshape vector into matrix if needed
    u = (ndims(v) == 2) ? v : reshaped(v, (Lτ, N))

    # check array sizes are consistent before using @inbounds
    check_checkerboard_sizes(u, neighbor_table, coshΔτt, sinhΔτt, interval)

    # Γ⁻¹ = B_{h₁}⁻¹ ⋯ B_{h₂}⁻¹, so reverse the order the hoppings are applied in
    if !adjoint
        interval = reverse(interval)
    end

    # iterate over specified sequence of hoppings
    @inbounds for h in interval
        # get the pair of orbitals connected by hopping h
        i = neighbor_table[1, h]
        j = neighbor_table[2, h]
        # construct views
        u_i = @view u[:,i]
        u_j = @view u[:,j]
        c = @view coshΔτt[:,h]
        s = @view sinhΔτt[:,h]
        # iterate over imaginary-time slices
        @simd for l in eachindex(u_i)
            # apply B_h⁻¹ to the (i,j) pair of vector elements
            u_li = u_i[l]
            u_lj = u_j[l]
            c_ij = c[l]
            s_ij = s[l]
            u_i[l] = c_ij * u_li - s_ij * u_lj
            u_j[l] = c_ij * u_lj - conj(s_ij) * u_li
        end
    end

    return nothing
end

# check that the arrays passed to a checkerboard multiply have consistent sizes,
# so that the @inbounds loops cannot read or write out of bounds
function check_checkerboard_sizes(
    u::AbstractMatrix,
    neighbor_table::Matrix{Int},
    coshΔτt::Matrix,
    sinhΔτt::Matrix,
    interval::UnitRange{Int}
)

    if size(coshΔτt) != size(sinhΔτt)
        throw(DimensionMismatch("size(coshΔτt) = $(size(coshΔτt)) does not equal size(sinhΔτt) = $(size(sinhΔτt))"))
    end
    if size(neighbor_table, 1) != 2 || size(neighbor_table, 2) != size(coshΔτt, 2)
        throw(DimensionMismatch("size(neighbor_table) = $(size(neighbor_table)) is inconsistent with $(size(coshΔτt, 2)) hoppings"))
    end
    if size(u, 1) != size(coshΔτt, 1)
        throw(DimensionMismatch("vector has $(size(u, 1)) imaginary-time slices, expected $(size(coshΔτt, 1))"))
    end
    if !isempty(interval) && (first(interval) < 1 || last(interval) > size(coshΔτt, 2))
        throw(DimensionMismatch("interval = $(interval) is outside the hopping range $(axes(coshΔτt, 2))"))
    end
    if !isempty(neighbor_table) && (minimum(neighbor_table) < 1 || maximum(neighbor_table) > size(u, 2))
        throw(DimensionMismatch("neighbor_table references orbitals outside 1:$(size(u, 2))"))
    end

    return nothing
end
