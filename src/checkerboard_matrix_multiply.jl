# perform matrix-vector multiply with checkerboard matrix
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


# checkerboard left multiply
function checkerboard_lmul!(
    v::AbstractVecOrMat{T},
    neighbor_table::Matrix{Int},
    coshΔτt::Matrix{E},
    sinhΔτt::Matrix{F};
    adjoint::Bool = false,
    interval::UnitRange{Int} = 1:size(neighbor_table,2)
) where {T<:Number, E<:Real, F<:Number}

    # number of imaginary-time slice
    Lτ = size(coshΔτt, 1)
    
    # number of orbitals in lattice
    N = length(v) ÷ Lτ

    # reshaped if vector to matrix
    u = (ndims(v) == 2) ? v : reshaped(v, (Lτ, N))

    # check array sizes are consistent before using @inbounds
    check_checkerboard_sizes(u, neighbor_table, coshΔτt, sinhΔτt, interval)

    # if adjoint, then reverse the order the hoppings are iterated over
    if adjoint
        interval = reverse(interval)
    end

    # iterate over specified sequence of hoppings
    @inbounds for h in interval
        # get the pair of orbitals connected by hopping h
        i = neighbor_table[1, h]
        j = neighbor_table[2, h]
        # construct relevant views
        u_i = @view u[:,i]
        u_j = @view u[:,j]
        c = @view coshΔτt[:,h]
        s = @view sinhΔτt[:,h]
        # iterate over imaginary-time slice
        @simd for l in eachindex(u_i)
            # update vector elements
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


# left multiply by inverse of checkerboard matrix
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

    # perform checkerboard multiply
    checkerboard_ldiv!(
        v′, neighbor_table, coshΔτt, sinhΔτt,
        adjoint = adjoint, interval = interval
    )

    return nothing
end

# left multiply by inverse of checkerboard matrix
function checkerboard_ldiv!(
    v::AbstractVecOrMat{T},
    neighbor_table::Matrix{Int},
    coshΔτt::Matrix{E},
    sinhΔτt::Matrix{F};
    adjoint::Bool = false,
    interval::UnitRange{Int} = 1:size(neighbor_table,2)
) where {T<:Number, E<:Real, F<:Number}

    # number of imaginary-time slice
    Lτ = size(coshΔτt, 1)
    
    # number of orbitals in lattice
    N = length(v) ÷ Lτ

    # reshaped if vector to matrix
    u = (ndims(v) == 2) ? v : reshaped(v, (Lτ, N))

    # check array sizes are consistent before using @inbounds
    check_checkerboard_sizes(u, neighbor_table, coshΔτt, sinhΔτt, interval)

    # if not adjoint, then reverse the order the hoppings are iterated over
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
        # iterate over imaginary-time slice
        @simd for l in eachindex(u_i)
            # update vector elements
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
