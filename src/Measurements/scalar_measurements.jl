# In the functions below, Rt = conj(R) and GR = G⋅R for each random vector R, so that a single random vector
# gives the estimate Rₙ†⋅G⋅Rₙ = ∑ Rtₙ⋅GRₙ of Tr[G], and (GRₙ)[r]⋅Rtₙ[r] of the diagonal element G[r,r].

# measure the density for a single spin species, averaged over the sites of the specified orbital species
function measure_n(
    greens_estimator::GreensEstimator{T},
    orbital::Int
) where {T}

    Rt′ = selectdim(greens_estimator.Rt, 2, orbital)
    GR′ = selectdim(greens_estimator.GR, 2, orbital)
    n = measure_n(greens_estimator, Rt′, GR′)

    return n
end

# measure the density ⟨n⟩ = 1 - Tr[G]/V for a single spin species, averaged over the sites in Rt and GR,
# which are either all sites or the sites of a single orbital species
function measure_n(
    greens_estimator::GreensEstimator{T},
    Rt::AbstractArray{Complex{T}} = greens_estimator.Rt,
    GR::AbstractArray{Complex{T}} = greens_estimator.GR
) where {T<:AbstractFloat}

    # length(Rt) = (number of sites)⋅Nrv, so this averages over both the sites and the random vectors
    n = 1 - _dotu(Rt, GR)/length(Rt)

    return n
end


# measure ⟨N²⟩, where N is the total number of electrons of both spin species.
# The estimate is of ⟨N̄²⟩, where N̄ = (1/Lτ)⋅∑_τ N(τ) is averaged over imaginary time. As each
# propagator conserves the number of electrons, N(τ) = N for every τ, so that ⟨N̄²⟩ = ⟨N²⟩.
# With the same G = M⁻¹ for both spin species, and the trace running over all of space-time,
#   ⟨N̄²⟩ = 4⋅(Tr[I]-Tr[G])²/Lτ² + 2⋅(Tr[G] - Tr[G²])/Lτ²,
# where the first term is ⟨N̄⟩² and the second the fluctuations of each spin species, with Tr[G²]
# including the unequal-time products G(τ|τ′)⋅G(τ′|τ). Products of traces are estimated using pairs
# of distinct random vectors, as using the same random vector twice would bias the estimate.
function measure_Nsqrd(
    greens_estimator::GreensEstimator{T}
) where {T}

    (; V, Lτ, Nrv) = greens_estimator

    # reshape into matrices where columns correspond to random vectors
    Rt = reshape(greens_estimator.Rt, V, Nrv)
    GR = reshape(greens_estimator.GR, V, Nrv)

    # [I-G]ᵢ = Tr[I] - Rᵢ†⋅G⋅Rᵢ is the estimate of Tr[I-G] from random vector i, stored in ImGᵢ,
    # for which ∑_{i<j} [I-G]ᵢ⋅[I-G]ⱼ = [(∑ᵢ[I-G]ᵢ)² - ∑ᵢ[I-G]ᵢ²]/2
    ImG_sum = zero(Complex{T})
    ImG_sqrd_sum = zero(Complex{T})

    # ∑_{i<j} (Rⱼ†⋅G⋅Rᵢ)⋅(Rᵢ†⋅G⋅Rⱼ) estimates Tr[G²] for each pair
    TrGsqrd = zero(Complex{T})

    # iterate over first random vector
    for i in 1:Nrv
        Rtᵢ = view(Rt, :, i)
        GRᵢ = view(GR, :, i)
        ImGᵢ = V - _dotu(Rtᵢ, GRᵢ)
        ImG_sum += ImGᵢ
        ImG_sqrd_sum += ImGᵢ^2
        # iterate over second random vector
        for j in (i+1):Nrv
            Rtⱼ = view(Rt, :, j)
            GRⱼ = view(GR, :, j)
            TrGsqrd += _dotu(Rtⱼ, GRᵢ) * _dotu(Rtᵢ, GRⱼ)
        end
    end

    # number of pairs of random vectors
    Npairs = binomial(Nrv, 2)

    # ⟨N̄⟩² = 4⋅(Tr[I]-Tr[G])²/Lτ²
    N̄sqrd = 4 * ((ImG_sum^2 - ImG_sqrd_sum)/2) / Npairs / Lτ^2

    # Tr[G] and Tr[G²]
    TrG = V - ImG_sum/Nrv
    TrGsqrd /= Npairs

    Nsqrd = N̄sqrd + 2 * (TrG - TrGsqrd) / Lτ^2

    return Nsqrd
end


# measure the double occupancy for the specified orbital species
function measure_double_occ(
    greens_estimator::GreensEstimator{T},
    orbital::Int
) where {T}

    Rt′ = selectdim(greens_estimator.Rt, 2, orbital)
    GR′ = selectdim(greens_estimator.GR, 2, orbital)
    d = measure_double_occ(greens_estimator, Rt′, GR′)

    return d
end

# measure the double occupancy ⟨n₊n₋⟩ = ⟨(1-G₊[r,r])⋅(1-G₋[r,r])⟩, averaged over the sites in Rt and GR,
# which are either all sites or the sites of a single orbital species. As G₊ = G₋, each product
# is estimated using pairs of distinct random vectors, for which, with aᵢ = 1 - (GRᵢ)[r]⋅Rtᵢ[r],
# ∑_{i<j} aᵢ⋅aⱼ = [(∑ᵢaᵢ)² - ∑ᵢaᵢ²]/2
function measure_double_occ(
    greens_estimator::GreensEstimator{T},
    Rt::AbstractArray{Complex{T}} = greens_estimator.Rt,
    GR::AbstractArray{Complex{T}} = greens_estimator.GR
) where {T<:AbstractFloat}

    # number of random vectors, which correspond to the last dimension
    Nrv = size(Rt, ndims(Rt))

    # number of pairs of random vectors
    Npairs = binomial(Nrv, 2)

    # sites, which correspond to all but the last dimension
    sites = CartesianIndices(axes(Rt)[1:end-1])

    # initialize double occupancy to zero
    d = zero(Complex{T})

    # iterate over sites
    @inbounds for r in sites
        a_sum = zero(Complex{T})
        a2_sum = zero(Complex{T})
        # iterate over random vectors
        for i in 1:Nrv
            # aᵢ = 1 - (G⋅Rᵢ)[r]⋅Rᵢ[r]* is the estimate of 1 - G[r,r] = ⟨n[r]⟩ from random vector i, which is
            # unbiased as E[(G⋅Rᵢ)[r]⋅Rᵢ[r]*] = ∑ₛ G[r,s]⋅E[Rᵢ[s]⋅Rᵢ[r]*] = G[r,r] for E[Rᵢ⋅Rᵢ†] = I
            a = 1 - GR[r, i] * Rt[r, i]
            a_sum += a
            a2_sum += a^2
        end
        # ⟨n₊[r]⋅n₋[r]⟩ = (1 - G[r,r])², for which aᵢ⋅aⱼ with i ≠ j is an unbiased estimate, as random vectors
        # i and j are independent, so that E[aᵢ⋅aⱼ] = E[aᵢ]⋅E[aⱼ]. Only pairs of distinct random vectors are used,
        # as for the other estimates of products of Green's functions, although for random vectors with uniformly
        # distributed phases aᵢ² happens to be unbiased as well, since E[Rᵢ[s]⋅Rᵢ[s′]⋅(Rᵢ[r]*)²] = δ(s,r)⋅δ(s′,r).
        # Summing over the pairs i < j,
        #   ∑_{i<j} aᵢ⋅aⱼ = [(∑ᵢ aᵢ)² - ∑ᵢ aᵢ²]/2,
        # as (∑ᵢ aᵢ)² = ∑ᵢ aᵢ² + 2⋅∑_{i<j} aᵢ⋅aⱼ, which needs O(Nrv) operations rather than O(Nrv²).
        d += (a_sum^2 - a2_sum)/2
    end

    # normalize by the number of pairs and sites
    d /= Npairs * length(sites)

    return d
end


# calculate ∑ x⋅y without conjugating x, so that ∑ Rt⋅GR = R†⋅G⋅R, using BLAS for strided vectors
_dotu(x::AbstractArray, y::AbstractArray) = sum(Base.splat(*), zip(x, y))
_dotu(x::StridedVector{T}, y::StridedVector{T}) where {T<:LinearAlgebra.BlasComplex} = LinearAlgebra.BLAS.dotu(x, y)
