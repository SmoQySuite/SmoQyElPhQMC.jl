# The density-density correlation for spin species σ and σ′ is
#   D(r,τ) = (1/N) ∑ᵢ ⟨n_{σ,a}(i+r,τ)⋅n_{σ′,b}(i,0)⟩,
# which by Wick's theorem, with the same Green's function G for both spin species, is
#   D(r,τ) = (1/N) ∑ᵢ [ (1 - G(a,i+r,τ|a,i+r,τ))⋅(1 - G(b,i,0|b,i,0)) - δ(σ,σ′)⋅G(b,i,0|a,i+r,τ)⋅G(a,i+r,τ|b,i,0) ]
#          = (n_a + n_b - 1) + (1/N) ∑ᵢ G(a,i+r,τ|a,i+r,τ)⋅G(b,i,0|b,i,0) - δ(σ,σ′)⋅(1/N) ∑ᵢ G(b,i,0|a,i+r,τ)⋅G(a,i+r,τ|b,i,0),
# where n_a = 1 - (1/N)∑ᵢ G(a,i,τ|a,i,τ) is the average density of orbital species a for a single spin species. The
# terms linear in G are replaced by the average densities, which is exact as the sum over i averages over translations.
# Summing over σ and σ′ gives the density correlation for n = n₊ + n₋, in which the first two terms appear four times
# and the last, from the two pairs with σ = σ′, twice.

# measure the density-density correlation ⟨n_a(i+r,τ)⋅n_b(i,0)⟩ for n = n₊ + n₋, summed over spin species
function measure_density_correlation!(
    DD::AbstractArray{Complex{E}, Dp1},
    greens_estimator::GreensEstimator{E, D},
    a::Int, b::Int, coef::T = 1.0
) where {Dp1, D, E<:AbstractFloat, T<:Number}

    # DD(r,τ) = DD(r,τ) + 4⋅(n_a + n_b - 1), the terms linear in G for all four pairs of spin species
    na = measure_n(greens_estimator, a)
    nb = measure_n(greens_estimator, b)
    @. DD = DD + 4 * coef * (na + nb - 1)

    # zero displacement
    z = @SVector zeros(Int, D)

    # DD(r,τ) = DD(r,τ) + 4⋅(1/N) ∑ᵢ G(a,i+r,τ|a,i+r,τ)⋅G(b,i,0|b,i,0), for all four pairs of spin species
    measure_GΔΔ_G00!(
        DD, greens_estimator,
        (a, a, b, b), z, z, z, z, 4*coef
    )

    # DD(r,τ) = DD(r,τ) - 2⋅(1/N) ∑ᵢ G(b,i,0|a,i+r,τ)⋅G(a,i+r,τ|b,i,0), for the two pairs of spin species with σ = σ′
    measure_G0Δ_GΔ0!(
        DD, greens_estimator,
        (b, a, a, b), z, z, z, z, -2*coef
    )

    return nothing
end

# measure the spin-resolved density-density correlation ⟨n_{σ,a}(i+r,τ)⋅n_{σ′,b}(i,0)⟩
function measure_density_correlation!(
    DD::AbstractArray{Complex{E}, Dp1},
    greens_estimator::GreensEstimator{E, D},
    a::Int, b::Int, σ::Int, σ′::Int,
    coef::T = 1.0
) where {Dp1, D, E<:AbstractFloat, T<:Number}

    # DD(r,τ) = DD(r,τ) + (n_a + n_b - 1), the terms linear in G
    na = measure_n(greens_estimator, a)
    nb = measure_n(greens_estimator, b)
    @. DD = DD + coef * (na + nb - 1)

    # zero displacement
    z = @SVector zeros(Int, D)

    # DD(r,τ) = DD(r,τ) + (1/N) ∑ᵢ G(a,i+r,τ|a,i+r,τ)⋅G(b,i,0|b,i,0)
    measure_GΔΔ_G00!(
        DD, greens_estimator,
        (a, a, b, b), z, z, z, z, coef
    )

    # if equal spin
    if σ == σ′

        # DD(r,τ) = DD(r,τ) - (1/N) ∑ᵢ G(b,i,0|a,i+r,τ)⋅G(a,i+r,τ|b,i,0)
        measure_G0Δ_GΔ0!(
            DD, greens_estimator,
            (b, a, a, b), z, z, z, z, -coef
        )
    end

    return nothing
end
