# measure the pair correlation
#   P(r,τ) = (1/N) ∑ᵢ ⟨Δ_{i+r}(τ)⋅Δᵀ_i(0)⟩,
# where the bond bτ = (b → a, r′) defines the pair creation operator at imaginary time τ,
#   Δᵀ_i = aᵀ_{₊,i+r′}⋅bᵀ_{₋,i},
# and the bond b0 = (d → c, r″) defines the pair creation operator Δᵀ_i = cᵀ_{₊,i+r″}⋅dᵀ_{₋,i} at time zero, so that
# the orbitals of a bond are (b, a) for an electron on orbital a displaced by r′ from one on orbital b.
# By Wick's theorem, as the two electrons have opposite spin,
#   P(r,τ) = (1/N) ∑ᵢ G₊(a,i+r+r′,τ|c,i+r″,0)⋅G₋(b,i+r,τ|d,i,0),
# where G₊ = G₋ = G are both estimated with the same random vectors.
function measure_pair_correlation!(
    PP::AbstractArray{Complex{E}, Dp1},
    greens_estimator::GreensEstimator{E, D},
    bτ::Bond{D}, b0::Bond{D}, coef::T = 1.0
) where {Dp1, D, E<:AbstractFloat, T<:Number}

    # orbitals and displacements of the pair operators at τ and at zero
    b, a = bτ.orbitals
    r′ = bτ.displacement
    d, c = b0.orbitals
    r″ = b0.displacement
    z = @SVector zeros(Int, D)

    # PP(r,τ) = PP(r,τ) + (1/N) ∑ᵢ G₊(a,i+r+r′,τ|c,i+r″,0)⋅G₋(b,i+r,τ|d,i,0)
    measure_GΔ0_GΔ0!(
        PP, greens_estimator,
        (a, c, b, d),
        r′, r″, z, z,
        coef
    )

    return nothing
end
