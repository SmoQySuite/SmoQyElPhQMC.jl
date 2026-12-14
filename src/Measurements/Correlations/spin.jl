# measure the spin correlation
#   S(r,τ) = (1/N) ∑ᵢ ⟨S^z_a(i+r,τ)⋅S^z_b(i,0)⟩,
# where S^z_a = (n_{₊,a} - n_{₋,a})/2. By Wick's theorem, as G₊ = G₋ = G,
#   S(r,τ) = (1/4) ∑_{σσ′} σ⋅σ′⋅⟨n_{σ,a}(i+r,τ)⋅n_{σ′,b}(i,0)⟩
#          = -(1/2)⋅(1/N) ∑ᵢ G(b,i,0|a,i+r,τ)⋅G(a,i+r,τ|b,i,0),
# as the direct terms G(a,i+r,τ|a,i+r,τ)⋅G(b,i,0|b,i,0) are the same for all four pairs of spin species and cancel,
# leaving the exchange terms of the two pairs with σ = σ′. With G₊ = G₋ the spin-x and spin-y correlations,
# for S^x_a = (aᵀ₊⋅a₋ + aᵀ₋⋅a₊)/2, are the same, so this function measures all three.
# This assumes G₋ = G₊, which holds for real hopping amplitudes. With complex hopping amplitudes whose phases
# are opposite for the two spin species, G₋ = conj(G₊), the direct terms no longer cancel and S^x ≠ S^z.
function measure_spin_correlation!(
    SS::AbstractArray{Complex{E}, Dp1},
    greens_estimator::GreensEstimator{E, D},
    a::Int, b::Int, coef::T = 1.0
) where {Dp1, D, E<:AbstractFloat, T<:Number}

    # SS(r,τ) = SS(r,τ) - (1/2)⋅(1/N) ∑ᵢ G(b,i,0|a,i+r,τ)⋅G(a,i+r,τ|b,i,0)
    z = @SVector zeros(Int, D)
    measure_G0Δ_GΔ0!(
        SS, greens_estimator,
        (b, a, a, b), z, z, z, z, -0.5*coef
    )

    return nothing
end
