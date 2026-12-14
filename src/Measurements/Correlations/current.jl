# The current correlation is
#   C(r,τ) = (1/N) ∑ᵢ ⟨J_{σ′}(i+r,τ)⋅J_{σ″}(i,0)⟩,
# where the bond bτ = (b → a, r′) and the hopping amplitudes tτ define the current operator at imaginary time τ,
#   J_σ(i) = -i⋅(tτ(i)⋅aᵀ_{σ,i+r′}⋅b_{σ,i} - conj(tτ(i))⋅bᵀ_{σ,i}⋅a_{σ,i+r′}),
# and the bond b0 = (d → c, r″) and the hopping amplitudes t0 define the current operator at time zero in the same way.
# The hopping amplitude t(i) is that of the hopping from orbital b in unit cell i to orbital a in unit cell i+r′,
# at the time slice of the current operator, and the arrays tτ and t0 have the layout (Lτ, L...). Writing tτ for
# tτ(i+r) at τ and t0 for t0(i) at zero, by Wick's theorem, as G₊ = G₋ = G, the correlation is the sum of
# the four direct terms
#   +conj(tτ)⋅t0⋅G(a,i+r+r′,τ|b,i+r,τ)⋅G(d,i,0|c,i+r″,0),
#   -conj(tτ)⋅conj(t0)⋅G(a,i+r+r′,τ|b,i+r,τ)⋅G(c,i+r″,0|d,i,0),
#   -tτ⋅t0⋅G(b,i+r,τ|a,i+r+r′,τ)⋅G(d,i,0|c,i+r″,0),
#   +tτ⋅conj(t0)⋅G(b,i+r,τ|a,i+r+r′,τ)⋅G(c,i+r″,0|d,i,0),
# and, only if σ′ = σ″, the four exchange terms
#   -conj(tτ)⋅t0⋅G(d,i,0|b,i+r,τ)⋅G(a,i+r+r′,τ|c,i+r″,0),
#   +conj(tτ)⋅conj(t0)⋅G(c,i+r″,0|b,i+r,τ)⋅G(a,i+r+r′,τ|d,i,0),
#   +tτ⋅t0⋅G(d,i,0|a,i+r+r′,τ)⋅G(b,i+r,τ|c,i+r″,0),
#   -tτ⋅conj(t0)⋅G(c,i+r″,0|a,i+r+r′,τ)⋅G(b,i+r,τ|d,i,0).
# The coefficient coef may be complex for any type of hopping amplitudes.

# measure the spin-summed current correlation ∑_{σ′σ″} C(r,τ), in which each direct term appears for all four
# pairs of spin species and each exchange term for the two pairs with σ′ = σ″
function measure_current_correlation!(
    CC::AbstractArray{Complex{E}, Dp1},
    greens_estimator::GreensEstimator{E, D},
    bτ::Bond{D}, b0::Bond{D},
    tτ::AbstractArray{T, Dp1}, t0::AbstractArray{T, Dp1},
    coef::Number = 1.0
) where {Dp1, D, E<:AbstractFloat, T<:Number}

    _measure_current_correlation!(CC, greens_estimator, bτ, b0, tτ, t0, 4*coef, 2*coef)

    return nothing
end

# measure the spin-resolved current correlation C(r,τ) for the spin species σ′ at τ and σ″ at zero
function measure_current_correlation!(
    CC::AbstractArray{Complex{E}, Dp1},
    greens_estimator::GreensEstimator{E, D},
    bτ::Bond{D}, b0::Bond{D},
    tτ::AbstractArray{T, Dp1}, t0::AbstractArray{T, Dp1},
    σ′::Int, σ″::Int,
    coef::Number = 1.0
) where {Dp1, D, E<:AbstractFloat, T<:Number}

    # the exchange terms only contribute for equal spin species
    coef_exchange = (σ′ == σ″) ? coef : zero(coef)
    _measure_current_correlation!(CC, greens_estimator, bτ, b0, tτ, t0, coef, coef_exchange)

    return nothing
end

# add coef_direct times the sum of the four direct terms and coef_exchange times the sum of the four exchange terms
# to CC, skipping the exchange terms if coef_exchange is zero
function _measure_current_correlation!(
    CC::AbstractArray{Complex{E}, Dp1},
    greens_estimator::GreensEstimator{E, D},
    bτ::Bond{D}, b0::Bond{D},
    tτ::AbstractArray{T, Dp1}, t0::AbstractArray{T, Dp1},
    coef_direct::Number, coef_exchange::Number
) where {Dp1, D, E<:AbstractFloat, T<:Number}

    # orbitals and displacements of the current operators at τ and at zero
    b, a = bτ.orbitals
    r′ = bτ.displacement
    d, c = b0.orbitals
    r″ = b0.displacement
    z = @SVector zeros(Int, D)

    # CC(r,τ) += coef_direct⋅(1/N) ∑ᵢ conj(tτ)⋅t0⋅G(a,i+r+r′,τ|b,i+r,τ)⋅G(d,i,0|c,i+r″,0)
    measure_GΔΔ_G00!(
        CC, greens_estimator,
        (a, b, d, c), r′, z, z, r″,
        +coef_direct, tτ, t0, true, false
    )

    # CC(r,τ) += -coef_direct⋅(1/N) ∑ᵢ conj(tτ)⋅conj(t0)⋅G(a,i+r+r′,τ|b,i+r,τ)⋅G(c,i+r″,0|d,i,0)
    measure_GΔΔ_G00!(
        CC, greens_estimator,
        (a, b, c, d), r′, z, r″, z,
        -coef_direct, tτ, t0, true, true
    )

    # CC(r,τ) += -coef_direct⋅(1/N) ∑ᵢ tτ⋅t0⋅G(b,i+r,τ|a,i+r+r′,τ)⋅G(d,i,0|c,i+r″,0)
    measure_GΔΔ_G00!(
        CC, greens_estimator,
        (b, a, d, c), z, r′, z, r″,
        -coef_direct, tτ, t0, false, false
    )

    # CC(r,τ) += coef_direct⋅(1/N) ∑ᵢ tτ⋅conj(t0)⋅G(b,i+r,τ|a,i+r+r′,τ)⋅G(c,i+r″,0|d,i,0)
    measure_GΔΔ_G00!(
        CC, greens_estimator,
        (b, a, c, d), z, r′, r″, z,
        +coef_direct, tτ, t0, false, true
    )

    # the exchange terms
    if !iszero(coef_exchange)

        # CC(r,τ) += -coef_exchange⋅(1/N) ∑ᵢ conj(tτ)⋅t0⋅G(d,i,0|b,i+r,τ)⋅G(a,i+r+r′,τ|c,i+r″,0)
        measure_G0Δ_GΔ0!(
            CC, greens_estimator,
            (d, b, a, c), z, z, r′, r″,
            -coef_exchange, tτ, t0, true, false
        )

        # CC(r,τ) += coef_exchange⋅(1/N) ∑ᵢ conj(tτ)⋅conj(t0)⋅G(c,i+r″,0|b,i+r,τ)⋅G(a,i+r+r′,τ|d,i,0)
        measure_G0Δ_GΔ0!(
            CC, greens_estimator,
            (c, b, a, d), r″, z, r′, z,
            +coef_exchange, tτ, t0, true, true
        )

        # CC(r,τ) += coef_exchange⋅(1/N) ∑ᵢ tτ⋅t0⋅G(d,i,0|a,i+r+r′,τ)⋅G(b,i+r,τ|c,i+r″,0)
        measure_G0Δ_GΔ0!(
            CC, greens_estimator,
            (d, a, b, c), z, r′, z, r″,
            +coef_exchange, tτ, t0, false, false
        )

        # CC(r,τ) += -coef_exchange⋅(1/N) ∑ᵢ tτ⋅conj(t0)⋅G(c,i+r″,0|a,i+r+r′,τ)⋅G(b,i+r,τ|d,i,0)
        measure_G0Δ_GΔ0!(
            CC, greens_estimator,
            (c, a, b, d), r″, r′, z, z,
            -coef_exchange, tτ, t0, false, true
        )
    end

    return nothing
end
