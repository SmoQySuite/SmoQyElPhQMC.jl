# The bond correlation is
#   B(r,τ) = (1/N) ∑ᵢ ⟨B_{σ′}(i+r,τ)⋅B_{σ″}(i,0)⟩,
# where the bond bτ = (b → a, r′) defines the bond operator at imaginary time τ,
#   B_σ(i) = -(a_{σ,i+r′}⋅bᵀ_{σ,i} + b_{σ,i}⋅aᵀ_{σ,i+r′}),
# and the bond b0 = (d → c, r″) defines the bond operator B_σ(i) = -(c_{σ,i+r″}⋅dᵀ_{σ,i} + d_{σ,i}⋅cᵀ_{σ,i+r″}) at time zero.
# For a bond between distinct sites this is the usual aᵀ_{σ,i+r′}⋅b_{σ,i} + bᵀ_{σ,i}⋅a_{σ,i+r′}. For an on-site bond,
# with a = b and r′ = 0, it is 2⋅(n_{σ,a,i} - 1) and not 2⋅n_{σ,a,i}, the convention also used by SmoQyDQMC.
# By Wick's theorem, as G₊ = G₋ = G, the correlation is the sum of four direct terms,
#   G(x,τ|y,τ)⋅G(z,0|w,0)  for (x,y) ∈ {(a,b), (b,a)} and (z,w) ∈ {(c,d), (d,c)},
# and, only if σ′ = σ″, four exchange terms,
#   -G(w,0|y,τ)⋅G(x,τ|z,0)  for the same (x,y) and (z,w),
# where a stands for orbital a in unit cell i+r+r′, b for orbital b in i+r, c for orbital c in i+r″ and d for
# orbital d in i.

# measure the spin-summed bond correlation ∑_{σ′σ″} B(r,τ), in which each direct term appears for all four
# pairs of spin species and each exchange term for the two pairs with σ′ = σ″
function measure_bond_correlation!(
    BB::AbstractArray{Complex{E}, Dp1},
    greens_estimator::GreensEstimator{E, D},
    bτ::Bond{D}, b0::Bond{D}, coef::T = 1.0
) where {Dp1, D, E<:AbstractFloat, T<:Number}

    # orbitals and displacements of the bond operators at τ and at zero
    b, a = bτ.orbitals
    r′ = bτ.displacement
    d, c = b0.orbitals
    r″ = b0.displacement
    z = @SVector zeros(Int, D)

    # BB(r,τ) += 4⋅(1/N) ∑ᵢ G(a,i+r+r′,τ|b,i+r,τ)⋅G(c,i+r″,0|d,i,0)
    measure_GΔΔ_G00!(
        BB, greens_estimator,
        (a, b, c, d), r′, z, r″, z, 4*coef
    )

    # BB(r,τ) += 4⋅(1/N) ∑ᵢ G(a,i+r+r′,τ|b,i+r,τ)⋅G(d,i,0|c,i+r″,0)
    measure_GΔΔ_G00!(
        BB, greens_estimator,
        (a, b, d, c), r′, z, z, r″, 4*coef
    )

    # BB(r,τ) += 4⋅(1/N) ∑ᵢ G(b,i+r,τ|a,i+r+r′,τ)⋅G(c,i+r″,0|d,i,0)
    measure_GΔΔ_G00!(
        BB, greens_estimator,
        (b, a, c, d), z, r′, r″, z, 4*coef
    )

    # BB(r,τ) += 4⋅(1/N) ∑ᵢ G(b,i+r,τ|a,i+r+r′,τ)⋅G(d,i,0|c,i+r″,0)
    measure_GΔΔ_G00!(
        BB, greens_estimator,
        (b, a, d, c), z, r′, z, r″, 4*coef
    )

    # BB(r,τ) += -2⋅(1/N) ∑ᵢ G(c,i+r″,0|b,i+r,τ)⋅G(a,i+r+r′,τ|d,i,0)
    measure_G0Δ_GΔ0!(
        BB, greens_estimator,
        (c, b, a, d), r″, z, r′, z, -2*coef
    )

    # BB(r,τ) += -2⋅(1/N) ∑ᵢ G(d,i,0|b,i+r,τ)⋅G(a,i+r+r′,τ|c,i+r″,0)
    measure_G0Δ_GΔ0!(
        BB, greens_estimator,
        (d, b, a, c), z, z, r′, r″, -2*coef
    )

    # BB(r,τ) += -2⋅(1/N) ∑ᵢ G(c,i+r″,0|a,i+r+r′,τ)⋅G(b,i+r,τ|d,i,0)
    measure_G0Δ_GΔ0!(
        BB, greens_estimator,
        (c, a, b, d), r″, r′, z, z, -2*coef
    )

    # BB(r,τ) += -2⋅(1/N) ∑ᵢ G(d,i,0|a,i+r+r′,τ)⋅G(b,i+r,τ|c,i+r″,0)
    measure_G0Δ_GΔ0!(
        BB, greens_estimator,
        (d, a, b, c), z, r′, z, r″, -2*coef
    )

    return nothing
end

# measure the spin-resolved bond correlation B(r,τ) for the spin species σ′ at τ and σ″ at zero
function measure_bond_correlation!(
    BB::AbstractArray{Complex{E}, Dp1},
    greens_estimator::GreensEstimator{E, D},
    bτ::Bond{D}, b0::Bond{D}, σ′::Int, σ″::Int,
    coef::T = 1.0
) where {Dp1, D, E<:AbstractFloat, T<:Number}

    # orbitals and displacements of the bond operators at τ and at zero
    b, a = bτ.orbitals
    r′ = bτ.displacement
    d, c = b0.orbitals
    r″ = b0.displacement
    z = @SVector zeros(Int, D)

    # BB(r,τ) += (1/N) ∑ᵢ G(a,i+r+r′,τ|b,i+r,τ)⋅G(c,i+r″,0|d,i,0)
    measure_GΔΔ_G00!(
        BB, greens_estimator,
        (a, b, c, d), r′, z, r″, z, coef
    )

    # BB(r,τ) += (1/N) ∑ᵢ G(a,i+r+r′,τ|b,i+r,τ)⋅G(d,i,0|c,i+r″,0)
    measure_GΔΔ_G00!(
        BB, greens_estimator,
        (a, b, d, c), r′, z, z, r″, coef
    )

    # BB(r,τ) += (1/N) ∑ᵢ G(b,i+r,τ|a,i+r+r′,τ)⋅G(c,i+r″,0|d,i,0)
    measure_GΔΔ_G00!(
        BB, greens_estimator,
        (b, a, c, d), z, r′, r″, z, coef
    )

    # BB(r,τ) += (1/N) ∑ᵢ G(b,i+r,τ|a,i+r+r′,τ)⋅G(d,i,0|c,i+r″,0)
    measure_GΔΔ_G00!(
        BB, greens_estimator,
        (b, a, d, c), z, r′, z, r″, coef
    )

    # the exchange terms only contribute for equal spin species
    if σ′ == σ″

        # BB(r,τ) += -(1/N) ∑ᵢ G(c,i+r″,0|b,i+r,τ)⋅G(a,i+r+r′,τ|d,i,0)
        measure_G0Δ_GΔ0!(
            BB, greens_estimator,
            (c, b, a, d), r″, z, r′, z, -coef
        )

        # BB(r,τ) += -(1/N) ∑ᵢ G(d,i,0|b,i+r,τ)⋅G(a,i+r+r′,τ|c,i+r″,0)
        measure_G0Δ_GΔ0!(
            BB, greens_estimator,
            (d, b, a, c), z, z, r′, r″, -coef
        )

        # BB(r,τ) += -(1/N) ∑ᵢ G(c,i+r″,0|a,i+r+r′,τ)⋅G(b,i+r,τ|d,i,0)
        measure_G0Δ_GΔ0!(
            BB, greens_estimator,
            (c, a, b, d), r″, r′, z, z, -coef
        )

        # BB(r,τ) += -(1/N) ∑ᵢ G(d,i,0|a,i+r+r′,τ)⋅G(b,i+r,τ|c,i+r″,0)
        measure_G0Δ_GΔ0!(
            BB, greens_estimator,
            (d, a, b, c), z, r′, z, r″, -coef
        )
    end

    return nothing
end
