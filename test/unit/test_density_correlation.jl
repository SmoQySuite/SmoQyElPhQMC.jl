# Tests for the density-density correlation. With two identical random vectors R, the estimate equals its Wick
# decomposition evaluated with Ĝ = (G⋅R)⋅R† in place of G, which is compared with a dense reference.
@testitem "Density correlations match a dense reference" tags=[:unit] setup=[GreensSetup] begin

    using SmoQyElPhQMC: measure_density_correlation!

    # reference ⟨n_{σ,a}(i+r,τ)⋅n_{σ′,b}(i,0)⟩, averaged over time slices τ₀ and unit cells i, in the layout (L..., Lτ+1),
    # for equal spin species (:same), opposite spin species (:opposite) or summed over spin species (:total)
    function reference_density_correlation(ge, Gm, a, b, spins)
        (; Lτ, L) = ge
        C = zeros(ComplexF64, L..., Lτ+1)
        for τ in 0:Lτ, rx in 0:L[1]-1, ry in 0:L[2]-1, τ0 in 0:Lτ-1, ix in 0:L[1]-1, iy in 0:L[2]-1
            i = (ix, iy)
            ir = (ix + rx, iy + ry)
            τ1 = mod(τ0 + τ, Lτ)
            # ⟨n_a(i+r,τ)⟩⋅⟨n_b(i,0)⟩ and -G(b,i,0|a,i+r,τ)⋅G(a,i+r,τ|b,i,0)
            direct = (1 - Gel(ge, Gm, τ1, a, ir, τ1, a, ir)) * (1 - Gel(ge, Gm, τ0, b, i, τ0, b, i))
            exchange = -G0Δ(ge, Gm, τ0, τ, b, i, a, ir) * GΔ0(ge, Gm, τ0, τ, a, ir, b, i)
            C[rx+1, ry+1, τ+1] += spins == :same ? direct + exchange : spins == :opposite ? direct : 4 * direct + 2 * exchange
        end
        return C ./ (Lτ * prod(L))
    end

    rng = Xoshiro(21)
    for norbitals in (1, 2), complex_hoppings in (false, true)
        model_geometry, fdm = build_greens_model(SymFermionDetMatrix; norbitals, complex_hoppings)
        G = dense_inverse(fdm)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2)
        R = cis.(2π .* rand(rng, ge.V))
        set_random_vectors!(ge, [R R], G)
        Ĝ = (G * R) * R'
        coef = 0.7

        for a in 1:norbitals, b in 1:norbitals
            for (spins, args) in ((:same, (+1, +1)), (:opposite, (+1, -1)), (:total, ()))
                DD = zeros(ComplexF64, ge.L..., ge.Lτ + 1)
                measure_density_correlation!(DD, ge, a, b, args..., coef)
                @test DD ≈ coef .* reference_density_correlation(ge, Ĝ, a, b, spins) atol = 1e-12
            end
        end
    end
end
