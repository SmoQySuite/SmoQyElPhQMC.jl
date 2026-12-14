# Tests for the spin correlation. With two identical random vectors R, the estimate equals its Wick decomposition
# evaluated with Ĝ = (G⋅R)⋅R† in place of G, which is compared with a dense reference.
@testitem "Spin correlations match a dense reference and the density correlations" tags=[:unit] setup=[GreensSetup] begin

    using SmoQyElPhQMC: measure_spin_correlation!, measure_density_correlation!

    # reference ⟨S^z_a(i+r,τ)⋅S^z_b(i,0)⟩ = -(1/2)⋅G(b,i,0|a,i+r,τ)⋅G(a,i+r,τ|b,i,0), averaged over
    # time slices τ₀ and unit cells i, in the layout (L..., Lτ+1)
    function reference_spin_correlation(ge, Gm, a, b)
        (; Lτ, L) = ge
        C = zeros(ComplexF64, L..., Lτ+1)
        for τ in 0:Lτ, rx in 0:L[1]-1, ry in 0:L[2]-1, τ0 in 0:Lτ-1, ix in 0:L[1]-1, iy in 0:L[2]-1
            i = (ix, iy)
            ir = (ix + rx, iy + ry)
            C[rx+1, ry+1, τ+1] += -0.5 * G0Δ(ge, Gm, τ0, τ, b, i, a, ir) * GΔ0(ge, Gm, τ0, τ, a, ir, b, i)
        end
        return C ./ (Lτ * prod(L))
    end

    rng = Xoshiro(23)
    for norbitals in (1, 2), complex_hoppings in (false, true)
        model_geometry, fdm = build_greens_model(SymFermionDetMatrix; norbitals, complex_hoppings)
        G = dense_inverse(fdm)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2)
        R = cis.(2π .* rand(rng, ge.V))
        set_random_vectors!(ge, [R R], G)
        Ĝ = (G * R) * R'
        coef = 0.7

        for a in 1:norbitals, b in 1:norbitals
            SS = zeros(ComplexF64, ge.L..., ge.Lτ + 1)
            measure_spin_correlation!(SS, ge, a, b, coef)
            @test SS ≈ coef .* reference_spin_correlation(ge, Ĝ, a, b) atol = 1e-12

            # S^z = (n₊ - n₋)/2 gives S = (D₊₊ - D₊₋)/2 in terms of the spin-resolved density correlations
            D_same = zeros(ComplexF64, ge.L..., ge.Lτ + 1)
            D_opposite = zeros(ComplexF64, ge.L..., ge.Lτ + 1)
            measure_density_correlation!(D_same, ge, a, b, +1, +1, coef)
            measure_density_correlation!(D_opposite, ge, a, b, +1, -1, coef)
            @test SS ≈ (D_same .- D_opposite) ./ 2 atol = 1e-12
        end
    end
end
