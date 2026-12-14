# Tests for the current correlation. With two identical random vectors R, the estimate equals its Wick decomposition
# evaluated with Ĝ = (G⋅R)⋅R† in place of G, which is compared with a dense reference. The hopping amplitudes are
# perturbed independently on every time slice, so that taking them from the wrong time slice would be detected.
@testitem "Current correlations match a dense reference" tags=[:unit] setup=[GreensSetup] begin

    using SmoQyElPhQMC: measure_current_correlation!

    # direct and exchange Wick terms of ⟨xᵀy(τ)⋅zᵀw(0)⟩ for sites x, y at τ and z, w at zero, each given as
    # (orbital, unit cell)
    function wick_terms(ge, Gm, τ0, τ, x, y, z, w)
        τ1 = mod(τ0 + τ, ge.Lτ)
        xy = δ(ge, x..., y...) - Gel(ge, Gm, τ1, y..., τ1, x...)
        zw = δ(ge, z..., w...) - Gel(ge, Gm, τ0, w..., τ0, z...)
        exchange = -G0Δ(ge, Gm, τ0, τ, w..., x...) * GΔ0(ge, Gm, τ0, τ, y..., z...)
        return xy * zw, exchange
    end

    # references ⟨J_{σ′}(i+r,τ)⋅J_{σ″}(i,0)⟩ for σ′ = σ″ and σ′ ≠ σ″, and their sum over spin species, averaged over
    # time slices τ₀ and unit cells i, in the layout (L..., Lτ+1), with J_σ(i) = -i⋅(t⋅aᵀ_{σ,i+r′}⋅b_{σ,i} - conj(t)⋅bᵀ_{σ,i}⋅a_{σ,i+r′})
    # for the bond (b → a, r′) and the hopping amplitude t of unit cell i at the time slice of the operator
    function reference_current_correlations(ge, Gm, bτ, b0, tτ, t0)
        (; Lτ, L) = ge
        b, a = bτ.orbitals
        d, c = b0.orbitals
        r′, r″ = Tuple(bτ.displacement), Tuple(b0.displacement)
        same = zeros(ComplexF64, L..., Lτ+1)
        opposite = zeros(ComplexF64, L..., Lτ+1)
        for τ in 0:Lτ, rx in 0:L[1]-1, ry in 0:L[2]-1, τ0 in 0:Lτ-1, ix in 0:L[1]-1, iy in 0:L[2]-1
            i = (ix, iy)
            ir = (ix + rx, iy + ry)
            t1 = tτ[mod(τ0 + τ, Lτ) + 1, mod(ir[1], L[1]) + 1, mod(ir[2], L[2]) + 1]
            t2 = t0[τ0 + 1, ix + 1, iy + 1]
            A, B, C, D = (a, ir .+ r′), (b, ir), (c, i .+ r″), (d, i)
            for (x, y, f) in ((A, B, -im * t1), (B, A, im * conj(t1))), (z, w, g) in ((C, D, -im * t2), (D, C, im * conj(t2)))
                direct, exchange = wick_terms(ge, Gm, τ0, τ, x, y, z, w)
                same[rx+1, ry+1, τ+1] += f * g * (direct + exchange)
                opposite[rx+1, ry+1, τ+1] += f * g * direct
            end
        end
        same ./= Lτ * prod(L)
        opposite ./= Lτ * prod(L)
        return same, opposite, 2 .* (same .+ opposite)
    end

    rng = Xoshiro(25)
    for norbitals in (1, 2), complex_hoppings in (false, true)
        model_geometry, fpi, tbp = build_greens_path_integral(; norbitals, complex_hoppings)
        (; L) = model_geometry.lattice
        Lτ = fpi.Lτ
        bonds = model_geometry.bonds

        # perturb the hopping amplitudes independently on every time slice, and record those of each hopping ID
        # in the layout (Lτ, L...)
        fpi.t .*= 1 .+ 0.3 .* randn(rng, size(fpi.t)...)
        t = [permutedims(reshape(fpi.t[tbp.hopping_slices[h], :], L..., Lτ), (3, 1, 2)) for h in eachindex(tbp.bond_ids)]
        fdm = SymFermionDetMatrix(fpi, tol = 1e-12)

        G = dense_inverse(fdm)
        ge = GreensEstimator(fdm, model_geometry, Nrv = 2)
        R = cis.(2π .* rand(rng, ge.V))
        set_random_vectors!(ge, [R R], G)
        Ĝ = (G * R) * R'

        for hτ in eachindex(t), h0 in eachindex(t)
            bτ, b0 = bonds[tbp.bond_ids[hτ]], bonds[tbp.bond_ids[h0]]
            same, opposite, total = reference_current_correlations(ge, Ĝ, bτ, b0, t[hτ], t[h0])
            for (spins, reference) in (((+1, +1), same), ((+1, -1), opposite), ((), total))
                # real, complex and default coefficients, for both real and complex hopping amplitudes
                for coef in (0.7, 0.7 - 0.2im, nothing)
                    CC = zeros(ComplexF64, ge.L..., ge.Lτ + 1)
                    if isnothing(coef)
                        measure_current_correlation!(CC, ge, bτ, b0, t[hτ], t[h0], spins...)
                        @test CC ≈ reference atol = 1e-12
                    else
                        measure_current_correlation!(CC, ge, bτ, b0, t[hτ], t[h0], spins..., coef)
                        @test CC ≈ coef .* reference atol = 1e-12
                    end
                end
            end
        end
    end
end
