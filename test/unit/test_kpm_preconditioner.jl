# Tests for the KPM preconditioner, using the 3×2 square lattice models of DerivativeSetup.
# In frequency space the preconditioner applies (M̃ₙᵀ⋅M̃ₙ)⁻¹ to each block M̃ₙ = I - exp(-i⋅ϕₙ)⋅B̄
# of the fermion determinant matrix M̄ built from the averaged propagator B̄.
@testsnippet KPMSetup begin

    using SmoQyElPhQMC: update_preconditioner!

    # dense matrix of a linear map applied as apply!(y, x)
    function dense_operator(apply!, n)
        D = zeros(ComplexF64, n, n)
        for k in 1:n
            e = zeros(ComplexF64, n)
            e[k] = 1
            y = zeros(ComplexF64, n)
            apply!(y, e)
            D[:,k] = y
        end
        return D
    end

    # fermion determinant matrix and KPM preconditioner for a model
    function build_preconditioner(FDM; complex_hoppings, constant_fields = false, kwargs...)
        tight_binding_parameters, electron_phonon_parameters = build_model(
            complex_hoppings = complex_hoppings, holstein = true, ssh = true
        )
        if constant_fields
            electron_phonon_parameters.x .= electron_phonon_parameters.x[:,1]
        end
        fdm = FDM(fermion_path_integral_for(tight_binding_parameters, electron_phonon_parameters))
        P = KPMPreconditioner(fdm; rng = Xoshiro(5), kwargs...)
        return fdm, P
    end

    # dense averaged propagator B̄
    dense_B̄(P, N) = dense_operator((y, x) -> mul!(y, P.B̄, x), N)

    # dense preconditioner P⁻¹
    dense_preconditioner(P, n) = dense_operator((y, x) -> ldiv!(y, P, x), n)

    # dense (M̄ᵀ⋅M̄)⁻¹, where M̄ is the fermion determinant matrix with B̄ on every time slice
    function dense_exact_preconditioner(B̄, Lτ)
        N = size(B̄, 1)
        M̄ = zeros(ComplexF64, N*Lτ, N*Lτ)
        slice(l) = l:Lτ:N*Lτ
        for l in 1:Lτ
            M̄[slice(l), slice(l)] += I(N)
            if l == 1
                M̄[slice(1), slice(Lτ)] += B̄
            else
                M̄[slice(l), slice(l-1)] -= B̄
            end
        end
        return inv(M̄' * M̄)
    end

    const FDM_TYPES = (SymFermionDetMatrix, AsymFermionDetMatrix)
end

@testitem "KPM preconditioner B̄ equals B for fields constant in time" tags=[:unit] setup=[DerivativeSetup, DenseFermionDetMatrix, KPMSetup] begin

    for complex_hoppings in (false, true), FDM in FDM_TYPES
        fdm, P = build_preconditioner(FDM, complex_hoppings = complex_hoppings, constant_fields = true)
        N = size(fdm.expnΔτV, 2)
        @test dense_B̄(P, N) ≈ dense_propagator(fdm, 1) atol = 1e-12
    end
end

@testitem "KPM preconditioner is Hermitian and positive definite" tags=[:unit] setup=[DerivativeSetup, DenseFermionDetMatrix, KPMSetup] begin

    for complex_hoppings in (false, true), FDM in FDM_TYPES
        fdm, P = build_preconditioner(FDM, complex_hoppings = complex_hoppings)
        @test P.active
        Lτ, N = size(fdm.expnΔτV)
        Pinv = dense_preconditioner(P, Lτ*N)
        @test Pinv ≈ Pinv' rtol = 1e-12
        @test minimum(eigvals(Hermitian((Pinv + Pinv')/2))) > 0
    end
end

@testitem "KPM preconditioner converges to (M̄ᵀM̄)⁻¹ with expansion order" tags=[:unit] setup=[DerivativeSetup, DenseFermionDetMatrix, KPMSetup] begin

    for complex_hoppings in (false, true), FDM in FDM_TYPES
        fdm, P = build_preconditioner(FDM, complex_hoppings = complex_hoppings, a1 = 20, a2 = 20)
        Lτ, N = size(fdm.expnΔτV)
        exact = dense_exact_preconditioner(dense_B̄(P, N), Lτ)
        @test dense_preconditioner(P, Lτ*N) ≈ exact rtol = 1e-8
    end
end

@testitem "KPM preconditioner reduces CG iterations" tags=[:unit] setup=[DerivativeSetup, DenseFermionDetMatrix, KPMSetup] begin

    for complex_hoppings in (false, true), FDM in FDM_TYPES
        fdm, P = build_preconditioner(FDM, complex_hoppings = complex_hoppings)
        v = randn(Xoshiro(3), ComplexF64, size(fdm.expnΔτV))
        x0 = zero(v)
        x1 = zero(v)
        iters0, _ = ldiv!(x0, fdm, v)
        iters1, _ = ldiv!(x1, fdm, v, preconditioner = P, rng = Xoshiro(1))
        @test iters1 < iters0 / 2
        @test x1 ≈ x0 rtol = 1e-6
    end
end

@testitem "Inactive KPM preconditioner is the identity" tags=[:unit] setup=[DerivativeSetup, DenseFermionDetMatrix, KPMSetup] begin

    for FDM in FDM_TYPES
        fdm, P = build_preconditioner(FDM, complex_hoppings = false)
        P.active = false
        u = randn(ComplexF64, size(fdm.expnΔτV))
        u′ = similar(u)
        ldiv!(u′, P, u)
        @test u′ == u
    end
end

@testitem "KPM preconditioner accepts vectors and matrices" tags=[:unit] setup=[DerivativeSetup, DenseFermionDetMatrix, KPMSetup] begin

    for FDM in FDM_TYPES
        fdm, P = build_preconditioner(FDM, complex_hoppings = false)
        u = randn(ComplexF64, size(fdm.expnΔτV))
        u′ = similar(u)
        w′ = zeros(ComplexF64, length(u))
        ldiv!(u′, P, u)
        ldiv!(w′, P, vec(u))
        @test w′ ≈ vec(u′)
    end
end

@testitem "KPM preconditioner does not allocate" tags=[:unit] setup=[DerivativeSetup, DenseFermionDetMatrix, KPMSetup] begin

    # measure inside a function so only the call itself is counted
    preconditioner_allocations(u′, P, u) = @allocated ldiv!(u′, P, u)

    for complex_hoppings in (false, true), FDM in FDM_TYPES
        fdm, P = build_preconditioner(FDM, complex_hoppings = complex_hoppings)
        u = randn(ComplexF64, size(fdm.expnΔτV))
        u′ = similar(u)
        preconditioner_allocations(u′, P, u) # compile
        @test preconditioner_allocations(u′, P, u) == 0
    end
end

@testitem "KPM preconditioner stays active when eigenvalues of B̄ exceed 2" tags=[:unit] setup=[DerivativeSetup, DenseFermionDetMatrix, KPMSetup] begin

    for FDM in FDM_TYPES
        fdm, P = build_preconditioner(FDM, complex_hoppings = false)
        # shifting the chemical potential by +3 at Δτ = 0.1 scales exp(-Δτ⋅V) by exp(0.3)
        fdm.expnΔτV .*= exp(0.3)
        update_preconditioner!(P, fdm, Xoshiro(1))
        @test P.active
        @test P.bounds[2] > 2
    end
end

@testitem "KPM preconditioner warns when disabled by invalid eigenvalue bounds" tags=[:unit] setup=[DerivativeSetup, DenseFermionDetMatrix, KPMSetup] begin

    # a relative buffer greater than one makes the lower bound negative
    for FDM in FDM_TYPES
        P = @test_logs (:warn, r"invalid eigenvalue bounds") match_mode=:any begin
            last(build_preconditioner(FDM, complex_hoppings = false, rbuf = 1.5))
        end
        @test !P.active
    end
end
