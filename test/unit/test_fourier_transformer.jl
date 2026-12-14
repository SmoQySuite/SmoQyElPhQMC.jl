# The transform U maps imaginary time to fermionic Matsubara frequencies,
#   (U⋅v)[n,i] = Σ_l exp(-i⋅ωₙ⋅τ_l)⋅v[l,i] / √Lτ,   ωₙ⋅τ_l = π⋅(2n-1)⋅(l-1)/Lτ,
# acting on Lτ × N arrays with imaginary time running fastest.
@testsnippet FourierTransformerSetup begin

    using SmoQyElPhQMC
    using SmoQyElPhQMC: FourierTransformer
    using LinearAlgebra
    using Random

    # dense matrix of U, with index (l,i) ↦ l + (i-1)⋅Lτ
    function dense_transformer(U::FourierTransformer{T}) where {T}
        (; Lτ, N) = U
        D = zeros(Complex{T}, Lτ*N, Lτ*N)
        for k in axes(D,2)
            e = zeros(Complex{T}, Lτ*N)
            e[k] = 1
            lmul!(U, e)
            D[:,k] = e
        end
        return D
    end

    # expected dense matrix of U
    function expected_transformer(T, Lτ, N)
        F = [cis(-π*(2n-1)*(l-1)/Lτ) / sqrt(Lτ) for n in 1:Lτ, l in 1:Lτ]
        return Complex{T}.(kron(I(N), F))
    end
end

@testitem "Fourier transformer matches the Matsubara frequency transform" tags=[:unit] setup=[FourierTransformerSetup] begin

    for (Lτ, N) in ((10, 3), (7, 2))
        U = FourierTransformer(Float64, Lτ, N)
        D = dense_transformer(U)
        @test D ≈ expected_transformer(Float64, Lτ, N)
        @test D' * D ≈ I
    end
end

@testitem "Fourier transformer inverse" tags=[:unit] setup=[FourierTransformerSetup] begin

    rng = Xoshiro(1)
    Lτ, N = 10, 3
    U = FourierTransformer(Float64, Lτ, N)

    # in place
    v = randn(rng, ComplexF64, Lτ, N)
    w = copy(v)
    lmul!(U, w)
    ldiv!(U, w)
    @test w ≈ v

    # out of place, with a real vector as input
    v = randn(rng, Lτ*N)
    u = zeros(ComplexF64, Lτ*N)
    mul!(u, U, v)
    @test u ≈ expected_transformer(Float64, Lτ, N) * v
    w = zeros(ComplexF64, Lτ*N)
    ldiv!(w, U, u)
    @test w ≈ v
end

@testitem "Fourier transformer block diagonalizes M for constant B" tags=[:unit] setup=[FourierTransformerSetup] begin

    rng = Xoshiro(2)
    Lτ, N = 8, 3
    U = FourierTransformer(Float64, Lτ, N)
    D = dense_transformer(U)

    # M has I on the diagonal, -B below it and +B in the top-right corner
    B = randn(rng, N, N)
    P = zeros(Lτ, Lτ)
    for l in 2:Lτ
        P[l,l-1] = -1
    end
    P[1,Lτ] = 1
    M = I + kron(B, P)

    # U⋅M⋅Uᵀ only couples orbitals at the same frequency, with block I - exp(-i⋅ωₙ⋅Δτ)⋅B
    Mω = D * M * D'
    for n in 1:Lτ, m in 1:Lτ
        block = Mω[n:Lτ:end, m:Lτ:end]
        if n == m
            @test block ≈ I - cis(-π*(2n-1)/Lτ) * B
        else
            @test norm(block) < 1e-12
        end
    end
end

@testitem "Fourier transformer with Float32" tags=[:unit] setup=[FourierTransformerSetup] begin

    Lτ, N = 8, 2
    U = FourierTransformer(Float32, Lτ, N)
    @test U isa FourierTransformer{Float32}
    D = dense_transformer(U)
    @test eltype(D) == ComplexF32
    @test D ≈ expected_transformer(Float32, Lτ, N)
end

@testitem "Fourier transformer does not allocate" tags=[:unit] setup=[FourierTransformerSetup] begin

    # measure inside functions so only the calls themselves are counted
    lmul_allocations(U, v) = @allocated lmul!(U, v)
    ldiv_allocations(U, v) = @allocated ldiv!(U, v)
    mul_allocations(u, U, v) = @allocated mul!(u, U, v)

    Lτ, N = 10, 3
    U = FourierTransformer(Float64, Lτ, N)
    v = randn(ComplexF64, Lτ, N)
    u = similar(v)
    lmul_allocations(U, v); ldiv_allocations(U, v); mul_allocations(u, U, v)
    @test lmul_allocations(U, v) == 0
    @test ldiv_allocations(U, v) == 0
    @test mul_allocations(u, U, v) == 0
end

@testitem "Fourier transformer rejects arrays of the wrong size" tags=[:errors] setup=[FourierTransformerSetup] begin

    U = FourierTransformer(Float64, 4, 2)
    @test_throws DimensionMismatch lmul!(U, zeros(ComplexF64, 5, 2))
    @test_throws DimensionMismatch lmul!(U, zeros(ComplexF64, 9))
    @test_throws DimensionMismatch ldiv!(U, zeros(ComplexF64, 9))
end
