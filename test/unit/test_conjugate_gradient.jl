# A random complex Hermitian positive-definite linear system A⋅x = b,
# along with a conjugate gradient solver and the preconditioners to test it with.
@testsnippet HPDSystem begin

    using SmoQyElPhQMC: ConjugateGradientSolver, cg_solve!
    using LinearAlgebra
    using Random

    rng = Xoshiro(1)
    n = 50
    B = randn(rng, ComplexF64, n, n)
    A = B' * B + n * I
    b = randn(rng, ComplexF64, n)
    x_exact = A \ b

    tol = 1e-10
    cgs = ConjugateGradientSolver(b, maxiter = 10 * n, tol = tol)

    # identity and Jacobi preconditioners
    preconditioners = (I, Diagonal(diag(A)))

    # relative error of an approximate solution
    relative_error(x) = norm(x - x_exact) / norm(x_exact)
end

@testitem "Conjugate gradient solves a Hermitian positive-definite system" tags=[:unit] setup=[HPDSystem] begin

    for P in preconditioners
        x = zeros(ComplexF64, n)
        iters, ϵ = cg_solve!(x, A, b, cgs, P)
        @test 0 < iters < cgs.maxiter
        @test ϵ < tol
        @test ϵ ≈ norm(b - A * x) / norm(b) rtol = 1e-3
        @test relative_error(x) < 1e-8
    end
end

@testitem "Conjugate gradient solves in place when x and b are the same array" tags=[:unit] setup=[HPDSystem] begin

    for P in preconditioners
        y = copy(b)
        iters, ϵ = cg_solve!(y, A, y, cgs, P)
        @test ϵ < tol
        @test relative_error(y) < 1e-8
    end
end

@testitem "Conjugate gradient returns immediately from the exact solution" tags=[:unit] setup=[HPDSystem] begin

    for P in preconditioners
        x = copy(x_exact)
        iters, ϵ = cg_solve!(x, A, b, cgs, P)
        @test iters == 0
        @test ϵ < tol
        @test x == x_exact
    end
end

@testitem "Conjugate gradient returns x = 0 when b = 0" tags=[:unit] setup=[HPDSystem] begin

    for P in preconditioners
        x = randn(rng, ComplexF64, n)
        iters, ϵ = cg_solve!(x, A, zeros(ComplexF64, n), cgs, P)
        @test iters == 0
        @test iszero(ϵ)
        @test iszero(x)
    end
end

@testitem "Conjugate gradient does not allocate" tags=[:unit] setup=[HPDSystem] begin

    # measure inside a function so only the solve itself is counted
    function solve_allocations(x, A, b, cgs, P)
        fill!(x, 0)
        return @allocated cg_solve!(x, A, b, cgs, P)
    end

    for P in preconditioners
        x = zeros(ComplexF64, n)
        solve_allocations(x, A, b, cgs, P) # compile
        @test solve_allocations(x, A, b, cgs, P) == 0
    end
end

@testitem "reshaped rejects dimensions that do not match the array length" tags=[:errors] begin

    using SmoQyElPhQMC: reshaped

    a = collect(1.0:10.0)
    @test_throws DimensionMismatch reshaped(a, 5, 5)
    @test_throws DimensionMismatch reshaped(a, (3, 3))
    @test_throws DimensionMismatch reshaped(reshaped(a, 2, 5), 4, 4)
end
