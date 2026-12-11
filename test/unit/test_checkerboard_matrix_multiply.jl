# Checkerboard factors for random complex hoppings on a small lattice, along with the
# equivalent dense matrices. Each hopping h connecting orbitals (i,j) acts on that pair as
#   B_h = [c_h  s_h; s_h*  c_h],  c_h = cosh(Δτ|t_h|),  s_h = (t_h*/|t_h|)⋅sinh(Δτ|t_h|),
# and the checkerboard matrix applied by checkerboard_lmul! is Γ = B_H ⋯ B_1.
# The hoppings share orbitals, so the order the factors are applied in matters.
@testsnippet CheckerboardSetup begin

    using SmoQyElPhQMC: checkerboard_mul!, checkerboard_lmul!, checkerboard_ldiv!
    using LinearAlgebra
    using Random

    rng = Xoshiro(2)
    N  = 6   # number of orbitals
    Lτ = 3   # number of imaginary-time slices
    Δτ = 0.1

    neighbor_table = [1 2 3 4 5 6 1 3;
                      2 3 4 5 6 1 4 6]
    H = size(neighbor_table, 2)

    # random complex hoppings, different on every time slice
    t = randn(rng, ComplexF64, Lτ, H)
    coshΔτt = cosh.(Δτ .* abs.(t))
    sinhΔτt = sign.(conj.(t)) .* sinh.(Δτ .* abs.(t))

    # dense N×N matrix for B_h on time slice l
    function dense_B(l, h)
        B = Matrix{ComplexF64}(I, N, N)
        i, j = neighbor_table[1, h], neighbor_table[2, h]
        B[i, i] = coshΔτt[l, h]
        B[j, j] = coshΔτt[l, h]
        B[i, j] = sinhΔτt[l, h]
        B[j, i] = conj(sinhΔτt[l, h])
        return B
    end

    # dense Γ = B_{last} ⋯ B_{first} on time slice l for the hoppings in interval
    dense_Γ(l, interval = 1:H) = prod(dense_B(l, h) for h in reverse(interval); init = Matrix{ComplexF64}(I, N, N))

    # apply the dense matrix f(l) to every time slice of the Lτ×N array v
    function apply_dense(f, v)
        u = similar(v)
        for l in 1:Lτ
            u[l, :] = f(l) * v[l, :]
        end
        return u
    end

    v = randn(rng, ComplexF64, Lτ, N)
end

@testitem "checkerboard_lmul! applies the checkerboard matrix" tags=[:unit] setup=[CheckerboardSetup] begin

    u = copy(v)
    checkerboard_lmul!(u, neighbor_table, coshΔτt, sinhΔτt)
    @test u ≈ apply_dense(dense_Γ, v)
end

@testitem "checkerboard_lmul! applies the adjoint of the checkerboard matrix" tags=[:unit] setup=[CheckerboardSetup] begin

    u = copy(v)
    checkerboard_lmul!(u, neighbor_table, coshΔτt, sinhΔτt, adjoint = true)
    @test u ≈ apply_dense(l -> dense_Γ(l)', v)
end

@testitem "checkerboard_ldiv! applies the inverse of the checkerboard matrix" tags=[:unit] setup=[CheckerboardSetup] begin

    u = copy(v)
    checkerboard_ldiv!(u, neighbor_table, coshΔτt, sinhΔτt)
    @test u ≈ apply_dense(l -> inv(dense_Γ(l)), v)

    u = copy(v)
    checkerboard_ldiv!(u, neighbor_table, coshΔτt, sinhΔτt, adjoint = true)
    @test u ≈ apply_dense(l -> inv(dense_Γ(l)'), v)
end

@testitem "Out-of-place checkerboard multiplies match in-place and preserve input" tags=[:unit] setup=[CheckerboardSetup] begin

    for adjoint in (false, true)

        v_copy = copy(v)
        u = similar(v)
        u_inplace = copy(v)
        checkerboard_mul!(u, v_copy, neighbor_table, coshΔτt, sinhΔτt, adjoint = adjoint)
        checkerboard_lmul!(u_inplace, neighbor_table, coshΔτt, sinhΔτt, adjoint = adjoint)
        @test u == u_inplace
        @test v_copy == v

        u = similar(v)
        u_inplace = copy(v)
        checkerboard_ldiv!(u, v_copy, neighbor_table, coshΔτt, sinhΔτt, adjoint = adjoint)
        checkerboard_ldiv!(u_inplace, neighbor_table, coshΔτt, sinhΔτt, adjoint = adjoint)
        @test u == u_inplace
        @test v_copy == v
    end
end

@testitem "Checkerboard multiplies accept vectors and matrices" tags=[:unit] setup=[CheckerboardSetup] begin

    u_matrix = copy(v)
    u_vector = vec(copy(v))
    checkerboard_lmul!(u_matrix, neighbor_table, coshΔτt, sinhΔτt)
    checkerboard_lmul!(u_vector, neighbor_table, coshΔτt, sinhΔτt)
    @test u_vector == vec(u_matrix)

    u_matrix = copy(v)
    u_vector = vec(copy(v))
    checkerboard_ldiv!(u_matrix, neighbor_table, coshΔτt, sinhΔτt)
    checkerboard_ldiv!(u_vector, neighbor_table, coshΔτt, sinhΔτt)
    @test u_vector == vec(u_matrix)
end

@testitem "Checkerboard multiplies only apply hoppings in interval" tags=[:unit] setup=[CheckerboardSetup] begin

    interval = 3:5

    u = copy(v)
    checkerboard_lmul!(u, neighbor_table, coshΔτt, sinhΔτt, interval = interval)
    @test u ≈ apply_dense(l -> dense_Γ(l, interval), v)

    u = copy(v)
    checkerboard_ldiv!(u, neighbor_table, coshΔτt, sinhΔτt, interval = interval)
    @test u ≈ apply_dense(l -> inv(dense_Γ(l, interval)), v)
end

@testitem "Checkerboard multiplies do not allocate" tags=[:unit] setup=[CheckerboardSetup] begin

    # measure inside functions, passing every array as an argument,
    # so only the multiply itself is counted
    lmul_allocations(u, nt, c, s, adjoint) = @allocated checkerboard_lmul!(u, nt, c, s, adjoint = adjoint)
    ldiv_allocations(u, nt, c, s, adjoint) = @allocated checkerboard_ldiv!(u, nt, c, s, adjoint = adjoint)

    for u in (copy(v), vec(copy(v))), adjoint in (false, true)
        args = (u, neighbor_table, coshΔτt, sinhΔτt, adjoint)
        lmul_allocations(args...) # compile
        ldiv_allocations(args...) # compile
        @test lmul_allocations(args...) == 0
        @test ldiv_allocations(args...) == 0
    end
end

@testitem "Checkerboard multiplies reject inconsistent sizes" tags=[:errors] setup=[CheckerboardSetup] begin

    for f! in (checkerboard_lmul!, checkerboard_ldiv!)

        # wrong number of imaginary-time slices
        @test_throws DimensionMismatch f!(zeros(ComplexF64, Lτ + 1, N), neighbor_table, coshΔτt, sinhΔτt)
        # too few orbitals for the neighbor table
        @test_throws DimensionMismatch f!(zeros(ComplexF64, Lτ, N - 1), neighbor_table, coshΔτt, sinhΔτt)
        # vector length not a multiple of Lτ
        @test_throws DimensionMismatch f!(zeros(ComplexF64, Lτ * N + 1), neighbor_table, coshΔτt, sinhΔτt)
        # cosh and sinh arrays of different sizes
        @test_throws DimensionMismatch f!(copy(v), neighbor_table, coshΔτt, sinhΔτt[:, 1:H-1])
        # neighbor table with a different number of hoppings
        @test_throws DimensionMismatch f!(copy(v), neighbor_table[:, 1:H-1], coshΔτt, sinhΔτt)
        # interval outside the range of hoppings
        @test_throws DimensionMismatch f!(copy(v), neighbor_table, coshΔτt, sinhΔτt, interval = 1:H+1)
    end
end
