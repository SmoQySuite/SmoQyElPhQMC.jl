@testitem "Fermion determinant matrices can be constructed" tags=[:unit] setup=[HolsteinChain] begin

    # both forms of the fermion determinant matrix act on vectors of length N⋅Lτ
    for FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        fermion_det_matrix = FDM(fermion_path_integral, maxiter = maxiter, tol = tol)
        @test fermion_det_matrix isa FermionDetMatrix
        @test size(fermion_det_matrix) == (L*Lτ, L*Lτ)
    end
end
