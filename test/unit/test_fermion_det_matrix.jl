@testsnippet FermionDetMatrixSetup begin

    using SmoQyElPhQMC: mul_M!, mul_Mt!, mul_MtM!, mul_MMt!, lmul_M!, lmul_Mt!, lmul_MtM!, lmul_MMt!, update!

    # both forms of the fermion determinant matrix, and their dense equivalents
    fermion_det_matrices = (
        SymFermionDetMatrix(fermion_path_integral, maxiter = maxiter, tol = tol),
        AsymFermionDetMatrix(fermion_path_integral, maxiter = maxiter, tol = tol)
    )
    dense_matrices = map(dense_fermion_det_matrix, fermion_det_matrices)

    # random vector to multiply by, stored as an Lτ×N array
    v = randn(Xoshiro(2), ComplexF64, Lτ, L)
    x = vec(v)
end

@testitem "mul_M! applies the fermion determinant matrix" tags=[:unit] setup=[HolsteinChain, DenseFermionDetMatrix, FermionDetMatrixSetup] begin

    for (fdm, M) in zip(fermion_det_matrices, dense_matrices)
        u = similar(v)
        mul_M!(u, fdm, v)
        @test vec(u) ≈ M * x
    end
end

@testitem "mul_Mt! applies the adjoint of the fermion determinant matrix" tags=[:unit] setup=[HolsteinChain, DenseFermionDetMatrix, FermionDetMatrixSetup] begin

    for (fdm, M) in zip(fermion_det_matrices, dense_matrices)
        u = similar(v)
        mul_Mt!(u, fdm, v)
        @test vec(u) ≈ M' * x
    end
end

@testitem "mul! applies M†M and mul_MMt! applies MM†" tags=[:unit] setup=[HolsteinChain, DenseFermionDetMatrix, FermionDetMatrixSetup] begin

    for (fdm, M) in zip(fermion_det_matrices, dense_matrices)
        u = similar(v)
        mul!(u, fdm, v)
        @test vec(u) ≈ M' * M * x
        mul_MtM!(u, fdm, v)
        @test vec(u) ≈ M' * M * x
        mul_MMt!(u, fdm, v)
        @test vec(u) ≈ M * M' * x
    end
end

@testitem "In-place multiplies match out-of-place multiplies" tags=[:unit] setup=[HolsteinChain, DenseFermionDetMatrix, FermionDetMatrixSetup] begin

    for fdm in fermion_det_matrices
        for (lmul_f!, mul_f!) in ((lmul_M!, mul_M!), (lmul_Mt!, mul_Mt!), (lmul_MtM!, mul_MtM!), (lmul_MMt!, mul_MMt!), (lmul!, mul!))
            u = similar(v)
            mul_f!(u, fdm, v)
            w = copy(v)
            lmul_f!(fdm, w)
            @test w ≈ u
        end
        # mul! with the input and output the same array
        u = similar(v)
        mul!(u, fdm, v)
        w = copy(v)
        mul!(w, fdm, w)
        @test w ≈ u
    end
end

@testitem "ldiv! applies the inverse of M†M" tags=[:unit] setup=[HolsteinChain, DenseFermionDetMatrix, FermionDetMatrixSetup] begin

    for (fdm, M) in zip(fermion_det_matrices, dense_matrices)
        y = (M' * M) \ x

        u = zeros(ComplexF64, Lτ, L)
        iters, ϵ = ldiv!(u, fdm, v, tol = 1e-12)
        @test 0 < iters < fdm.cgs.maxiter
        @test vec(u) ≈ y

        w = copy(v)
        iters, ϵ = ldiv!(fdm, w, tol = 1e-12)
        @test vec(w) ≈ y
    end
end

@testitem "update! reflects new phonon fields" tags=[:unit] setup=[HolsteinChain, DenseFermionDetMatrix, FermionDetMatrixSetup] begin

    # new phonon fields, and the fermion path integral they define
    electron_phonon_parameters.x .= randn(Xoshiro(3), size(electron_phonon_parameters.x)...)
    new_fermion_path_integral = FermionPathIntegral(
        tight_binding_parameters = tight_binding_parameters,
        β = β, Δτ = Δτ
    )
    initialize!(new_fermion_path_integral, electron_phonon_parameters)

    for (FDM, fdm) in zip((SymFermionDetMatrix, AsymFermionDetMatrix), fermion_det_matrices)
        update!(fdm, new_fermion_path_integral)
        new_fdm = FDM(new_fermion_path_integral, maxiter = maxiter, tol = tol)
        @test fdm.expnΔτV ≈ new_fdm.expnΔτV
        @test dense_fermion_det_matrix(fdm) ≈ dense_fermion_det_matrix(new_fdm)
    end
end

@testitem "Fermion determinant matrices support complex hoppings" tags=[:unit] setup=[DenseFermionDetMatrix] begin

    using SmoQyDQMC
    import SmoQyDQMC.LatticeUtilities as lu
    using SmoQyElPhQMC: mul_M!, mul_Mt!
    using Random

    # 3×2 square lattice with complex hoppings and a Holstein coupling
    rng = Xoshiro(4)
    β, Δτ = 0.6, 0.1
    unit_cell = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0]])
    lattice = lu.Lattice(L = [3, 2], periodic = [true, true])
    model_geometry = ModelGeometry(unit_cell, lattice)
    bond_x = lu.Bond(orbitals = (1,1), displacement = [1, 0])
    bond_y = lu.Bond(orbitals = (1,1), displacement = [0, 1])
    add_bond!(model_geometry, bond_x)
    add_bond!(model_geometry, bond_y)
    tight_binding_model = TightBindingModel(
        model_geometry = model_geometry,
        t_bonds = [bond_x, bond_y], t_mean = [cis(0.3), 0.7 * cis(-0.5)],
        μ = 0.2, ϵ_mean = [0.0]
    )
    electron_phonon_model = ElectronPhononModel(model_geometry = model_geometry, tight_binding_model = tight_binding_model)
    phonon_id = add_phonon_mode!(
        electron_phonon_model = electron_phonon_model,
        phonon_mode = PhononMode(basis_vec = [0.0, 0.0], Ω_mean = 1.0)
    )
    add_holstein_coupling!(
        electron_phonon_model = electron_phonon_model,
        holstein_coupling = HolsteinCoupling(
            model_geometry = model_geometry, phonon_id = phonon_id, orbital_id = 1,
            displacement = [0, 0], α_mean = 1.0, ph_sym_form = true
        ),
        model_geometry = model_geometry
    )
    tight_binding_parameters = TightBindingParameters(tight_binding_model = tight_binding_model, model_geometry = model_geometry, rng = rng)
    electron_phonon_parameters = ElectronPhononParameters(
        β = β, Δτ = Δτ,
        electron_phonon_model = electron_phonon_model,
        tight_binding_parameters = tight_binding_parameters,
        model_geometry = model_geometry, rng = rng
    )
    fermion_path_integral = FermionPathIntegral(tight_binding_parameters = tight_binding_parameters, β = β, Δτ = Δτ)
    initialize!(fermion_path_integral, electron_phonon_parameters)
    @test eltype(fermion_path_integral.t) <: Complex

    v = randn(rng, ComplexF64, size(fermion_path_integral.V')...)
    for FDM in (SymFermionDetMatrix, AsymFermionDetMatrix)
        fdm = FDM(fermion_path_integral, tol = 1e-12)
        @test fdm isa FDM{ComplexF64, Float64}
        @test eltype(fdm.coshΔτt) == Float64
        M = dense_fermion_det_matrix(fdm)
        u = similar(v)
        mul_M!(u, fdm, v)
        @test vec(u) ≈ M * vec(v)
        mul_Mt!(u, fdm, v)
        @test vec(u) ≈ M' * vec(v)
        u = zeros(ComplexF64, size(v))
        ldiv!(u, fdm, v)
        @test vec(u) ≈ (M' * M) \ vec(v)
    end
end

@testitem "Fermion determinant matrix multiply does not allocate" tags=[:unit] setup=[HolsteinChain, DenseFermionDetMatrix, FermionDetMatrixSetup] begin

    # measure inside a function so only the multiply itself is counted
    mul_allocations(u, fdm, v) = @allocated mul!(u, fdm, v)

    for fdm in fermion_det_matrices
        u = similar(v)
        mul_allocations(u, fdm, v) # compile
        @test mul_allocations(u, fdm, v) == 0
    end
end

@testitem "Fermion determinant matrix size" tags=[:unit] setup=[HolsteinChain, DenseFermionDetMatrix, FermionDetMatrixSetup] begin

    for fdm in fermion_det_matrices
        @test size(fdm) == (L*Lτ, L*Lτ)
        @test size(fdm, 1) == size(fdm, 2) == L*Lτ
        @test size(fdm, 3) == 1
    end
end

@testitem "Fermion determinant matrix size rejects non-positive dimensions" tags=[:errors] setup=[HolsteinChain, DenseFermionDetMatrix, FermionDetMatrixSetup] begin

    for fdm in fermion_det_matrices
        @test_throws ArgumentError size(fdm, 0)
    end
end
