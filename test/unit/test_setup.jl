# Shared fixtures for the unit tests. A test item uses one by listing it in `setup`, e.g.
#   @testitem "..." tags=[:unit] setup=[HolsteinChain] begin ... end

# A small Holstein chain with every object needed to build and apply the fermion
# determinant matrix. The phonon fields are randomly initialized with a fixed seed,
# so the setup is the same every time it is run.
@testsnippet HolsteinChain begin

    using SmoQyElPhQMC
    using SmoQyDQMC
    import SmoQyDQMC.LatticeUtilities as lu
    using LinearAlgebra
    using Random

    # model and simulation parameters, kept small so tests run quickly
    L  = 4    # number of sites
    β  = 1.0  # inverse temperature
    Δτ = 0.1  # imaginary-time discretization
    Lτ = round(Int, β/Δτ) # length of imaginary-time axis
    t  = 1.0  # nearest-neighbor hopping
    μ  = 0.1  # chemical potential
    Ω  = 1.0  # phonon frequency
    α  = 1.5  # electron-phonon coupling
    tol = 1e-10    # conjugate gradient tolerance
    maxiter = 1000 # maximum conjugate gradient iterations

    rng = Xoshiro(1)

    # define a one-dimensional chain
    unit_cell = lu.UnitCell(lattice_vecs = [[1.0]], basis_vecs = [[0.0]])
    lattice = lu.Lattice(L = [L], periodic = [true])
    model_geometry = ModelGeometry(unit_cell, lattice)
    bond = lu.Bond(orbitals = (1,1), displacement = [1])
    add_bond!(model_geometry, bond)

    # define the tight-binding model
    tight_binding_model = TightBindingModel(
        model_geometry = model_geometry,
        t_bonds = [bond], t_mean = [t],
        μ = μ, ϵ_mean = [0.0]
    )

    # define the holstein interaction
    electron_phonon_model = ElectronPhononModel(
        model_geometry = model_geometry,
        tight_binding_model = tight_binding_model
    )
    phonon_id = add_phonon_mode!(
        electron_phonon_model = electron_phonon_model,
        phonon_mode = PhononMode(basis_vec = [0.0], Ω_mean = Ω)
    )
    add_holstein_coupling!(
        electron_phonon_model = electron_phonon_model,
        holstein_coupling = HolsteinCoupling(
            model_geometry = model_geometry,
            phonon_id = phonon_id, orbital_id = 1,
            displacement = [0], α_mean = α, ph_sym_form = true
        ),
        model_geometry = model_geometry
    )

    # initialize model parameters
    tight_binding_parameters = TightBindingParameters(
        tight_binding_model = tight_binding_model,
        model_geometry = model_geometry,
        rng = rng
    )
    electron_phonon_parameters = ElectronPhononParameters(
        β = β, Δτ = Δτ,
        electron_phonon_model = electron_phonon_model,
        tight_binding_parameters = tight_binding_parameters,
        model_geometry = model_geometry,
        rng = rng
    )

    # initialize the fermion path integral with the phonon fields
    fermion_path_integral = FermionPathIntegral(
        tight_binding_parameters = tight_binding_parameters,
        β = β, Δτ = Δτ
    )
    initialize!(fermion_path_integral, electron_phonon_parameters)
end

# Dense reference matrices for a fermion determinant matrix, built from its stored
# checkerboard factors and exp(-Δτ⋅V) arrays. On time slice l, with the checkerboard
# matrix Γ_l = B_{h₂} ⋯ B_{h₁} (see checkerboard_matrix_multiply.jl), the propagators are
#   B_l = Γ_l⋅exp(-Δτ⋅V_l)⋅Γ_lᵀ  for a SymFermionDetMatrix,
#   B_l = exp(-Δτ⋅V_l)⋅Γ_l       for an AsymFermionDetMatrix,
# and M has the identity on its diagonal, -B_l below it, and +B_1 in its top-right corner.
# Vectors are indexed with imaginary time running fastest, matching an Lτ×N array.
@testsnippet DenseFermionDetMatrix begin

    using SmoQyElPhQMC
    using LinearAlgebra

    # dense checkerboard matrix Γ_l for time slice l
    function dense_checkerboard(fermion_det_matrix, l)
        (; checkerboard_neighbor_table, coshΔτt, sinhΔτt, expnΔτV) = fermion_det_matrix
        N = size(expnΔτV, 2)
        Γ = Matrix{ComplexF64}(I, N, N)
        for h in axes(checkerboard_neighbor_table, 2)
            i, j = checkerboard_neighbor_table[1, h], checkerboard_neighbor_table[2, h]
            B = Matrix{ComplexF64}(I, N, N)
            B[i, i] = coshΔτt[l, h]
            B[j, j] = coshΔτt[l, h]
            B[i, j] = sinhΔτt[l, h]
            B[j, i] = conj(sinhΔτt[l, h])
            Γ = B * Γ
        end
        return Γ
    end

    # dense propagator B_l for time slice l
    function dense_propagator(fermion_det_matrix, l)
        Γ = dense_checkerboard(fermion_det_matrix, l)
        expnΔτV = Diagonal(fermion_det_matrix.expnΔτV[l, :])
        if fermion_det_matrix isa SymFermionDetMatrix
            return Γ * expnΔτV * Γ'
        else
            return expnΔτV * Γ
        end
    end

    # dense fermion determinant matrix M
    function dense_fermion_det_matrix(fermion_det_matrix)
        Lτ, N = size(fermion_det_matrix.expnΔτV)
        M = zeros(ComplexF64, N * Lτ, N * Lτ)
        slice(l) = l:Lτ:N*Lτ
        for l in 1:Lτ
            M[slice(l), slice(l)] += I(N)
            if l == 1
                M[slice(1), slice(Lτ)] += dense_propagator(fermion_det_matrix, 1)
            else
                M[slice(l), slice(l-1)] -= dense_propagator(fermion_det_matrix, l)
            end
        end
        return M
    end
end
