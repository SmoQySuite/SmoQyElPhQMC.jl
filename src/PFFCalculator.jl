@doc raw"""
    PFFCalculator{T<:AbstractFloat}

The `PFFCalculator` type, short for pseudo-fermion field calculator, is used to sample the
pseudo-fermion fields ``\Phi``, evaluate the fermionic action ``S_f``, and calculate its partial
derivatives ``\partial S_f/\partial x_{\tau,i}`` with respect to each phonon field ``x_{\tau,i}``.

The fermion determinants of both spin species are represented using a single complex pseudo-fermion field,
```math
\det\left( A^\dagger A \right) \propto \int d\Phi^\dagger d\Phi \, e^{-S_f},
\qquad S_f = \Phi^\dagger \left[ A^\dagger A \right]^{-1} \Phi,
```
where ``A = M \Lambda``, ``M`` is the fermion determinant matrix, and ``\Lambda`` is the Holstein shift matrix
arising from particle-hole symmetric Holstein couplings. The pseudo-fermion fields are sampled as
``\Phi = A^\dagger R``, where ``R`` is a vector of complex Gaussian random numbers, so that ``S_f = R^\dagger R``.

Both spin species are assumed to have the same electron-phonon couplings, and
``\det\left( A^\dagger A \right) = |\det A|^2`` takes the place of ``\det A_\uparrow \det A_\downarrow``.
These are equal for real hoppings. For complex hoppings they are equal only if the spin-down hoppings are the
complex conjugates of the spin-up hoppings, as for twisted boundary conditions with opposite twists for the
two spin species.

# Fields

- `Φ::Matrix{Complex{T}}`: Pseudo-fermion fields ``\Phi``, stored as an ``L_\tau \times N`` array, where ``N`` is the number of orbitals.
- `Λ::Matrix{T}`: Diagonal elements of the Holstein shift matrix ``\Lambda``.
- `u::Matrix{Complex{T}}`: Holds ``\Psi = \left[ A^\dagger A \right]^{-1} \Phi`` after the fermionic action is evaluated.
- `u′::Matrix{Complex{T}}`: Temporary storage.
- `u″::Matrix{Complex{T}}`: Temporary storage.
"""
struct PFFCalculator{T<:AbstractFloat}

    Φ::Matrix{Complex{T}}
    Λ::Matrix{T}
    u::Matrix{Complex{T}}
    u′::Matrix{Complex{T}}
    u″::Matrix{Complex{T}}
end

@doc raw"""
    PFFCalculator(
        electron_phonon_parameters::ElectronPhononParameters{T,E},
        fermion_det_matrix::FermionDetMatrix{T,E}
    ) where {T<:Number, E<:AbstractFloat}

Initialize and return an instance of the [`PFFCalculator`](@ref) type.
An `ArgumentError` is thrown if the spin-up and spin-down Holstein or SSH couplings differ. This includes
disordered couplings, as SmoQyDQMC draws disordered coupling constants independently for each spin species.
"""
function PFFCalculator(
    electron_phonon_parameters::ElectronPhononParameters{T, E},
    fermion_det_matrix::FermionDetMatrix{T, E}
) where {T<:Number, E<:AbstractFloat}

    # the method only supports spin-symmetric electron-phonon couplings
    check_spin_symmetric_couplings(electron_phonon_parameters)

    # length of imaginary-time axis
    Lτ = electron_phonon_parameters.Lτ

    # number of orbitals in lattice
    N = size(fermion_det_matrix, 1)
    Norbitals = N ÷ Lτ

    # allocate arrays
    Φ = zeros(Complex{E}, Lτ, Norbitals)
    Λ = zeros(E, Lτ, Norbitals)
    u = zeros(Complex{E}, Lτ, Norbitals)
    u′ = zeros(Complex{E}, Lτ, Norbitals)
    u″ = zeros(Complex{E}, Lτ, Norbitals)

    # allocate PFF calculator
    pff_calculator = PFFCalculator{E}(Φ, Λ, u, u′, u″)

    return pff_calculator
end

# Throw an ArgumentError if the spin-up and spin-down Holstein or SSH couplings differ, as the spin-down
# electrons are assumed to have the same couplings as the spin-up electrons, whose parameters are used throughout.
function check_spin_symmetric_couplings(electron_phonon_parameters::ElectronPhononParameters)

    (; holstein_parameters_up, holstein_parameters_dn, ssh_parameters_up, ssh_parameters_dn) = electron_phonon_parameters
    same_couplings(up, dn) = (up.α == dn.α) && (up.α2 == dn.α2) && (up.α3 == dn.α3) && (up.α4 == dn.α4)
    note = "Note that SmoQyDQMC draws disordered coupling constants (nonzero α_std) independently for each spin species."

    if !same_couplings(holstein_parameters_up, holstein_parameters_dn) ||
       (holstein_parameters_up.ph_sym_form != holstein_parameters_dn.ph_sym_form)
        throw(ArgumentError("SmoQyElPhQMC requires spin-symmetric Holstein couplings, but the spin-up and spin-down couplings differ. " * note))
    end
    if !same_couplings(ssh_parameters_up, ssh_parameters_dn)
        throw(ArgumentError("SmoQyElPhQMC requires spin-symmetric SSH couplings, but the spin-up and spin-down couplings differ. " * note))
    end

    return nothing
end

# sample Φ = A†⋅R = Λ†⋅M†⋅R, where R is complex Gaussian, returning the fermionic action Sf = |R|²
function sample_pseudofermion_fields!(
    pff_calculator::PFFCalculator{E},
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    fermion_det_matrix::FermionDetMatrix{T,E},
    rng = default_rng()
) where {T<:Number, E<:AbstractFloat}

    (; Λ, Φ) = pff_calculator
    # initialize Λ
    update_Λ!(Λ, electron_phonon_parameters)
    # initialize R
    randn!(rng, Φ)
    # Sf = |R|²
    Sf = real(dot(Φ,Φ))
    # M†⋅R
    lmul_Mt!(fermion_det_matrix, Φ)
    # Φ = Λ†⋅M†⋅R, where Λ† = Λᵀ as Λ is real
    mul_Λᵀ!(Φ, Λ, Φ)
    
    return Sf
end

# calculate the fermionic action Sf = Φ†⋅Ψ, where Ψ = [A†⋅A]⁻¹⋅Φ = Λ⁻¹⋅[M†⋅M]⁻¹⋅Λ⁻†⋅Φ is left in pff_calculator.u
function calculate_fermionic_action!(
    pff_calculator::PFFCalculator{E},
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    fermion_det_matrix::FermionDetMatrix{T,E},
    preconditioner,
    rng::AbstractRNG,
    tol::E = fermion_det_matrix.cgs.tol,
    maxiter::Int = fermion_det_matrix.cgs.maxiter
) where {T<:Number, E<:AbstractFloat}

    (; Φ, Λ, u) = pff_calculator
    Ψ = u

    # update Λ
    update_Λ!(Λ, electron_phonon_parameters)
    # Ψ = Λ⁻†⋅Φ
    ldiv_Λᵀ!(Ψ, Λ, Φ)
    # Ψ = [M†⋅M]⁻¹⋅Λ⁻†⋅Φ
    # EXPENSIVE PART, AS REQUIRES CONJUGATE GRADIENT SOLVE!!!
    iters, ϵ = ldiv!(
        Ψ, fermion_det_matrix, Ψ,
        preconditioner = preconditioner,
        rng = rng,
        maxiter = maxiter,
        tol = tol
    )
    # Ψ = Λ⁻¹⋅[M†⋅M]⁻¹⋅Λ⁻†⋅Φ = [A†⋅A]⁻¹⋅Φ
    ldiv_Λ!(Ψ, Λ, Ψ)
    # Sf = Φ†⋅Ψ = Φ†⋅[A†⋅A]⁻¹⋅Φ, which is real up to the conjugate gradient error
    Sf = dot(Φ,Ψ)
    if sqrt(tol) < abs(imag(Sf)/real(Sf))
        @warn "Complex Fermionic Action Encountered." Sf tol sqrt(tol) abs(imag(Sf)/real(Sf))
    end
    Sf = real(Sf)

    return Sf, iters, ϵ
end

# calculate the derivative of the fermionic action, ∂Sf/∂x = -2⋅Re([A⋅Ψ]†⋅[∂A/∂x]⋅Ψ), and add it to ∂Sf∂x,
# also returning the fermionic action Sf. As the pseudo-fermion fields represent both spin species, so does Sf.
function calculate_derivative_fermionic_action!(
    ∂Sf∂x::AbstractMatrix{E},
    pff_calculator::PFFCalculator{E},
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    fermion_det_matrix::FermionDetMatrix{T,E},
    preconditioner,
    rng::AbstractRNG,
    tol::E = fermion_det_matrix.cgs.tol,
    maxiter::Int = fermion_det_matrix.cgs.maxiter
) where {T<:Number, E<:AbstractFloat}

    (; Λ, u, u′, u″) = pff_calculator

    # Note: A = M⋅Λ, so ∂A/∂x = [∂M/∂x]⋅Λ + M⋅[∂Λ/∂x]
    # Rename vectors for convenience, with M†⋅A⋅Ψ overwriting Λ⋅Ψ once it is no longer needed
    Ψ, ΛΨ, AΨ, MadjAΨ = u, u′, u″, u′

    # Calculate Ψ = Λ⁻¹⋅[M†⋅M]⁻¹⋅Λ⁻†⋅Φ = [A†⋅A]⁻¹⋅Φ
    Sf, iters, ϵ = calculate_fermionic_action!(
        pff_calculator,
        electron_phonon_parameters,
        fermion_det_matrix,
        preconditioner, rng,
        tol, maxiter
    )

    # Calculate Λ⋅Ψ
    mul_Λ!(ΛΨ, Λ, Ψ)
    # Calculate A⋅Ψ = M⋅Λ⋅Ψ
    mul_M!(AΨ, fermion_det_matrix, ΛΨ)
    # Add -2⋅Re([A⋅Ψ]†⋅[∂M/∂x]⋅[Λ⋅Ψ]) to ∂Sf/∂x
    mul_νRe∂M∂x!(∂Sf∂x, E(-2), AΨ, ΛΨ, fermion_det_matrix, electron_phonon_parameters)

    # Calculate M†⋅A⋅Ψ = M†⋅M⋅Λ⋅Ψ
    mul_Mt!(MadjAΨ, fermion_det_matrix, AΨ)
    # Add -2⋅Re([M†⋅A⋅Ψ]†⋅[∂Λ/∂x]⋅Ψ) to ∂Sf/∂x, giving in total
    # -2⋅Re([A⋅Ψ]†⋅[∂M/∂x]⋅[Λ⋅Ψ]) - 2⋅Re([A⋅Ψ]†⋅M⋅[∂Λ/∂x]⋅Ψ) = -2⋅Re([A⋅Ψ]†⋅[∂A/∂x]⋅Ψ)
    mul_νRe∂Λ∂x!(∂Sf∂x, E(-2), MadjAΨ, Ψ, Λ, electron_phonon_parameters)

    return Sf, iters, ϵ
end