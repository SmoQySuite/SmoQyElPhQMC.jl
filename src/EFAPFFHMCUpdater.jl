@doc raw"""
    struct EFAPFFHMCUpdater{T<:Number, E<:AbstractFloat, PFFT, PIFFT}

Type defining a hybrid/Hamiltonian Monte Carlo (HMC) update of the phonon fields, using the fermionic action
formulated by introducing a complex pseudo-fermion field (PFF) ``\Phi``, as described in [`PFFCalculator`](@ref).
Exact Fourier acceleration (EFA) is used to evolve the phonon fields exactly under the harmonic part of
the bosonic action, which reduces autocorrelation times.

# Fields

- `Nt::Int`: Default number of HMC time-steps.
- `Δt::E`: Default HMC time-step.
- `δ::E`: Default fractional noise added to the time-step `Δt`.
- `x0::Matrix{E}`: The phonon fields at the start of an update, restored if the update is rejected.
- `p::Matrix{E}`: The momenta conjugate to the phonon fields.
- `∂S∂x::Matrix{E}`: The derivative of the action with respect to the phonon fields.
- `efa::ExactFourierAccelerator{E}`: Performs the exact Fourier acceleration.
- `t0::Vector{T}`: The hoppings of the fermion path integral at the start of an update, restored if the update is rejected.
- `V0::Vector{E}`: The on-site energies of the fermion path integral at the start of an update, restored if the update is rejected.
"""
struct EFAPFFHMCUpdater{T<:Number, E<:AbstractFloat, PFFT, PIFFT}

    Nt::Int
    Δt::E
    δ::E
    x0::Matrix{E}
    p::Matrix{E}
    ∂S∂x::Matrix{E}
    efa::SmoQyDQMC.ExactFourierAccelerator{E, PFFT, PIFFT}
    t0::Vector{T}
    V0::Vector{E}
end


@doc raw"""
    EFAPFFHMCUpdater(;
        # Keyword Arguments
        electron_phonon_parameters::ElectronPhononParameters{T,E},
        Nt::Int,
        Δt::Real = π/(2*Nt),
        η::Real = 0.0,
        δ::Real = 0.05
    ) where {T<:Number, E<:AbstractFloat}

Initialize an instance of the [`EFAPFFHMCUpdater`](@ref) type, defining an EFA-PFF-HMC update.
The values of `Δt`, `η` and `δ` are converted to the type `E`.

# Keyword Arguments

- `electron_phonon_parameters::ElectronPhononParameters{T,E}`: Parameters defining the electron-phonon model.
- `Nt::Int`: Number of HMC time-steps.
- `Δt::Real = π/(2*Nt)`: Time-step for HMC update.
- `η::Real = 0.0`: Regularization parameter for EFA.
- `δ::Real = 0.05`: Fractional noise to add to the time-step `Δt`.
"""
function EFAPFFHMCUpdater(;
    # Keyword Arguments
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    Nt::Int,
    Δt::Real = π/(2*Nt),
    η::Real = 0.0,
    δ::Real = 0.05
) where {T<:Number, E<:AbstractFloat}

    # convert to the floating point type of the phonon fields
    Δt, η, δ = E(Δt), E(η), E(δ)

    (; β, Δτ, phonon_parameters, x) = electron_phonon_parameters
    (; Ω, M) = phonon_parameters

    # number of phonon modes and imaginary-time slices
    Nph, Lτ = size(x)

    # allocate arrays
    x0 = zeros(E, Nph, Lτ)
    p = zeros(E, Nph, Lτ)
    ∂S∂x = zeros(E, Nph, Lτ)

    # initialize exact fourier accelerator
    efa = SmoQyDQMC.ExactFourierAccelerator(Ω, M, β, Δτ, η)

    # storage for the initial hoppings and on-site energies of the fermion path integral,
    # sized on the first call to hmc_update!
    t0 = T[]
    V0 = E[]

    return EFAPFFHMCUpdater(Nt, Δt, δ, x0, p, ∂S∂x, efa, t0, V0)
end


@doc raw"""
    hmc_update!(
        # ARGUMENTS
        electron_phonon_parameters::ElectronPhononParameters{T,E},
        hmc_updater::EFAPFFHMCUpdater{T,E};
        # KEYWORD ARGUMENTS
        fermion_path_integral::FermionPathIntegral{Th,T},
        fermion_det_matrix::FermionDetMatrix{T,E},
        pff_calculator::PFFCalculator{E},
        rng::AbstractRNG,
        recenter!::Function = identity,
        Nt::Int = hmc_updater.Nt,
        Δt::E = hmc_updater.Δt,
        δ::E = hmc_updater.δ,
        tol_action::E = fermion_det_matrix.cgs.tol,
        tol_force::E = sqrt(fermion_det_matrix.cgs.tol),
        maxiter::Int = fermion_det_matrix.cgs.maxiter,
        preconditioner = I
    ) where {Th<:Number, T<:Number, E<:AbstractFloat}

Perform an EFA-PFF-HMC update to the phonon fields, which stands for a pseudo-fermion field (PFF)
hybrid/Hamiltonian Monte Carlo (HMC) update with exact Fourier acceleration (EFA) used to reduce autocorrelation times.
New pseudo-fermion fields are sampled at the start of each update.

Returns `(accepted, iters_avg)`, where `accepted` is whether the update was accepted, and `iters_avg` is
the average number of conjugate gradient iterations per solve. If the update is rejected, then the phonon fields,
`fermion_path_integral` and `fermion_det_matrix` are restored to their values at the start of the update.

# Arguments

- `electron_phonon_parameters::ElectronPhononParameters{T,E}`: Parameters defining the electron-phonon model, whose phonon fields are updated.
- `hmc_updater::EFAPFFHMCUpdater{T,E}`: Defines the EFA-PFF-HMC update.

# Keyword Arguments

- `fermion_path_integral::FermionPathIntegral{Th,T}`: Fermion path integral, kept consistent with the phonon fields.
- `fermion_det_matrix::FermionDetMatrix{T,E}`: Fermion determinant matrix, kept consistent with the phonon fields.
- `pff_calculator::PFFCalculator{E}`: Used to sample the pseudo-fermion fields and evaluate the fermionic action and its derivative.
- `rng::AbstractRNG`: Random number generator.
- `recenter!::Function = identity`: Function to recenter the phonon fields, applied each time they are evolved.
- `Nt::Int = hmc_updater.Nt`: Number of HMC time-steps.
- `Δt::E = hmc_updater.Δt`: Time-step for HMC update.
- `δ::E = hmc_updater.δ`: Fractional noise to add to the time-step `Δt`.
- `tol_action::E = fermion_det_matrix.cgs.tol`: Tolerance used in CG solve to evaluate fermionic action.
- `tol_force::E = sqrt(fermion_det_matrix.cgs.tol)`: Tolerance used in CG solve to evaluate derivative of fermionic action.
- `maxiter::Int = fermion_det_matrix.cgs.maxiter`: Maximum number of iterations for CG solve.
- `preconditioner = I`: Preconditioner used in CG solves.
"""
function hmc_update!(
    # ARGUMENTS
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    hmc_updater::EFAPFFHMCUpdater{T,E};
    # KEYWORD ARGUMENTS
    fermion_path_integral::FermionPathIntegral{Th,T},
    fermion_det_matrix::FermionDetMatrix{T,E},
    pff_calculator::PFFCalculator{E},
    rng::AbstractRNG,
    recenter!::Function = identity,
    Nt::Int = hmc_updater.Nt,
    Δt::E = hmc_updater.Δt,
    δ::E = hmc_updater.δ,
    tol_action::E = fermion_det_matrix.cgs.tol,
    tol_force::E = sqrt(fermion_det_matrix.cgs.tol),
    maxiter::Int = fermion_det_matrix.cgs.maxiter,
    preconditioner = I
) where {Th<:Number, T<:Number, E<:AbstractFloat}

    (; x0, p, ∂S∂x, efa, t0, V0) = hmc_updater
    (; x, Δτ, dispersion_parameters, phonon_parameters) = electron_phonon_parameters

    # add a bit of noise to the time-step Δt
    Δt = Δt * (1 + (2*rand(rng, E)-1)*δ)

    # record initial phonon configuration
    copyto!(x0, x)

    # record the initial hoppings and on-site energies, the fields of the fermion path integral
    # that depend on the phonon fields, to restore them exactly if the update is rejected
    resize!(t0, length(fermion_path_integral.t))
    resize!(V0, length(fermion_path_integral.V))
    copyto!(t0, fermion_path_integral.t)
    copyto!(V0, fermion_path_integral.V)

    # sample pseudofermion fields and get initial fermionic action
    Sf = sample_pseudofermion_fields!(
        pff_calculator, electron_phonon_parameters, fermion_det_matrix, rng
    )

    # calculate initial bosonic action
    Sb = SmoQyDQMC.bosonic_action(electron_phonon_parameters, holstein_correction = false)

    # calculate total initial action
    S = Sf + Sb

    # initialize momentum p
    K = SmoQyDQMC.initialize_momentum!(p, efa, rng)

    # Calculate total initial energy
    H = S + K

    # evolve momentum and phonon fields according to bosonic action and update the
    # fermion path integrals to reflect the change in the phonon fields
    SmoQyDQMC.update!(fermion_path_integral, electron_phonon_parameters, x, -1)
    SmoQyDQMC.evolve_eom!(x, p, Δt/2, efa)
    recenter!(x)
    SmoQyDQMC.update!(fermion_path_integral, electron_phonon_parameters, x, +1)
    update!(fermion_det_matrix, fermion_path_integral)

    # average iterations initialized to zero
    iters_avg = zero(E)

    # variable to keep track of whether numerical stability was maintained
    numerically_stable = true

    # iterate over HMC time-steps
    for t in 1:Nt

        # initialize derivative of action to zero
        fill!(∂S∂x, 0)

        # attempt to evaluate the derivative of the fermionic action
        try

            # calculate derivative of fermionic action, which accounts for both spin species
            Sf, iters, ϵ = calculate_derivative_fermionic_action!(
                ∂S∂x, pff_calculator, electron_phonon_parameters, fermion_det_matrix, preconditioner, rng, tol_force, maxiter
            )
            iters_avg += iters / (Nt+1)
        
        # if a numerical instability occurred
        catch e

            # warn that a numerical instability occurred during the update
            @warn "Failed to evaluate derivative of Fermionic action during EFA-PFF-HMC trajectory, rejecting update." exception=(e, catch_backtrace())

            # set numerically stable to false
            numerically_stable = false

            # exit the HMC update
            break
        end

        # calculate the anharmonic phonon potential contribution to the action derivative
        SmoQyDQMC.eval_derivative_anharmonic_action!(∂S∂x, x, Δτ, phonon_parameters)

        # calculate the dispersive phonon potential contribution to the action derivative
        SmoQyDQMC.eval_derivative_dispersive_action!(∂S∂x, x, Δτ, dispersion_parameters, phonon_parameters)

        # update momentum
        @. p = p - Δt * ∂S∂x

        # evolve momentum and phonon fields according to bosonic action and update the
        # fermion path integrals to reflect the change in the phonon fields
        SmoQyDQMC.update!(fermion_path_integral, electron_phonon_parameters, x, -1)
        Δt′ = (t==Nt) ? Δt/2 : Δt
        SmoQyDQMC.evolve_eom!(x, p, Δt′, efa)
        recenter!(x)
        SmoQyDQMC.update!(fermion_path_integral, electron_phonon_parameters, x, +1)
        update!(fermion_det_matrix, fermion_path_integral)
    end

    # initialize variable to record final fermionic action
    Sf′ = zero(E)

    # proceed with update if numerically stable
    if numerically_stable

        # attempt to calculate final fermionic action
        try
            # calculate final fermionic action
            Sf′, iters, ϵ = calculate_fermionic_action!(
                pff_calculator, electron_phonon_parameters, fermion_det_matrix,
                preconditioner, rng, tol_action, maxiter
            )
            iters_avg += iters / (Nt+1)

        # if a numerical instability occurred
        catch e

            # warn that a numerical instability occurred during the update
            @warn "Failed to evaluate final fermionic action in EFA-PFF-HMC update, rejecting update." exception=(e, catch_backtrace())

            # set numerically stable to false
            numerically_stable = false
        end
    end

    # if numerically stable proceed with update
    if numerically_stable

        # calculate final bosonic action
        Sb′ = SmoQyDQMC.bosonic_action(electron_phonon_parameters, holstein_correction = false)

        # calculate final total action
        S′ = Sf′ + Sb′

        # calculate final total kinetic energy
        K′ = SmoQyDQMC.kinetic_energy(p, efa)

        # calculate total final energy
        H′= S′ + K′

        # calculate change in energy from initial to final state
        ΔH = H′ - H

        # calculate the acceptance probability, rejecting the update if the energy is not finite
        P = isfinite(ΔH) ? min(one(E), exp(-ΔH)) : zero(E)

    # if numerically unstable
    else

        # set acceptance rate to zero
        P = zero(E)
    end

    # determine if update accepted
    accepted = rand(rng) < P

    # if update is rejected
    if !(accepted)

        # restore the fermion path integral to the initial phonon configuration, copying the recorded
        # values rather than updating it incrementally, which would give NaN if the phonon fields diverged
        copyto!(fermion_path_integral.t, t0)
        copyto!(fermion_path_integral.V, V0)

        # update fermion determinant matrix to reflect initial phonon configuration
        update!(fermion_det_matrix, fermion_path_integral)

        # revert to initial phonon configuration
        copyto!(x, x0)
    end

    return accepted, iters_avg
end