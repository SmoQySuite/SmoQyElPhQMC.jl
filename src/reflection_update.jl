@doc raw"""
    reflection_update!(
        # ARGUMENTS
        electron_phonon_parameters::ElectronPhononParameters{T,E},
        pff_calculator::PFFCalculator{E};
        # KEYWORD ARGUMENTS
        fermion_path_integral::FermionPathIntegral{Th,T},
        fermion_det_matrix::FermionDetMatrix{T,E},
        rng::AbstractRNG,
        preconditioner = I,
        tol::E = fermion_det_matrix.cgs.tol,
        maxiter::Int = fermion_det_matrix.cgs.maxiter,
        phonon_types = nothing
    ) where {Th<:Number, T<:Number, E<:AbstractFloat}

Randomly sample a phonon mode in the lattice, and propose an update that reflects all the phonon fields
associated with that phonon mode, ``x \rightarrow -x``. The argument `phonon_types` specifies the phonon IDs
from which the phonon mode to reflect is sampled. If `phonon_types = nothing`, then all types of phonon modes are included.
Phonon modes with infinite mass are never sampled. This function returns a tuple containing `(accepted, iters)`, where `accepted` is a boolean indicating whether
the update was accepted or rejected, and `iters` is the number of CG iterations performed to calculate the fermionic action.
New pseudo-fermion fields are sampled at the start of each update.
"""
function reflection_update!(
    # ARGUMENTS
    electron_phonon_parameters::ElectronPhononParameters{T,E},
    pff_calculator::PFFCalculator{E};
    # KEYWORD ARGUMENTS
    fermion_path_integral::FermionPathIntegral{Th,T},
    fermion_det_matrix::FermionDetMatrix{T,E},
    rng::AbstractRNG,
    preconditioner = I,
    tol::E = fermion_det_matrix.cgs.tol,
    maxiter::Int = fermion_det_matrix.cgs.maxiter,
    phonon_types = nothing
) where {Th<:Number, T<:Number, E<:AbstractFloat}

    phonon_parameters = electron_phonon_parameters.phonon_parameters
    holstein_parameters = electron_phonon_parameters.holstein_parameters_up
    ssh_parameters = electron_phonon_parameters.ssh_parameters_up
    x = electron_phonon_parameters.x

    # get the mass associated with each phonon
    M = phonon_parameters.M

    # get the number of phonon modes per unit cell
    nphonon = phonon_parameters.nphonon

    # total number of phonon modes
    Nphonon = phonon_parameters.Nphonon

    # number of unit cells
    Nunitcells = Nphonon ÷ nphonon

    # sample random phonon mode
    phonon_mode = SmoQyDQMC._sample_phonon_mode(rng, nphonon, Nunitcells, M, phonon_types)

    # whether the exponentiated on-site energy matrix needs to be updated with the phonon field,
    # true if phonon mode appears in holstein coupling
    calculate_exp_V = (phonon_mode in holstein_parameters.coupling_to_phonon)

    # whether the exponentiated hopping matrix needs to be updated with the phonon field,
    # true if phonon mode appears in SSH coupling
    calculate_exp_K = (phonon_mode in ssh_parameters.coupling_to_phonon)

    # get the corresponding phonon fields
    x_i = @view x[phonon_mode, :]

    # sample pseudofermion fields and calculate initial fermionic action
    Sf = sample_pseudofermion_fields!(
        pff_calculator, electron_phonon_parameters, fermion_det_matrix, rng
    )

    # calculate the initial bosonic action
    Sb = SmoQyDQMC.bosonic_action(electron_phonon_parameters, holstein_correction = false)

    # calculate total initial action
    S = Sf + Sb

    # subtract off the effect of the current phonon configuration on the fermion path integrals
    if calculate_exp_V
        SmoQyDQMC.update!(fermion_path_integral, holstein_parameters, x, -1)
    end
    if calculate_exp_K
        SmoQyDQMC.update!(fermion_path_integral, ssh_parameters, x, -1)
    end

    # reflect phonon fields for chosen mode
    @. x_i = -x_i

    # update the fermion path integrals to reflect new phonon field configuration
    if calculate_exp_V
        SmoQyDQMC.update!(fermion_path_integral, holstein_parameters, x, +1)
    end
    if calculate_exp_K
        SmoQyDQMC.update!(fermion_path_integral, ssh_parameters, x, +1)
    end

    # update the fermion determinant matrix
    update!(fermion_det_matrix, fermion_path_integral)

    # flag to assess numerical stability
    numerically_stable = true

    # initialize final fermionic action to zero.
    Sf′ = zero(E)

    # initialize iters to zero
    iters = 0

    # Attempt to compute final fermionic action
    try

        # calculate final fermionic action
        Sf′, iters, ϵ = calculate_fermionic_action!(
            pff_calculator, electron_phonon_parameters, fermion_det_matrix,
            preconditioner, rng, tol, maxiter
        )

    # If failed to calculate the final fermionic action.
    catch e

        # provide info about failed proposal
        @info "Failed to evaluate fermionic action for proposed state in reflection update, update rejected." exception=(e, catch_backtrace())

        # record numerical instability
        numerically_stable = false
    end

    # proceed with update if numerically stable
    if numerically_stable

        # calculate the final bosonic action
        Sb′ = SmoQyDQMC.bosonic_action(electron_phonon_parameters, holstein_correction = false)

        # calculate total final action
        S′ = Sf′ + Sb′

        # calculate the change in action
        ΔS = S′ - S

        # calculate acceptance probability
        P = min(one(E), exp(-ΔS))

    # if numerically unstable
    else

        # set acceptance probability to zero
        P = zero(E)
    end

    # if update is accepted
    if rand(rng) < P
        accepted = true
    # if update is rejected
    else
        accepted = false
        # subtract off the effect of the current phonon configuration on the fermion path integrals
        if calculate_exp_V
            SmoQyDQMC.update!(fermion_path_integral, holstein_parameters, x, -1)
        end
        if calculate_exp_K
            SmoQyDQMC.update!(fermion_path_integral, ssh_parameters, x, -1)
        end
        # revert to the original phonon configuration
        @. x_i = -x_i
        # update the fermion path integrals to reflect new phonon field configuration
        if calculate_exp_V
            SmoQyDQMC.update!(fermion_path_integral, holstein_parameters, x, +1)
        end
        if calculate_exp_K
            SmoQyDQMC.update!(fermion_path_integral, ssh_parameters, x, +1)
        end
        # update the fermion determinant matrix
        update!(fermion_det_matrix, fermion_path_integral)
    end

    return accepted, iters
end