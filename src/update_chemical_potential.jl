@doc raw"""
    update_chemical_potential!(
        # ARGUMENTS
        fermion_det_matrix::FermionDetMatrix{T,E},
        greens_estimator::GreensEstimator{E,D};
        # KEYWORD ARGUMENTS
        chemical_potential_tuner::MuTunerLogger{E},
        tight_binding_parameters::TightBindingParameters{T,E},
        fermion_path_integral::FermionPathIntegral{H,T},
        preconditioner = I,
        rng::AbstractRNG = Random.default_rng(),
        update_greens_estimator::Bool = true,
        tol::E = fermion_det_matrix.cgs.tol,
        maxiter::Int = fermion_det_matrix.cgs.maxiter
    ) where {D, H<:Number, T<:Number, E<:AbstractFloat}

Update the chemical potential ``\mu`` in the simulation to approach the target density/filling.
The density ``\langle n \rangle`` and ``\langle N^2 \rangle`` are estimated with `greens_estimator`, and the
new chemical potential is used to update `tight_binding_parameters`, `fermion_path_integral` and `fermion_det_matrix`.

If `update_greens_estimator = true`, then `greens_estimator` is first updated to reflect the current
state of the `fermion_det_matrix`. If it already reflects it, for instance because measurements were just made with
[`make_measurements!`](@ref), then `update_greens_estimator = false` reuses that estimate and avoids repeating the solves.
Note that `greens_estimator` is not updated to reflect the new chemical potential.

As the weight ``|\det M|^2`` sampled by SmoQyElPhQMC is positive, the sign passed to the
`chemical_potential_tuner` is always one, so the tuner may be initialized with either a real or a complex sign.

Returns the average number of conjugate gradient iterations per random vector used to update the Green's function
estimator, which is zero if `update_greens_estimator = false`.
"""
function update_chemical_potential!(
    # ARGUMENTS
    fermion_det_matrix::FermionDetMatrix{T,E},
    greens_estimator::GreensEstimator{E,D};
    # KEYWORD ARGUMENTS
    chemical_potential_tuner::MuTunerLogger{E},
    tight_binding_parameters::TightBindingParameters{T,E},
    fermion_path_integral::FermionPathIntegral{H,T},
    preconditioner = I,
    rng::AbstractRNG = Random.default_rng(),
    update_greens_estimator::Bool = true,
    tol::E = fermion_det_matrix.cgs.tol,
    maxiter::Int = fermion_det_matrix.cgs.maxiter
) where {D, H<:Number, T<:Number, E<:AbstractFloat}

    # average number of conjugate gradient iterations per random vector, zero if the estimator is not updated
    iters = 0

    # update the Green's function estimator to reflect the current fermion determinant matrix
    if update_greens_estimator
        iters = update_greens_estimator!(
            greens_estimator, fermion_det_matrix,
            preconditioner = preconditioner,
            rng = rng, maxiter = maxiter, tol = tol
        )
    end

    # record the initial chemical potential
    μ′ = tight_binding_parameters.μ

    # the sign of the weight |det M|² is always one
    sgn = one(E)

    # calculate average density
    n = real(2 * measure_n(greens_estimator))

    # calculate ⟨N²⟩
    Nsqrd = real(measure_Nsqrd(greens_estimator))

    # update the chemical potential
    μ = MuTuner.update!(chemical_potential_tuner, n, Nsqrd, sgn)

    # update tight binding parameter chemical potential
    tight_binding_parameters.μ = μ

    # update fermion path integral
    V = fermion_path_integral.V
    @. V += -μ + μ′

    # update the fermion determinant matrix
    update!(fermion_det_matrix, fermion_path_integral)

    return iters
end
