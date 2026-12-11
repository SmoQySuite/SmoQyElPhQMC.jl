@doc raw"""
    abstract type KPMPreconditioner{T<:Number, E<:AbstractFloat} end

Abstract type representing a KPM preconditioner for the left-preconditioned linear system
```math
P^{-1} \cdot \left[ M^{\dagger} M^{\phantom\dagger} \right] \cdot x = P^{-1} \cdot b
```
that is solved using the conjugate gradient method, where ``M`` is the fermion determinant matrix.
The preconditioner is
```math
P^{-1} = \left[ \bar{M}^{\dagger} \bar{M}^{\phantom\dagger} \right]^{-1},
```
where
```math
\bar{M} = \left(\begin{array}{ccccc}
    I &  &  &  & \bar{B}\\
    -\bar{B} & I\\
    & -\bar{B} & \ddots\\
    &  & \ddots & \ddots\\
    &  &  & -\bar{B} & I
\end{array}\right)
```
is the fermion determinant matrix with every propagator matrix ``B_l`` replaced by the same matrix ``\bar{B}``.
The matrix ``\bar{B}`` has the same form as ``B_l``, but is built from the imaginary-time averages of the
factors making up ``B_l``, as described in [`SymKPMPreconditioner`](@ref) and [`AsymKPMPreconditioner`](@ref).

As ``\bar{M}`` is the same on every imaginary-time slice, a Fourier transform to fermionic Matsubara frequencies
block diagonalizes it, with the ``N \times N`` blocks
```math
\tilde{M}_n = I - e^{-i\phi_n} \bar{B}, \qquad \phi_n = \frac{\pi(2n-1)}{L_\tau}, \qquad n = 1, \dots, L_\tau.
```
The preconditioner is applied by transforming to frequency space, multiplying each block by
``\left[ \tilde{M}_n^{\dagger} \tilde{M}_n^{\phantom\dagger} \right]^{-1}``, which is evaluated using a
Chebyshev (KPM) expansion in powers of ``\bar{B}``, and transforming back to imaginary time.

The expansions require bounds ``(\epsilon_{\min}, \epsilon_{\max})`` on the spectrum of ``\bar{B}``, which are estimated
using Lanczos and then widened by a relative buffer, giving ``\left((1 - r_{\rm buf})\epsilon_{\min}, (1 + r_{\rm buf})\epsilon_{\max}\right)``.
The expansion order used for frequency ``\phi_n`` is
```math
\max\left(1, \left\lfloor (\epsilon_{\max} - \epsilon_{\min}) \left( \frac{a_1}{\phi_n'} + a_2 \right) \right\rfloor \right),
\qquad \phi_n' = \min(\phi_n, 2\pi - \phi_n),
```
evaluated with the widened bounds, so that the order is largest at the lowest frequencies, where ``\tilde{M}_n`` is most poorly conditioned.
If Lanczos fails, or the bounds are not finite with ``0 < \epsilon_{\min} < \epsilon_{\max}``, then the preconditioner
is disabled with a warning and acts as the identity until it is next updated.
"""
abstract type KPMPreconditioner{T<:Number, E<:AbstractFloat} end

@doc raw"""
    mutable struct SymKPMPreconditioner{T, E, Tfft, Tifft} <: KPMPreconditioner{T, E}

Type representing the [`KPMPreconditioner`](@ref) for the fermion determinant matrix
[`SymFermionDetMatrix`](@ref), defined using the symmetric propagator matrices
```math
B_l = \Gamma_l \, e^{-\Delta\tau V_l} \, \Gamma_l^\dagger,
```
where ``\Gamma_l`` is the checkerboard approximation of ``e^{-\Delta\tau K_l/2}``. Here
```math
\bar{B} = \bar{\Gamma} \, \overline{e^{-\Delta\tau V}} \, \bar{\Gamma}^\dagger,
\qquad \overline{e^{-\Delta\tau V}} = \frac{1}{L_\tau} \sum_{l=1}^{L_\tau} e^{-\Delta\tau V_l},
```
where ``\bar{\Gamma}`` is the checkerboard matrix built from the imaginary-time averages of the
``\cosh`` and ``\sinh`` factors making up ``\Gamma_l``. As ``\bar{B}`` is Hermitian,
```math
\left[ \tilde{M}_n^{\dagger} \tilde{M}_n^{\phantom\dagger} \right]^{-1} = f_n(\bar{B}),
\qquad f_n(b) = \frac{1}{b^2 - 2 b \cos\phi_n + 1},
```
and ``(\epsilon_{\min}, \epsilon_{\max})`` bound the eigenvalues of ``\bar{B}``.
The expansion order is calculated with ``2a_1`` in place of ``a_1``.
"""
mutable struct SymKPMPreconditioner{T, E, Tfft, Tifft} <: KPMPreconditioner{T, E}

    # whether preconditioner is active or not
    active::Bool
    # relative buffer applied to eigenvalue bounds calculated by Lanczos
    rbuf::E
    # number of Lanczos iterations used to approximate eigenvalue bounds
    n::Int
    # scales the part of the KPM expansion order growing as 1/ϕₙ at low frequencies
    a1::E
    # scales the frequency-independent part of the KPM expansion order
    a2::E
    # propagator matrix built from imaginary-time averaged factors
    B̄::SymChkbrdPropagator{T, E}
    # type to fourier transform vectors back and forth between τ and ωₙ
    U::FourierTransformer{E, Tfft, Tifft}
    # phases ϕₙ = π⋅(2n-1)/Lτ associated with each frequency
    ϕs::Vector{E}
    # bounds on the eigenvalues of B̄
    bounds::Tuple{E, E}
    # order of KPM expansion for each frequency
    order::Vector{Int}
    # KPM expansion coefficients for each frequency
    coefs::Vector{Vector{E}}
    # buffer used to calculate KPM coefficients
    buf::Vector{E}
    # temporary storage for KPM matrix-vector multiplies
    tmp::Matrix{Complex{E}}
    # vectors for performing Lanczos
    α_lanczos::Vector{E}
    # vectors for performing Lanczos
    β_lanczos::Vector{E}
    # temporary storage for Lanczos
    tmp_lanczos::Matrix{T}
    # temporary storage vectors for ldiv!
    v::Matrix{Complex{E}}
    # temporary storage vectors for ldiv!
    v′::Matrix{Complex{E}}
end

@doc raw"""
    mutable struct AsymKPMPreconditioner{T, E, Tfft, Tifft} <: KPMPreconditioner{T, E}

Type representing the [`KPMPreconditioner`](@ref) for the fermion determinant matrix
[`AsymFermionDetMatrix`](@ref), defined using the asymmetric propagator matrices
```math
B_l = e^{-\Delta\tau V_l} \, \Gamma_l,
```
where ``\Gamma_l`` is the checkerboard approximation of ``e^{-\Delta\tau K_l}``. Here
```math
\bar{B} = \overline{e^{-\Delta\tau V}} \, \bar{\Gamma},
\qquad \overline{e^{-\Delta\tau V}} = \frac{1}{L_\tau} \sum_{l=1}^{L_\tau} e^{-\Delta\tau V_l},
```
where ``\bar{\Gamma}`` is the checkerboard matrix built from the imaginary-time averages of the
``\cosh`` and ``\sinh`` factors making up ``\Gamma_l``. As ``\bar{B}`` is not Hermitian, the preconditioner applies
```math
\left[ \tilde{M}_n^{\dagger} \tilde{M}_n^{\phantom\dagger} \right]^{-1}
= \tilde{M}_n^{-1} \left[ \tilde{M}_n^{-1} \right]^{\dagger}
= g_n(\bar{B}) \, \left[ g_n(\bar{B}) \right]^{\dagger},
\qquad g_n(b) = \frac{1}{1 - e^{-i\phi_n} b},
```
where ``\left[ g_n(\bar{B}) \right]^{\dagger}`` is evaluated as the expansion of ``g_n`` in powers of ``\bar{B}^\dagger``
with complex conjugated coefficients. Here ``(\epsilon_{\min}, \epsilon_{\max})`` are estimated as the square roots of the
extremal eigenvalues of ``\bar{B}^\dagger \bar{B}``, i.e. they bound the singular values of ``\bar{B}``.
"""
mutable struct AsymKPMPreconditioner{T, E, Tfft, Tifft} <: KPMPreconditioner{T, E}

    # whether preconditioner is active or not
    active::Bool
    # relative buffer applied to eigenvalue bounds calculated by Lanczos
    rbuf::E
    # number of Lanczos iterations used to approximate eigenvalue bounds
    n::Int
    # scales the part of the KPM expansion order growing as 1/ϕₙ at low frequencies
    a1::E
    # scales the frequency-independent part of the KPM expansion order
    a2::E
    # propagator matrix built from imaginary-time averaged factors
    B̄::AsymChkbrdPropagator{T, E}
    # type to fourier transform vectors back and forth between τ and ωₙ
    U::FourierTransformer{E, Tfft, Tifft}
    # phases ϕₙ = π⋅(2n-1)/Lτ associated with each frequency
    ϕs::Vector{E}
    # bounds on the singular values of B̄
    bounds::Tuple{E, E}
    # order of KPM expansion for each frequency
    order::Vector{Int}
    # KPM expansion coefficients for each frequency
    coefs::Vector{Vector{Complex{E}}}
    # buffer used to calculate KPM coefficients
    buf::Vector{E}
    # temporary storage for KPM matrix-vector multiplies
    tmp::Matrix{Complex{E}}
    # vectors for performing Lanczos
    α_lanczos::Vector{E}
    # vectors for performing Lanczos
    β_lanczos::Vector{E}
    # temporary storage for Lanczos
    tmp_lanczos::Matrix{T}
    # temporary storage vectors for ldiv!
    v::Matrix{Complex{E}}
    # temporary storage vectors for ldiv!
    v′::Matrix{Complex{E}}
end


@doc raw"""
    KPMPreconditioner(
        fermion_det_matrix::FermionDetMatrix{T,E};
        # Keyword Arguments
        rng::AbstractRNG = Random.default_rng(),
        rbuf::Real = 0.10,
        n::Int = 20,
        a1::Real = 1.0,
        a2::Real = 1.0
    ) where {T<:Number, E<:AbstractFloat}

Initialize and return a [`SymKPMPreconditioner`](@ref) or [`AsymKPMPreconditioner`](@ref) for a
[`SymFermionDetMatrix`](@ref) or [`AsymFermionDetMatrix`](@ref) respectively. See [`KPMPreconditioner`](@ref)
for how `rbuf`, `a1` and `a2` determine the spectral bounds and expansion orders, which are converted to the type `E`.

# Arguments

- `fermion_det_matrix::FermionDetMatrix{T,E}`: Fermion determinant matrix.

# Keyword Arguments

- `rng::AbstractRNG = Random.default_rng()`: Random number generator used to initialize Lanczos.
- `rbuf::Real = 0.10`: Relative buffer ``r_{\rm buf}`` used to widen the bounds on the spectrum of ``\bar{B}`` estimated by Lanczos.
    When the preconditioner is updated, the expansions are only recalculated if a bound changes by more than ``r_{\rm buf}/2`` relative to its current value.
- `n::Int = 20`: Number of Lanczos iterations used to estimate the bounds on the spectrum of ``\bar{B}``.
- `a1::Real = 1.0`: Scales the part of the expansion order that grows as ``1/\phi_n`` at low frequencies.
- `a2::Real = 1.0`: Scales the frequency-independent part of the expansion order.
"""
function KPMPreconditioner(
    fermion_det_matrix::FermionDetMatrix{T,E};
    # Keyword Arguments
    rng::AbstractRNG = Random.default_rng(),
    rbuf::Real = 0.10,
    n::Int = 20,
    a1::Real = 1.0,
    a2::Real = 1.0
) where {T<:Number, E<:AbstractFloat}

    rbuf, a1, a2 = E(rbuf), E(a1), E(a2)

    (; expnΔτV, coshΔτt, sinhΔτt) = fermion_det_matrix
    (; checkerboard_neighbor_table, checkerboard_perm, checkerboard_colors) = fermion_det_matrix
    (Lτ, N) = size(expnΔτV)

    # initialize temporary storage vectors
    v = zeros(Complex{E}, Lτ, N)
    v′ = zeros(Complex{E}, N, Lτ)

    # initialize Fourier transformer
    U = FourierTransformer(E, Lτ, N)

    # initialize complex phases
    ϕs = [2π/Lτ*(ω+1/2) for ω in 0:(Lτ-1)]

    # half the frequencies
    Lτo2 = cld(Lτ, 2)

    # buffer for calculating coefficient
    buf = E[]

    # temporary storage for KPM matrix-vector multiply
    tmp = zeros(Complex{E}, N, 3)

    # initialize bounds
    bounds = (zero(E), zero(E))

    # vectors for performing Lanczos
    α_lanczos = zeros(E, n)
    β_lanczos = zeros(E, n-1)
    tmp_lanczos = zeros(T, N, 6)

    # initialize checkerboard matrix
    Nneighbors = size(checkerboard_neighbor_table, 2)
    colors = iszero(Nneighbors) ? Matrix{Int}(undef, 2, 0) : hcat([[first(r),last(r)] for r in checkerboard_colors]...)
    Γ = CheckerboardMatrix{T}(
        false, false, N, Nneighbors, length(checkerboard_colors),
        checkerboard_neighbor_table, vec(mean(coshΔτt, dims=1)), vec(mean(sinhΔτt, dims=1)),
        checkerboard_perm, invperm(checkerboard_perm), colors
    )

    if isa(fermion_det_matrix, SymFermionDetMatrix)

        # initialize order of KPM expansion for each frequency
        order = zeros(Int, Lτo2)

        # initialize vector of vector to contain coefficients
        coefs = [E[] for _ in 1:Lτo2]

        # initialize symmetric checkerboard propagator
        B̄ = SymChkbrdPropagator(vec(mean(expnΔτV, dims=1)), Γ)

        # initialize preconditioner
        Pkpm = SymKPMPreconditioner(false, rbuf, n, 2*a1, a2, B̄, U, ϕs, bounds, order, coefs, buf, tmp, α_lanczos, β_lanczos, tmp_lanczos, v, v′)

    else

        # initialize order of KPM expansion for each frequency
        order = zeros(Int, Lτ)

        # initialize vector of vector to contain coefficients
        coefs = [Complex{E}[] for _ in 1:Lτ]

        # initialize asymmetric checkerboard propagator
        B̄ = AsymChkbrdPropagator(vec(mean(expnΔτV, dims=1)), Γ)

        # initialize preconditioner
        Pkpm = AsymKPMPreconditioner(false, rbuf, n, a1, a2, B̄, U, ϕs, bounds, order, coefs, buf, tmp, α_lanczos, β_lanczos, tmp_lanczos, v, v′)
    end

    # update KPM preconditioner
    update_preconditioner!(Pkpm, fermion_det_matrix, rng)

    return Pkpm
end


# evaluate u′ = P⁻¹⋅u, where P is a SymKPMPreconditioner and u and u′ are complex vectors
function ldiv!(
    u′::AbstractVecOrMat{Complex{T}},
    Pkpm::SymKPMPreconditioner,
    u::AbstractVecOrMat{Complex{T}}
) where {T<:AbstractFloat}

    (; v, v′, B̄, U, bounds, tmp, order) = Pkpm
    (; Lτ, N) = U

    # reshaped in case vectors as inputs
    u  = reshaped(u, Lτ, N)
    u′ = reshaped(u′, Lτ, N)

    # get half the frequencies
    Lτo2 = cld(Lτ, 2)

    # check if preconditioner is active
    if Pkpm.active

        # transform τ → ωₙ
        mul!(v, U, u)

        # v′[r,ω] = v[ω,r]
        transpose!(v′, v)

        # iterate over frequencies
        for n in 1:Lτ

            # get relevant vector
            vₙ = @view v′[:,n]

            # get coefficients
            n′ = n > Lτo2 ? Lτ-n+1 : n
            coefs = Pkpm.coefs[n′]

            # if expansion order is greater than 1
            if order[n′] > 1

                # evaluate (M̃ₙ†⋅M̃ₙ)⁻¹⋅vₙ = fₙ(B̄)⋅vₙ
                kpm_lmul!(B̄, coefs, vₙ, bounds, tmp)
            else

                # apply single order expansion
                @. vₙ = coefs * vₙ
            end
        end

        # v[ω,r] = v′[r,ω]
        transpose!(u′, v′)

        # transform ωₙ → τ
        ldiv!(U, u′)
    else
    
        # copy u to u′
        copyto!(u′, u)
    end

    return nothing
end

# evaluate u′ = P⁻¹⋅u, where P is an AsymKPMPreconditioner and u and u′ are complex vectors
function ldiv!(
    u′::AbstractVecOrMat{Complex{T}},
    Pkpm::AsymKPMPreconditioner,
    u::AbstractVecOrMat{Complex{T}}
) where {T<:AbstractFloat}

    (; v, v′, B̄, U, bounds, tmp, order) = Pkpm
    (; Lτ, N) = U

    # evaluates y = B̄†⋅x
    B̄adj! = (y, x) -> mul_B̄adj!(y, B̄, x)

    # reshaped in case vectors as inputs
    u  = reshaped(u, Lτ, N)
    u′ = reshaped(u′, Lτ, N)

    # get half the frequencies
    Lτo2 = cld(Lτ, 2)

    # check if preconditioner is active
    if Pkpm.active

        # transform τ → ωₙ
        mul!(v, U, u)

        # v′[r,ω] = v[ω,r]
        transpose!(v′, v)

        # iterate over frequencies
        for n in 1:Lτ

            # get relevant vector
            vₙ = @view v′[:,n]

            # if expansion order is greater than 1
            if order[n] > 1

                # get coefficients
                coefs_conj = Pkpm.coefs[Lτ-n+1]
                coefs = Pkpm.coefs[n]

                # evaluate M̃ₙ⁻†⋅vₙ = gₙ(B̄)†⋅vₙ, a polynomial in B̄† with conjugated coefficients
                kpm_lmul!(B̄adj!, coefs_conj, vₙ, bounds, tmp)

                # evaluate M̃ₙ⁻¹⋅(M̃ₙ⁻†⋅vₙ) = (M̃ₙ†⋅M̃ₙ)⁻¹⋅vₙ, with M̃ₙ⁻¹ = gₙ(B̄)
                kpm_lmul!(B̄, coefs, vₙ, bounds, tmp)
            else

                # apply single order expansion, (M̃ₙ†⋅M̃ₙ)⁻¹ ≈ |c₁|²
                coefs = Pkpm.coefs[n]
                @. vₙ = abs2(coefs[1]) * vₙ
            end
        end

        # v[ω,r] = v′[r,ω]
        transpose!(u′, v′)

        # transform ωₙ → τ
        ldiv!(U, u′)
    else
    
        # copy u to u′
        copyto!(u′, u)
    end

    return nothing
end


# update KPM preconditioner to reflect fermion determinant matrix
function update_preconditioner!(
    Pkpm::KPMPreconditioner{T,E},
    fermion_det_matrix::FermionDetMatrix,
    rng::AbstractRNG
) where {T<:Number, E<:AbstractFloat}

    (; B̄, rbuf) = Pkpm

    # update B̄ propagator matrix
    update_B̄!(B̄, fermion_det_matrix)

    # initialize new eigenvalue bounds to zero
    ϵ_min_new, ϵ_max_new = zero(E), zero(E)

    # attempt to calculate eigenvalue bounds
    try

        # calculate eigenvalue bounds
        ϵ_min_new, ϵ_max_new = calculate_bounds!(Pkpm, rng)

        # adjust eigenvalue bounds using buffer
        ϵ_min_new = (1-rbuf)*ϵ_min_new
        ϵ_max_new = (1+rbuf)*ϵ_max_new

        # activate the preconditioner
        Pkpm.active = true

    # if failed to calculate eigenvalue bounds
    catch e

        # warn that the KPM preconditioner has been disabled because of failure to calculate eigenvalue bounds
        @warn "Preconditioner disabled due to failure to evaluate eigenvalue bounds with Lanczos." exception=(e, catch_backtrace())

        # deactivate the preconditioner
        Pkpm.active = false
    end

    # check if valid eigenvalue bounds were found, the eigenvalues of B̄ being positive
    valid_bounds = isfinite(ϵ_min_new) && isfinite(ϵ_max_new) && (0 < ϵ_min_new < ϵ_max_new)
    if Pkpm.active && !valid_bounds
        @warn "Preconditioner disabled due to invalid eigenvalue bounds (ϵ_min, ϵ_max) = ($ϵ_min_new, $ϵ_max_new) for B̄." maxlog=1
    end
    if valid_bounds && Pkpm.active

        # activate the preconditioner
        Pkpm.active = true

        # get current bounds
        ϵ_min, ϵ_max = Pkpm.bounds

        # check if current bounds are no longer accurate to within the buffer tolerance
        if (abs((ϵ_min_new-ϵ_min)/ϵ_min) > rbuf/2) || (abs((ϵ_max_new-ϵ_max)/ϵ_max) > rbuf/2)

            # update bounds
            Pkpm.bounds = (ϵ_min_new, ϵ_max_new)

            # update KPM expansion order and coefficients
            update_kpm_expansions!(Pkpm)
        end
    else

        # deactivate the preconditioner
        Pkpm.active = false
    end

    return nothing
end

# default update! preconditioner method does nothing
update_preconditioner!(P, ignore...) = nothing


# update B̄ propagator matrix
function update_B̄!(B̄::SymChkbrdPropagator, fermion_det_matrix::SymFermionDetMatrix)

    # average over imaginary-time slices, using transpose rather than ' to avoid conjugating sinhΔτt
    mean!(B̄.expmΔτV, transpose(fermion_det_matrix.expnΔτV))
    mean!(B̄.expmΔτKo2.coshΔτt, transpose(fermion_det_matrix.coshΔτt))
    mean!(B̄.expmΔτKo2.sinhΔτt, transpose(fermion_det_matrix.sinhΔτt))

    return nothing
end

# update B̄ propagator matrix
function update_B̄!(B̄::AsymChkbrdPropagator, fermion_det_matrix::AsymFermionDetMatrix)

    # average over imaginary-time slices, using transpose rather than ' to avoid conjugating sinhΔτt
    mean!(B̄.expmΔτV, transpose(fermion_det_matrix.expnΔτV))
    mean!(B̄.expmΔτK.coshΔτt, transpose(fermion_det_matrix.coshΔτt))
    mean!(B̄.expmΔτK.sinhΔτt, transpose(fermion_det_matrix.sinhΔτt))

    return nothing
end


# estimate bounds on the eigenvalues of B̄ using Lanczos
function calculate_bounds!(
    Pkpm::SymKPMPreconditioner,
    rng::AbstractRNG
)

    (; B̄, α_lanczos, β_lanczos, tmp_lanczos) = Pkpm

    v = @view tmp_lanczos[:,6]
    tmp = @view tmp_lanczos[:,1:5]
    randn!(rng, v)
    symtridiag = lanczos!(α_lanczos, β_lanczos, v, B̄, tmp = tmp, rng = rng)
    ϵ_min, ϵ_max = eigmin(symtridiag), eigmax(symtridiag)

    return ϵ_min, ϵ_max
end

# estimate bounds on the singular values of B̄ using Lanczos applied to B̄†⋅B̄
function calculate_bounds!(
    Pkpm::AsymKPMPreconditioner,
    rng::AbstractRNG
)

    (; B̄, α_lanczos, β_lanczos, tmp_lanczos) = Pkpm

    v = @view tmp_lanczos[:,6]
    tmp = @view tmp_lanczos[:,1:5]
    randn!(rng, v)
    f! = (x, y) -> mul_B̄adjB̄!(x, B̄, y)
    symtridiag = lanczos!(α_lanczos, β_lanczos, v, f!, tmp = tmp, rng = rng)
    ϵ_min, ϵ_max = sqrt(eigmin(symtridiag)), sqrt(eigmax(symtridiag))

    return ϵ_min, ϵ_max
end

# evaluate y = B̄†⋅x = exp(-Δτ⋅K)†⋅exp(-Δτ⋅V)⋅x
function mul_B̄adj!(
    y::AbstractVector,
    B̄::AsymChkbrdPropagator,
    x::AbstractVector
)

    (; expmΔτV, expmΔτK) = B̄
    # y = exp(-Δτ⋅V)⋅x
    @. y = expmΔτV * x
    # y = exp(-Δτ⋅K)†⋅exp(-Δτ⋅V)⋅x
    lmul!(adjoint(expmΔτK), y)

    return nothing
end

# evaluate y = B̄†⋅B̄⋅x
function mul_B̄adjB̄!(
    y::AbstractVector,
    B̄::AsymChkbrdPropagator,
    x::AbstractVector
)

    (; expmΔτV, expmΔτK) = B̄
    # y = exp(-Δτ⋅K)⋅x
    mul!(y, expmΔτK, x)
    # y = exp(-2⋅Δτ⋅V)⋅exp(-Δτ⋅K)⋅x
    @. y = abs2(expmΔτV) * y
    # y = exp(-Δτ⋅K)†⋅exp(-2⋅Δτ⋅V)⋅exp(-Δτ⋅K)⋅x
    #   = [exp(-Δτ⋅V)⋅exp(-Δτ⋅K)]†⋅[exp(-Δτ⋅V)⋅exp(-Δτ⋅K)]⋅x
    #   = B̄†⋅B̄⋅x
    lmul!(adjoint(expmΔτK), y)

    return nothing
end

# update KPM expansion order and coefficients
function update_kpm_expansions!(
    Pkpm::KPMPreconditioner
)

    # update KPM expansion order
    update_kpm_expansion_order!(Pkpm)

    # update KPM expansion coefficients
    update_kpm_expansion_coefs!(Pkpm)

    return nothing
end

# update KPM expansion order
function update_kpm_expansion_order!(
    Pkpm::KPMPreconditioner
)

    (; a1, a2, bounds, ϕs, order, coefs, buf) = Pkpm

    # get eigenvalue bounds
    (ϵ_min, ϵ_max) = bounds

    # iterate over frequencies
    for l in eachindex(coefs)

        # calculate new expansion order, using that frequencies ϕ and 2π-ϕ are complex conjugates
        ϕ = ϕs[l]
        ϕ = ϕ > π ? 2π - ϕ : ϕ
        n = max(1, floor(Int, (ϵ_max - ϵ_min)*(a1/ϕ + a2)))

        # check if expansion order changed
        if n ≠ order[l]

            # record new expansion order
            order[l] = n

            # resize the vector of expansion coefficients
            resize!(coefs[l], n)
        end
    end

    # resize the buffer
    n_max = maximum(order)
    if length(buf) ≠ 2*n_max
        resize!(buf, 2*n_max)
    end

    return nothing
end

# update KPM expansion coefficients of fₙ(b) for each frequency, where only the first
# half of the frequencies are stored as fₙ is unchanged under ϕₙ → 2π-ϕₙ
function update_kpm_expansion_coefs!(
    Pkpm::SymKPMPreconditioner
)

    (; bounds, ϕs, order, coefs, buf) = Pkpm
    Lτ = length(ϕs)
    Lτo2 = cld(Lτ, 2)

    # iterate over frequencies
    for l in 1:Lτo2

        # get order of expansion
        n = order[l]

        # get appropriately sized buffer
        buf_2n = @view buf[1:2n]

        # calculate the expansion coefficients, which are real
        kpm_coefs!(coefs[l], b -> f_B̄_sym(b, ϕs[l]), bounds, buf_2n)
    end

    return nothing
end

# update KPM expansion coefficients of gₙ(b) for each frequency
function update_kpm_expansion_coefs!(
    Pkpm::AsymKPMPreconditioner
)

    (; bounds, ϕs, order, coefs, buf) = Pkpm
    Lτ = length(ϕs)
    Lτo2 = cld(Lτ, 2)

    # iterate over frequencies
    for l in 1:Lτo2

        # get order of expansion
        n = order[l]

        # get appropriately sized buffer
        buf_2n = @view buf[1:2n]

        # array to contain real or imaginary computed coefficients
        coefs_n = @view buf[1:n]

        # get relevant phase factor
        ϕ = ϕs[l]

        # calculate the real part of expansion coefficients
        kpm_coefs!(coefs_n, b -> real(f_B̄_asym(b , ϕ)), bounds, buf_2n)
        @. coefs[l] = coefs_n

        # calculate the imaginary part of expansion coefficients
        kpm_coefs!(coefs_n, b -> imag(f_B̄_asym(b , ϕ)), bounds, buf_2n)
        @. coefs[l] += 1im * coefs_n

        # gₙ(b) for ϕₙ → 2π-ϕₙ is the complex conjugate, as b is real
        @. coefs[Lτ-l+1] = conj(coefs[l])
    end

    return nothing
end


# fₙ(b) = 1/|1 - exp(-i⋅ϕ)⋅b|² for real b, the function of B̄ giving (M̃ₙ†⋅M̃ₙ)⁻¹
# for symmetric propagator matrices
f_B̄_sym(b, ϕ) = inv(abs2(b) - 2*b*cos(ϕ) + 1)

# gₙ(b) = 1/(1 - exp(-i⋅ϕ)⋅b), the function of B̄ giving M̃ₙ⁻¹
# for asymmetric propagator matrices
f_B̄_asym(b, ϕ) = inv(1.0 - exp(-im*ϕ) * b)