@doc raw"""
    GreensEstimator{
        T<:AbstractFloat, D, Dp1, Dp3,
        Gfft<:AbstractFFTs.Plan, Gifft<:AbstractFFTs.Plan,
        Cfft<:AbstractFFTs.Plan, Cifft<:AbstractFFTs.Plan,
    }

This type is used to compute stochastic estimates of the Green's function ``G = M^{-1}``, and of the products
of two Green's functions that appear in the Wick contractions of correlation functions.
With ``N_{rv}`` random vectors ``R_n`` whose elements have unit modulus and uniformly distributed random phases,
so that ``\langle R_n R_n^\dagger \rangle = I``, the Green's function is estimated as
```math
G \approx \frac{1}{N_{rv}} \sum_{n=1}^{N_{rv}} \left(M^{-1} R_n\right) R_n^\dagger,
```
where each ``M^{-1} R_n`` is evaluated by solving ``[M^\dagger M] x = M^\dagger R_n`` with the conjugate gradient method.
A product of two Green's functions is estimated by averaging over the ``N_{rv}(N_{rv}-1)/2`` pairs of distinct
random vectors, as using the same random vector for both factors would bias the estimate. Averages over
translation symmetry in space and imaginary time are evaluated using FFTs.
"""
struct GreensEstimator{
    T<:AbstractFloat, D, Dp1, Dp3,
    Gfft<:AbstractFFTs.Plan, Gifft<:AbstractFFTs.Plan,
    Cfft<:AbstractFFTs.Plan, Cifft<:AbstractFFTs.Plan,
}

    Nrv::Int
    V::Int
    Lτ::Int
    N::Int
    n::Int
    L::NTuple{D, Int}
    tmp::Array{Complex{T}, Dp1}
    CΔ0::Array{Complex{T}, Dp1}
    Rt::Array{Complex{T}, Dp3}
    GR::Array{Complex{T}, Dp3}
    MtR::Vector{Complex{T}}
    A::Array{Complex{T}, 1}
    B::Array{Complex{T}, 1}
    gfft!::Gfft
    gifft!::Gifft
    cfft!::Cfft
    cifft!::Cifft
end

@doc raw"""
    GreensEstimator(
        # Arguments
        fermion_det_matrix::FermionDetMatrix{T,E},
        model_geometry::ModelGeometry{D,E};
        # Keyword Arguments
        Nrv::Int = 10,
        preconditioner = I,
        rng::AbstractRNG = Random.default_rng(),
        maxiter::Int = fermion_det_matrix.cgs.maxiter,
        tol::E = fermion_det_matrix.cgs.tol
    ) where {D, T<:Number, E<:AbstractFloat}

Initialize an instance of the type [`GreensEstimator`](@ref), and compute the estimate for the current fermion determinant matrix.

# Arguments

- `fermion_det_matrix::FermionDetMatrix{T,E}`: Fermion determinant matrix.
- `model_geometry::ModelGeometry{D,E}`: Defines model geometry.

# Keyword Arguments

- `Nrv::Int = 10`: Number of random vectors used to estimate the Green's function, which must be at least 2. The cost of the solves grows linearly with `Nrv`.
- `preconditioner = I`: Preconditioner used to solve linear system.
- `rng = Random.default_rng()`: Random number generator.
- `maxiter::Int = fermion_det_matrix.cgs.maxiter`: Maximum number of iterations for linear solver.
- `tol::E = fermion_det_matrix.cgs.tol`: Tolerance for linear solver.

# Throws

- `ArgumentError` if `Nrv < 2`.
"""
function GreensEstimator(
    # Arguments
    fermion_det_matrix::FermionDetMatrix{T,E},
    model_geometry::ModelGeometry{D,E};
    # Keyword Arguments
    Nrv::Int = 10,
    preconditioner = I,
    rng::AbstractRNG = Random.default_rng(),
    maxiter::Int = fermion_det_matrix.cgs.maxiter,
    tol::E = fermion_det_matrix.cgs.tol
) where {D, T<:Number, E<:AbstractFloat}

    # each pair contraction averages over pairs of distinct random vectors
    if Nrv < 2
        throw(ArgumentError("At least two random vectors are required, got Nrv = $Nrv."))
    end

    (; unit_cell, lattice) = model_geometry
    # number of orbitals per unit cell
    n = unit_cell.n
    # dimensions of lattice unit cells
    L = tuple(lattice.L...)
    # number of unit cells
    N = lattice.N
    # dimension of fermion determinant matrix
    V = size(fermion_det_matrix, 1)
    # length of imaginary-time axis
    Lτ = V ÷ (n * N)

    # allocate for Green's function estimator
    Rt = zeros(Complex{E}, Lτ, n, L..., Nrv)
    GR = zeros(Complex{E}, Lτ, n, L..., Nrv)
    MtR = zeros(Complex{E}, V)
    tmp = zeros(Complex{E}, L..., Lτ+1)
    CΔ0 = zeros(Complex{E}, Lτ+1, L...)
    A = zeros(Complex{E}, 2*N*Lτ)
    B = zeros(Complex{E}, 2*N*Lτ)
    A′ = reshape(A, 2*Lτ, L...)
    A″ = reshape(view(A, 1:N*Lτ), Lτ, L...)
    gfft! = plan_fft!(A′, flags=FFTW.PATIENT)
    gifft! = plan_ifft!(A′, flags=FFTW.PATIENT)
    cfft! = plan_fft!(A″, flags=FFTW.PATIENT)
    cifft! = plan_ifft!(A″, flags=FFTW.PATIENT)

    # initialize Green's function estimator
    Dp1 = D+1
    Dp3 = D+3
    Gfft = typeof(gfft!)
    Gifft = typeof(gifft!)
    Cfft = typeof(cfft!)
    Cifft = typeof(cifft!)
    greens_estimator = GreensEstimator{E,D,Dp1,Dp3,Gfft,Gifft,Cfft,Cifft}(Nrv, V, Lτ, N, n, L, tmp, CΔ0, Rt, GR, MtR, A, B, gfft!, gifft!, cfft!, cifft!)

    # update Green's function estimator to reflect current fermion determinant matrix
    update_greens_estimator!(
        greens_estimator, fermion_det_matrix,
        preconditioner = preconditioner,
        rng = rng,
        maxiter = maxiter,
        tol = tol
    )

    return greens_estimator
end


# update the Green's function estimator to reflect the current fermion determinant matrix,
# returning the average number of conjugate gradient iterations per random vector
function update_greens_estimator!(
    greens_estimator::GreensEstimator{E},
    fermion_det_matrix::FermionDetMatrix{T,E};
    preconditioner = I,
    rng = Random.default_rng(),
    maxiter::Int,
    tol::E
) where {T<:Number, E<:AbstractFloat}

    (; Nrv, V, MtR) = greens_estimator

    # get appropriately shaped views into arrays
    R = reshape(greens_estimator.Rt, V, Nrv)
    GR = reshape(greens_estimator.GR, V, Nrv)
    
    # initialize R using complex numbers with unit amplitude with random phase
    randn!(rng, R)
    @. R = R / abs(R)

    # update the preconditioner once, as M is the same for every random vector
    update_preconditioner!(preconditioner, fermion_det_matrix, rng)

    # start each solve from x = 0, as the G⋅R from the previous update was for different
    # random vectors and is a worse initial guess than zero
    fill!(GR, 0)

    # iterate over random vectors
    avg_iters = 0.0
    for n in axes(R, 2)
        R′ = @view R[:, n]
        GR′ = @view GR[:, n]
        # calculate Mᵀ⋅R
        mul_Mt!(MtR, fermion_det_matrix, R′)
        # solve [Mᵀ⋅M]⋅x = Mᵀ⋅R, so that x = M⁻¹⋅R = G⋅R, with the preconditioner already updated above
        iters, ϵ = ldiv!(
            GR′, fermion_det_matrix, MtR,
            preconditioner = preconditioner,
            rng = rng,
            maxiter = maxiter,
            tol = tol,
            update_preconditioner = false
        )
        avg_iters += iters
    end
    avg_iters /= Nrv

    # calculate conjugated random variables, Rt = conj(R)
    @. greens_estimator.Rt = conj(greens_estimator.Rt)

    return avg_iters
end


# measure Green's function G(Δ,0)
function measure_GΔ0!(
    correlation::AbstractArray{Complex{T}},
    greens_estimator::GreensEstimator{T},
    orbitals::NTuple{2, Int},
) where {T<:AbstractFloat}

    (; GR, Rt, gfft!, gifft!, Lτ, L, V) = greens_estimator
    A = reshape(greens_estimator.A, 2Lτ, L...)
    B = reshape(greens_estimator.B, 2Lτ, L...)
    GΔ0 = greens_estimator.CΔ0

    # get the number of random vectors
    Nrv = size(Rt, ndims(Rt))

    # get orbital species
    a, b = orbitals

    # initialize Green's function to zero
    fill!(GΔ0, 0)

    # Get views for appropriate orbitals
    GR_a = selectdim(GR, 2, a)
    Rt_b = selectdim(Rt, 2, b)

    # iterate over all random vectors
    for i in 1:Nrv

        # approximate Green's function
        GR_a_i = selectdim(GR_a, ndims(GR_a), i)
        Rt_b_i = selectdim(Rt_b, ndims(Rt_b), i)

        # copy matrices aperiodically
        _aperiodic_copyto!(A, GR_a_i)
        _aperiodic_copyto!(B, Rt_b_i)

        # estimate Green's function
        _translational_average!(GΔ0, A, B, gfft!, gifft!)
    end

    # normalize Green's function
    @. GΔ0 = GΔ0 / Nrv

    # apply aperiodic boundary condition G(r,β) = δ(r) - G(r,0)
    # given that currently G(r,β) = G(r,0) instead.
    Gβ0 = selectdim(GΔ0, 1, Lτ+1)
    @. Gβ0 = -Gβ0
    if a == b
        Gβ0[1] += 1
    end

    # add contraction to correlation
    add_contraction_to_correlation!(correlation, GΔ0, 1.0)

    return nothing
end

# measure the equal-time Green's function G(Δ,Δ) = (1/N) ∑ᵢ G(a,i+r,τ|b,i,τ) for all Δ = (r,τ), using the convention
# G(τ|τ) = ⟨c⋅cᵀ⟩. As the estimate is averaged over imaginary time, it is the same for every τ, and is the τ = 0 value
# of G(Δ,0).
function measure_GΔΔ!(
    correlation::AbstractArray{Complex{T}},
    greens_estimator::GreensEstimator{T},
    orbitals::NTuple{2, Int},
) where {T<:AbstractFloat}

    # add G(Δ,0) to the correlation, which leaves G(Δ,0) in the buffer CΔ0 with the layout (Lτ+1, L...)
    measure_GΔ0!(correlation, greens_estimator, orbitals)
    GΔ0 = greens_estimator.CΔ0

    # replace G(r,τ|0) by its τ = 0 value G(r,0|0) for every τ > 0
    Dp1 = ndims(correlation)
    G00 = selectdim(GΔ0, 1, 1)
    for l in 2:size(correlation, Dp1)
        Cl = selectdim(correlation, Dp1, l)
        Gl0 = selectdim(GΔ0, 1, l)
        @. Cl += G00 - Gl0
    end

    return nothing
end


# measure G(Δ,0)⋅G(Δ,0) = (1/N) sum_i G(a,i+r+r₁,τ|b,i+r₂,0)⋅G(c,i+r+r₃,τ|d,i+r₄,0)
#                       = (1/N) sum_i ⟨a(i+r+r₁,τ)⋅bᵀ(i+r₂,0)⟩⋅⟨c(i+r+r₃,τ)⋅dᵀ(i+r₄,0)⟩
# for all Δ, where Δ = (r, τ) are displacements in space-time. The letters (a,b,c,d) denote
# the orbital species, and (r₁,r₂,r₃,r₄) are static displacements in unit cells.
# The sum over i runs over all N unit cells and averages over translation symmetry.
function measure_GΔ0_GΔ0!(
    correlation::AbstractArray{Complex{T},Dp1},
    greens_estimator::GreensEstimator{T},
    orbitals::NTuple{4, Int},
    r1::Union{NTuple{D, Int}, SVector{D, Int}},
    r2::Union{NTuple{D, Int}, SVector{D, Int}},
    r3::Union{NTuple{D, Int}, SVector{D, Int}},
    r4::Union{NTuple{D, Int}, SVector{D, Int}},
    coef,
    tΔ::Union{Nothing, AbstractArray{E, Dp1}} = nothing,
    t0::Union{Nothing, AbstractArray{E, Dp1}} = nothing,
    conj_tΔ::Bool = false,
    conj_t0::Bool = false
) where {D, Dp1, T<:AbstractFloat, E<:Number}

    (; cfft!, cifft!, GR, Rt, N, Lτ, L) = greens_estimator
    Gl = reshape(view(greens_estimator.A, 1:N*Lτ), Lτ, L...) 
    Gr = reshape(view(greens_estimator.B, 1:N*Lτ), Lτ, L...) 

    # get orbital species
    a, b, c, d = orbitals

    # get views based on appropriate orbitals species
    GR_a = selectdim(GR, 2, a)
    Rt_b = selectdim(Rt, 2, b)
    GR_c = selectdim(GR, 2, c)
    Rt_d = selectdim(Rt, 2, d)

    # get shifted views based on static displacements
    GR_a_r1 = ShiftedArrays.circshift(GR_a, (0, (-r for r in r1)..., 0))
    Rt_b_r2 = ShiftedArrays.circshift(Rt_b, (0, (-r for r in r2)..., 0))
    GR_c_r3 = ShiftedArrays.circshift(GR_c, (0, (-r for r in r3)..., 0))
    Rt_d_r4 = ShiftedArrays.circshift(Rt_d, (0, (-r for r in r4)..., 0))

    # get array to represent G(Δ,0)⋅G(Δ,0)
    GΔ0_GΔ0 = greens_estimator.CΔ0
    fill!(GΔ0_GΔ0, 0)

    # get number of random vectors
    Nrv = size(Rt, ndims(Rt))

    # get number of pairs of random vectors
    Npairs = binomial(Nrv, 2)

    # iterate over all pairs of random vectors
    for n in 1:(Nrv-1)
        for m in (n+1):Nrv

            # get views for appropriate random vectors
            GR_a_r1_n = selectdim(GR_a_r1, ndims(GR_a_r1), n)
            Rt_b_r2_n = selectdim(Rt_b_r2, ndims(Rt_b_r2), n)
            GR_c_r3_m = selectdim(GR_c_r3, ndims(GR_c_r3), m)
            Rt_d_r4_m = selectdim(Rt_d_r4, ndims(Rt_d_r4), m)

            # estimate G(Δ,0)⋅G(Δ,0) ≈ (GR_a_r1 ⊙ GR_c_r3) ⋆ (Rt_b_r2 ⊙ Rt_d_r4)
            _measure_CΔ0!(
                GΔ0_GΔ0, Gl, Gr,
                GR_a_r1_n, GR_c_r3_m, Rt_b_r2_n, Rt_d_r4_m,
                cfft!, cifft!,
                tΔ, t0, conj_tΔ, conj_t0
            )
        end
    end

    # normalize
    @. GΔ0_GΔ0 /= Npairs

    # Account For Boundary Terms At τ = β

    # The sums below run over the unit cells i of the translation average, the
    # same index as the bulk term above, so that the weights are tΔ[i+r] and t0[i].

    # G(Δ,0)⋅G(Δ,0) += -δ(a,b)⋅δ(r,r2-r1)⋅G(c,i+r+r3|d,i+r4)
    #               += -δ(a,b)⋅δ(r,r2-r1)⋅GR(c,i+r+r3)⋅R(d,i+r4)
    if a == b
        # iterate over all random vectors
        for nrv in 1:Nrv
            # get views based on random vector, GR(c,i+r3) and R(d,i+r4)
            GR_c_r3_nrv = selectdim(GR_c_r3, ndims(GR_c_r3), nrv)
            Rt_d_r4_nrv = selectdim(Rt_d_r4, ndims(Rt_d_r4), nrv)
            # construct GR(c,i+r+r3), with r = r2-r1
            GR_c_r3_nrv_r = ShiftedArrays.circshift(GR_c_r3_nrv, (0, (r1[n]-r2[n] for n in 1:D)...))
            if isnothing(tΔ) && isnothing(t0)
                # evaluate G(Δ,0)⋅G(Δ,0) += -δ(a,b)⋅δ(r,r2-r1)⋅GR(c,i+r+r3)⋅R(d,i+r4)
                GΔ0_GΔ0[end, (mod1(1-r1[n]+r2[n], L[n]) for n in 1:D)...] -= sum(
                    GR_c_r3_nrv_r[i] * Rt_d_r4_nrv[i] for i in eachindex(GR_c_r3_nrv_r)
                ) / (Nrv * length(GR_c_r3_nrv_r))
            else
                # construct tΔ[i+r]
                tΔ_r = ShiftedArrays.circshift(tΔ, (0, (r1[n]-r2[n] for n in 1:D)...))
                # evaluate G(Δ,0)⋅G(Δ,0) += -δ(a,b)⋅δ(r,r2-r1)⋅tΔ[i+r]⋅t0[i]⋅GR(c,i+r+r3)⋅R(d,i+r4)
                GΔ0_GΔ0[end, (mod1(1-r1[n]+r2[n], L[n]) for n in 1:D)...] -= sum(
                    bconj(tΔ_r[i], conj_tΔ) * bconj(t0[i], conj_t0) * GR_c_r3_nrv_r[i] * Rt_d_r4_nrv[i] for i in eachindex(GR_c_r3_nrv_r)
                ) / (Nrv * length(GR_c_r3_nrv_r))
            end
        end
    end

    # G(Δ,0)⋅G(Δ,0) += -δ(c,d)⋅δ(r,r4-r3)⋅G(a,i+r+r1|b,i+r2)
    #               += -δ(c,d)⋅δ(r,r4-r3)⋅GR(a,i+r+r1)⋅R(b,i+r2)
    if c == d
        # iterate over all random vectors
        for nrv in 1:Nrv
            # get views based on random vector, GR(a,i+r1) and R(b,i+r2)
            GR_a_r1_nrv = selectdim(GR_a_r1, ndims(GR_a_r1), nrv)
            Rt_b_r2_nrv = selectdim(Rt_b_r2, ndims(Rt_b_r2), nrv)
            # construct GR(a,i+r+r1), with r = r4-r3
            GR_a_r1_nrv_r = ShiftedArrays.circshift(GR_a_r1_nrv, (0, (r3[n]-r4[n] for n in 1:D)...))
            if isnothing(tΔ) && isnothing(t0)
                # evaluate G(Δ,0)⋅G(Δ,0) += -δ(c,d)⋅δ(r,r4-r3)⋅GR(a,i+r+r1)⋅R(b,i+r2)
                GΔ0_GΔ0[end, (mod1(1-r3[n]+r4[n], L[n]) for n in 1:D)...] -= sum(
                    GR_a_r1_nrv_r[i] * Rt_b_r2_nrv[i] for i in eachindex(GR_a_r1_nrv_r)
                ) / (Nrv * length(GR_a_r1_nrv_r))
            else
                # construct tΔ[i+r]
                tΔ_r = ShiftedArrays.circshift(tΔ, (0, (r3[n]-r4[n] for n in 1:D)...))
                # evaluate G(Δ,0)⋅G(Δ,0) += -δ(c,d)⋅δ(r,r4-r3)⋅tΔ[i+r]⋅t0[i]⋅GR(a,i+r+r1)⋅R(b,i+r2)
                GΔ0_GΔ0[end, (mod1(1-r3[n]+r4[n], L[n]) for n in 1:D)...] -= sum(
                    bconj(tΔ_r[i], conj_tΔ) * bconj(t0[i], conj_t0) * GR_a_r1_nrv_r[i] * Rt_b_r2_nrv[i] for i in eachindex(GR_a_r1_nrv_r)
                ) / (Nrv * length(GR_a_r1_nrv_r))
            end
        end
    end

    # G(Δ,0)⋅G(Δ,0) += δ(a,b)⋅δ(c,d)⋅δ(r,r2-r1)⋅δ(r,r4-r3)
    if (
        (a == b)
        && (c == d)
        && all(mod(r2[n]-r1[n],L[n]) == mod(r4[n]-r3[n], L[n]) for n in 1:D)
    )
        if isnothing(tΔ) && isnothing(t0)
            # evaluate G(Δ,0)⋅G(Δ,0) += δ(a,b)⋅δ(c,d)⋅δ(r,r2-r1)⋅δ(r,r4-r3)
            GΔ0_GΔ0[end, (mod1(1+r2[n]-r1[n], L[n]) for n in 1:D)...] += 1
        else
            # construct tΔ[i+r], with r = r2-r1
            tΔ_r = ShiftedArrays.circshift(tΔ, (0, (r1[n]-r2[n] for n in 1:D)...))
            # evaluate G(Δ,0)⋅G(Δ,0) += δ(a,b)⋅δ(c,d)⋅δ(r,r2-r1)⋅δ(r,r4-r3)⋅tΔ[i+r]⋅t0[i]
            GΔ0_GΔ0[end, (mod1(1+r2[n]-r1[n], L[n]) for n in 1:D)...] += sum(
                bconj(tΔ_r[i], conj_tΔ) * bconj(t0[i], conj_t0) for i in eachindex(tΔ_r)
            ) / length(tΔ_r)
        end
    end

    # add contraction to correlation
    add_contraction_to_correlation!(correlation, GΔ0_GΔ0, coef)

    return nothing
end


# measure G(Δ,Δ)⋅G(0,0) = (1/N) sum_i G(a,i+r+r₁,τ|b,i+r+r₂,τ)⋅G(c,i+r₃,0|d,i+r₄,0)
#                       = (1/N) sum_i ⟨a(i+r+r₁,τ)⋅bᵀ(i+r+r₂,τ)⟩⋅⟨c(i+r₃,0)⋅dᵀ(i+r₄,0)⟩
# for all Δ, where Δ = (r, τ) are displacements in space-time. The letters (a,b,c,d) denote
# the orbital species, and (r₁,r₂,r₃,r₄) are static displacements in unit cells.
# The sum over i runs over all N unit cells and averages over translation symmetry.
function measure_GΔΔ_G00!(
    correlation::AbstractArray{Complex{T}, Dp1},
    greens_estimator::GreensEstimator{T},
    orbitals::NTuple{4, Int},
    r1::Union{NTuple{D, Int}, SVector{D, Int}},
    r2::Union{NTuple{D, Int}, SVector{D, Int}},
    r3::Union{NTuple{D, Int}, SVector{D, Int}},
    r4::Union{NTuple{D, Int}, SVector{D, Int}},
    coef,
    tΔ::Union{Nothing,AbstractArray{E, Dp1}} = nothing,
    t0::Union{Nothing,AbstractArray{E, Dp1}} = nothing,
    conj_tΔ::Bool = false,
    conj_t0::Bool = false
) where {D, Dp1, T<:AbstractFloat, E<:Number}

    (; cfft!, cifft!, GR, Rt, N, Lτ, L) = greens_estimator
    Gl = reshape(view(greens_estimator.A, 1:N*Lτ), Lτ, L...) 
    Gr = reshape(view(greens_estimator.B, 1:N*Lτ), Lτ, L...) 

    # get orbital species
    a, b, c, d = orbitals

    # get views based on appropriate orbitals species
    GR_a = selectdim(GR, 2, a)
    Rt_b = selectdim(Rt, 2, b)
    GR_c = selectdim(GR, 2, c)
    Rt_d = selectdim(Rt, 2, d)

    # get shifted views based on static displacements
    GR_a_r1 = ShiftedArrays.circshift(GR_a, (0, (-r for r in r1)..., 0))
    Rt_b_r2 = ShiftedArrays.circshift(Rt_b, (0, (-r for r in r2)..., 0))
    GR_c_r3 = ShiftedArrays.circshift(GR_c, (0, (-r for r in r3)..., 0))
    Rt_d_r4 = ShiftedArrays.circshift(Rt_d, (0, (-r for r in r4)..., 0))

    # get array to represent G(Δ,Δ)⋅G(0,0)
    GΔΔ_G00 = greens_estimator.CΔ0
    fill!(GΔΔ_G00, 0)

    # get number of random vectors
    Nrv = size(Rt, ndims(Rt))

    # get number of pairs of random vectors
    Npairs = binomial(Nrv, 2)

    # Estimate G(Δ,Δ)⋅G(0,0) ≈ (1/Npairs)⋅∑_{n<m} pₙ⋆qₘ, where pₙ = tΔ⋅GR_a_r1⋅Rt_b_r2 for random vector n
    # and qₘ = t0⋅GR_c_r3⋅Rt_d_r4 for random vector m. As the factor at Δ depends only on n and the factor
    # at 0 only on m, the sum over pairs is evaluated with a running sum of transforms,
    #   ∑_{n<m} pₙ⋆qₘ = ifft(∑ₘ [∑_{n<m} fft(pₙ)]⋅ifft(qₘ)),
    # which needs 2⋅Nrv-1 FFTs rather than 3 for each of the Nrv⋅(Nrv-1)/2 pairs. The second halves of the
    # A and B buffers, which the FFT plans do not use, hold the running sum and the accumulated product.
    p̂_sum = reshape(view(greens_estimator.A, (N*Lτ+1):(2*N*Lτ)), Lτ, L...)
    p̂q̌_sum = reshape(view(greens_estimator.B, (N*Lτ+1):(2*N*Lτ)), Lτ, L...)
    fill!(p̂_sum, 0)
    fill!(p̂q̌_sum, 0)

    # iterate over random vectors
    for m in 1:Nrv

        # accumulate ∑_{n<m} fft(pₙ)⋅ifft(qₘ), for which there is no n < m when m = 1
        if m > 1
            GR_c_r3_m = selectdim(GR_c_r3, ndims(GR_c_r3), m)
            Rt_d_r4_m = selectdim(Rt_d_r4, ndims(Rt_d_r4), m)
            _weighted_product!(Gr, GR_c_r3_m, Rt_d_r4_m, t0, conj_t0)
            mul!(Gr, cifft!, Gr)
            @. p̂q̌_sum += p̂_sum * Gr
        end

        # add fft(pₘ) to the running sum, which is not needed again when m = Nrv
        if m < Nrv
            GR_a_r1_m = selectdim(GR_a_r1, ndims(GR_a_r1), m)
            Rt_b_r2_m = selectdim(Rt_b_r2, ndims(Rt_b_r2), m)
            _weighted_product!(Gl, GR_a_r1_m, Rt_b_r2_m, tΔ, conj_tΔ)
            mul!(Gl, cfft!, Gl)
            @. p̂_sum += Gl
        end
    end

    # inverse transform to get ∑_{n<m} pₙ⋆qₘ, and record it for τ ∈ [0,β]
    copyto!(Gl, p̂q̌_sum)
    mul!(Gl, cifft!, Gl)
    _add_periodic_in_τ!(GΔΔ_G00, Gl)

    # normalize
    @. GΔΔ_G00 /= Npairs

    # add contraction to correlation
    add_contraction_to_correlation!(correlation, GΔΔ_G00, coef)

    return nothing
end


# measure G(0,Δ)⋅G(Δ,0) = (1/N) sum_i G(a,i+r₁,0|b,i+r+r₂,τ)⋅G(c,i+r+r₃,τ|d,i+r₄,0)
#                       = (1/N) sum_i -⟨bᵀ(i+r+r₂,τ)⋅a(i+r₁,0)⟩⋅⟨c(i+r+r₃,τ)⋅dᵀ(i+r₄,0)⟩
# for all Δ, where Δ = (r, τ) are displacements in space-time. The letters (a,b,c,d) denote
# the orbital species, and (r₁,r₂,r₃,r₄) are static displacements in unit cells.
# The sum over i runs over all N unit cells and averages over translation symmetry.
function measure_G0Δ_GΔ0!(
    correlation::AbstractArray{Complex{T}, Dp1},
    greens_estimator::GreensEstimator{T},
    orbitals::NTuple{4, Int},
    r1::Union{NTuple{D, Int}, SVector{D, Int}},
    r2::Union{NTuple{D, Int}, SVector{D, Int}},
    r3::Union{NTuple{D, Int}, SVector{D, Int}},
    r4::Union{NTuple{D, Int}, SVector{D, Int}},
    coef,
    tΔ::Union{Nothing,AbstractArray{E, Dp1}} = nothing,
    t0::Union{Nothing,AbstractArray{E, Dp1}} = nothing,
    conj_tΔ::Bool = false,
    conj_t0::Bool = false
) where {D, Dp1, T<:AbstractFloat, E<:Number}

    (; cfft!, cifft!, GR, Rt, N, Lτ, L) = greens_estimator
    Gl = reshape(view(greens_estimator.A, 1:N*Lτ), Lτ, L...) 
    Gr = reshape(view(greens_estimator.B, 1:N*Lτ), Lτ, L...) 

    # get orbital species
    a, b, c, d = orbitals

    # get views based on appropriate orbitals species
    GR_a = selectdim(GR, 2, a)
    Rt_b = selectdim(Rt, 2, b)
    GR_c = selectdim(GR, 2, c)
    Rt_d = selectdim(Rt, 2, d)

    # get shifted views based on static displacements
    GR_a_r1 = ShiftedArrays.circshift(GR_a, (0, (-r for r in r1)..., 0))
    Rt_b_r2 = ShiftedArrays.circshift(Rt_b, (0, (-r for r in r2)..., 0))
    GR_c_r3 = ShiftedArrays.circshift(GR_c, (0, (-r for r in r3)..., 0))
    Rt_d_r4 = ShiftedArrays.circshift(Rt_d, (0, (-r for r in r4)..., 0))

    # get array to represent G(0,Δ)⋅G(Δ,0)
    G0Δ_GΔ0 = greens_estimator.CΔ0
    fill!(G0Δ_GΔ0, 0)

    # get number of random vectors
    Nrv = size(Rt, ndims(Rt))

    # get number of pairs of random vectors
    Npairs = binomial(Nrv, 2)

    # iterate over all pairs of random vectors
    for n in 1:(Nrv-1)
        for m in (n+1):Nrv

            # get views for appropriate random vectors
            GR_a_r1_n = selectdim(GR_a_r1, ndims(GR_a_r1), n)
            Rt_b_r2_n = selectdim(Rt_b_r2, ndims(Rt_b_r2), n)
            GR_c_r3_m = selectdim(GR_c_r3, ndims(GR_c_r3), m)
            Rt_d_r4_m = selectdim(Rt_d_r4, ndims(Rt_d_r4), m)

            # estimate G(0,Δ)⋅G(Δ,0) ≈ (Rt_b_r2 ⊙ GR_c_r3) ⋆ (GR_a_r1 ⊙ Rt_d_r4)
            _measure_CΔ0!(
                G0Δ_GΔ0, Gl, Gr,
                Rt_b_r2_n, GR_c_r3_m, GR_a_r1_n, Rt_d_r4_m,
                cfft!, cifft!,
                tΔ, t0, conj_tΔ, conj_t0
            )
        end
    end

    # normalize
    @. G0Δ_GΔ0 /= Npairs

    # The sums below run over the unit cells i of the translation average, the
    # same index as the bulk term above, so that the weights are tΔ[i+r] and t0[i].

    # Account For Boundary Terms at τ = 0

    # G(0,Δ)⋅G(Δ,0) += -δ(a,b)⋅δ(r,r1-r2)⋅G(c,i+r+r3|d,i+r4)
    #               += -δ(a,b)⋅δ(r,r1-r2)⋅GR(c,i+r+r3)⋅R(d,i+r4)
    if a == b
        # iterate over all random vectors
        for nrv in 1:Nrv
            # get views based on random vector, GR(c,i+r3) and R(d,i+r4)
            GR_c_r3_nrv = selectdim(GR_c_r3, ndims(GR_c_r3), nrv)
            Rt_d_r4_nrv = selectdim(Rt_d_r4, ndims(Rt_d_r4), nrv)
            # construct GR(c,i+r+r3), with r = r1-r2
            GR_c_r3_nrv_r = ShiftedArrays.circshift(GR_c_r3_nrv, (0, (r2[n]-r1[n] for n in 1:D)...))
            if isnothing(tΔ) && isnothing(t0)
                # evaluate G(0,Δ)⋅G(Δ,0) += -δ(a,b)⋅δ(r,r1-r2)⋅GR(c,i+r+r3)⋅R(d,i+r4)
                G0Δ_GΔ0[1, (mod1(1+r1[n]-r2[n], L[n]) for n in 1:D)...] -= sum(
                    GR_c_r3_nrv_r[i] * Rt_d_r4_nrv[i] for i in eachindex(GR_c_r3_nrv_r)
                ) / (Nrv * length(GR_c_r3_nrv_r))
            else
                # construct tΔ[i+r]
                tΔ_r = ShiftedArrays.circshift(tΔ, (0, (r2[n]-r1[n] for n in 1:D)...))
                # evaluate G(0,Δ)⋅G(Δ,0) += -δ(a,b)⋅δ(r,r1-r2)⋅tΔ[i+r]⋅t0[i]⋅GR(c,i+r+r3)⋅R(d,i+r4)
                G0Δ_GΔ0[1, (mod1(1+r1[n]-r2[n], L[n]) for n in 1:D)...] -= sum(
                    bconj(tΔ_r[i], conj_tΔ) * bconj(t0[i], conj_t0) * GR_c_r3_nrv_r[i] * Rt_d_r4_nrv[i] for i in eachindex(GR_c_r3_nrv_r)
                ) / (Nrv * length(GR_c_r3_nrv_r))
            end
        end
    end

    # Account For Boundary Terms At τ = β

    # G(0,Δ)⋅G(Δ,0) += -δ(c,d)⋅δ(r,r4-r3)⋅G(a,i+r1|b,i+r+r2)
    #               += -δ(c,d)⋅δ(r,r4-r3)⋅GR(a,i+r1)⋅R(b,i+r+r2)
    if c == d
        # iterate over all random vectors
        for nrv in 1:Nrv
            # get views based on random vector, GR(a,i+r1) and R(b,i+r2)
            GR_a_r1_nrv = selectdim(GR_a_r1, ndims(GR_a_r1), nrv)
            Rt_b_r2_nrv = selectdim(Rt_b_r2, ndims(Rt_b_r2), nrv)
            # construct R(b,i+r+r2), with r = r4-r3
            Rt_b_r2_nrv_r = ShiftedArrays.circshift(Rt_b_r2_nrv, (0, (r3[n]-r4[n] for n in 1:D)...))
            if isnothing(tΔ) && isnothing(t0)
                # evaluate G(0,Δ)⋅G(Δ,0) += -δ(c,d)⋅δ(r,r4-r3)⋅GR(a,i+r1)⋅R(b,i+r+r2)
                G0Δ_GΔ0[end, (mod1(1+r4[n]-r3[n], L[n]) for n in 1:D)...] -= sum(
                    GR_a_r1_nrv[i] * Rt_b_r2_nrv_r[i] for i in eachindex(Rt_b_r2_nrv_r)
                ) / (Nrv * length(Rt_b_r2_nrv_r))
            else
                # construct tΔ[i+r]
                tΔ_r = ShiftedArrays.circshift(tΔ, (0, (r3[n]-r4[n] for n in 1:D)...))
                # evaluate G(0,Δ)⋅G(Δ,0) += -δ(c,d)⋅δ(r,r4-r3)⋅tΔ[i+r]⋅t0[i]⋅GR(a,i+r1)⋅R(b,i+r+r2)
                G0Δ_GΔ0[end, (mod1(1+r4[n]-r3[n], L[n]) for n in 1:D)...] -= sum(
                    bconj(tΔ_r[i], conj_tΔ) * bconj(t0[i], conj_t0) * GR_a_r1_nrv[i] * Rt_b_r2_nrv_r[i] for i in eachindex(Rt_b_r2_nrv_r)
                ) / (Nrv * length(Rt_b_r2_nrv_r))
            end
        end
    end

    # add contraction to correlation
    add_contraction_to_correlation!(correlation, G0Δ_GΔ0, coef)

    return nothing
end


# add (1/N)∑ᵢ (tΔ⋅AΔ⋅BΔ)[i+r]⋅(t0⋅C0⋅D0)[i] to CΔ0[r] by FFT cross-correlation, using AΔBΔ and C0D0 as buffers
function _measure_CΔ0!(
    CΔ0::AbstractArray{Complex{T}, Dp1},
    AΔBΔ::AbstractArray{Complex{T}, Dp1},
    C0D0::AbstractArray{Complex{T}, Dp1},
    AΔ::AbstractArray{Complex{T}, Dp1},
    BΔ::AbstractArray{Complex{T}, Dp1},
    C0::AbstractArray{Complex{T}, Dp1},
    D0::AbstractArray{Complex{T}, Dp1},
    pfft!::AbstractFFTs.Plan,
    pifft!::AbstractFFTs.Plan,
    tΔ::Union{Nothing,AbstractArray{E, Dp1}} = nothing,
    t0::Union{Nothing,AbstractArray{E, Dp1}} = nothing,
    conj_tΔ::Bool = false,
    conj_t0::Bool = false
) where {Dp1, T<:AbstractFloat, E<:Number}

    # calculate tΔ⋅A[Δ]⋅B[Δ] and t0⋅C[0]⋅D[0]
    _weighted_product!(AΔBΔ, AΔ, BΔ, tΔ, conj_tΔ)
    _weighted_product!(C0D0, C0, D0, t0, conj_t0)

    # estimate C[Δ] = ⟨A[Δ]⋅B[Δ]⋅C[0]⋅D[0]⟩
    _translational_average!(CΔ0, AΔBΔ, C0D0, pfft!, pifft!)

    return nothing
end


# calculate out = t⋅X⋅Y, with t conjugated if conj_t is true, or out = X⋅Y if t is nothing
function _weighted_product!(
    out::AbstractArray, X::AbstractArray, Y::AbstractArray,
    t::Union{Nothing,AbstractArray}, conj_t::Bool
)

    if isnothing(t)
        @. out = X * Y
    elseif conj_t
        @. out = conj(t) * X * Y
    else
        @. out = t * X * Y
    end

    return nothing
end


# aperiodic copyto! along the first dimension
function _aperiodic_copyto!(
    ap::AbstractArray{T, D},
    a::AbstractArray{T, D}
) where {D, T<:Number}

    Lτ = size(a, 1)
    ap′ = selectdim(ap, 1, 1:Lτ)
    ap″ = selectdim(ap, 1, (Lτ+1):(2*Lτ))
    @inbounds @simd for i in eachindex(ap′, ap″, a)
        val = a[i]
        ap′[i] = val
        ap″[i] = -val
    end

    return nothing
end


# average over translational symmetry with circular cross correlation
# evaluated using FFTs. Specifically, this function calculates
# S[r] = S[r] + (1/N)sum_i(a[i+r]⋅b[i])
function _translational_average!(
    S::AbstractArray{Complex{T}, D},
    a::AbstractArray{Complex{T}, D},
    b::AbstractArray{Complex{T}, D},
    pfft!::AbstractFFTs.Plan,
    pifft!::AbstractFFTs.Plan
) where {D, T<:AbstractFloat}

    # FFT transforms
    mul!(a, pfft!, a)
    mul!(b, pifft!, b)
    
    # Element-wise product
    @. a = a * b
    
    # Inverse FFT
    mul!(a, pifft!, a)
    
    # Record the result for τ ∈ [0,β]
    _add_periodic_in_τ!(S, a)

    return nothing
end


# add a[τ] to S[τ] for τ ∈ [0,β-Δτ], and a[0] to S[β], as S[β] = S[0] for a function periodic in τ
function _add_periodic_in_τ!(
    S::AbstractArray{T, D},
    a::AbstractArray{T, D}
) where {D, T<:Number}

    Lτ = size(S, 1) - 1

    # record the result for τ ∈ [0,β-Δτ]
    S′ = selectdim(S, 1, 1:Lτ)
    a′ = selectdim(a, 1, 1:Lτ)
    @. S′ += a′

    # deal with τ = β boundary condition where S[β] = S[0]
    S″ = selectdim(S, 1, Lτ+1)
    a″ = selectdim(a, 1, 1)
    @. S″ += a″

    return nothing
end


# add contraction to correlation array
function add_contraction_to_correlation!(
    correlation::AbstractArray{T, Dp1},
    contraction::AbstractArray{T, Dp1},
    coef::E
) where {Dp1, T<:Number, E<:Number}

    # represent contraction so that last index instead of first index
    # corresponds to the imaginary-time axis
    permuted_contraction = PermutedDimsArray(contraction, (2:Dp1..., 1))

    # add contraction to correlation
    @. correlation += coef * permuted_contraction

    return nothing
end


# boolean conjugation operation
@inline bconj(x::Number, b::Bool) = b ? conj(x) : x