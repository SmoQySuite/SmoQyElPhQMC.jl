# Unitary transform U from imaginary time to fermionic Matsubara frequencies, acting on Lτ × N
# arrays (or vectors of length Lτ⋅N) with imaginary time running fastest:
#   (U⋅v)[n,i] = Σ_l exp(-i⋅ωₙ⋅τ_l)⋅v[l,i] / √Lτ,   ωₙ = (2n-1)⋅π/β,   τ_l = (l-1)⋅Δτ,
# so that ωₙ⋅τ_l = π⋅(2n-1)⋅(l-1)/Lτ. Writing exp(-i⋅ωₙ⋅τ_l) = exp(-2πi⋅(n-1)⋅(l-1)/Lτ)⋅θ[l] with
# θ[l] = exp(-iπ⋅(l-1)/Lτ), U is a phase twist by θ followed by a normalized FFT, and
# U⁻¹ = Uᵀ is a normalized inverse FFT followed by a twist by θ* = 1/θ.
#
# The phase twist accounts for the antiperiodic boundary condition in the fermion determinant
# matrix M, which has I on its diagonal, -B[l] below it and +B[1] in its top-right corner.
# If B[l] = B̄ on every time slice, then U⋅M⋅Uᵀ is block diagonal in frequency, with the N × N block
#   I - exp(-i⋅ωₙ⋅Δτ)⋅B̄
# at each frequency ωₙ. The KPM preconditioner uses this to approximate M⁻¹.
struct FourierTransformer{T<:AbstractFloat,Tfft<:AbstractFFTs.Plan,Tifft<:AbstractFFTs.Plan}

    # number of imaginary time slices
    Lτ::Int
    # number of orbitals
    N::Int
    # phase factors θ[l] = exp(-iπ⋅(l-1)/Lτ)
    θ::Vector{Complex{T}}
    # in-place FFT along imaginary time
    fft_plan!::Tfft
    # in-place inverse FFT along imaginary time, normalized by 1/Lτ
    ifft_plan!::Tifft
end

# initialize fourier transformer
function FourierTransformer(::Type{T}, Lτ::Int, N::Int) where {T<:AbstractFloat}

    θ = Complex{T}[cis(-π*T(l-1)/Lτ) for l in 1:Lτ]
    u = zeros(Complex{T}, Lτ, N)
    fft_plan!  = plan_fft!(u, (1,), flags=FFTW.PATIENT)
    ifft_plan! = plan_ifft!(u, (1,), flags=FFTW.PATIENT)

    return FourierTransformer(Lτ, N, θ, fft_plan!, ifft_plan!)
end

# evaluate u = U⋅v, τ → ω; v may be real
function mul!(
    u::AbstractVecOrMat{Complex{T}},
    U::FourierTransformer{T},
    v::AbstractVecOrMat{E}
) where {T<:AbstractFloat, E<:Number}
    
    copyto!(u, v)
    lmul!(U, u)

    return nothing
end

# evaluate v = U⋅v, τ → ω
function lmul!(
    U::FourierTransformer{T},
    v::AbstractVecOrMat{Complex{T}}
) where {T<:AbstractFloat}
    
    (; Lτ, N, θ, fft_plan!) = U
    u = (ndims(v)==2) ? v : reshaped(v, Lτ, N)
    @. u = θ/sqrt(Lτ) * u
    mul!(u, fft_plan!, u)

    return nothing
end

# evaluate v = U⁻¹⋅v, ω → τ
function ldiv!(
    U::FourierTransformer{T},
    v::AbstractVecOrMat{Complex{T}}
) where {T<:AbstractFloat}
    
    (; Lτ, N, θ, ifft_plan!) = U
    u = (ndims(v)==2) ? v : reshaped(v, Lτ, N)
    mul!(u, ifft_plan!, u)
    @. u = inv(θ)*sqrt(Lτ) * u

    return nothing
end

# evaluate u = U⁻¹⋅v, ω → τ; v may be real
function ldiv!(
    u::AbstractVecOrMat{Complex{T}},
    U::FourierTransformer{T},
    v::AbstractVecOrMat{E}
) where {T<:AbstractFloat, E<:Number}
    
    copyto!(u, v)
    ldiv!(U, u)

    return nothing
end