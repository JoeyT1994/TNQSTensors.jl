# A narrow range finder only pays for itself when the requested rank is
# much smaller than both dimensions. Keep these choices independent of
# the spectrum so declining a small problem costs no matrix operations.
const SKETCH_MIN_DIM = 192
const SKETCH_EXTRA = 24
const SKETCH_ITERATIONS = 4

function TI.sketch_eligible(m, n, maxdim)
    d = min(m, n)
    return maxdim isa Integer && d >= SKETCH_MIN_DIM && 1 <= maxdim <= d ÷ 8
end

# The sample matrices are always tall and disposable. Form thin Q in
# place and reuse both panels on the next power iteration. CUDA.jl
# dispatches the same LAPACK calls to cuSOLVER.
function sketch_basis!(Y)
    _, τ = LinearAlgebra.LAPACK.geqrf!(Y)
    LinearAlgebra.LAPACK.orgqr!(Y, τ)
    return Y
end

TI.randomized_svd(M, maxdim; kwargs...) = range_svd(M, maxdim, true; kwargs...)

function range_svd(M::AbstractMatrix{T}, maxdim, measure_error; cutoff = nothing, trunc = nothing, rng = nothing) where {T}
    d = min(size(M)...)
    TI.sketch_eligible(size(M)..., maxdim) || return nothing
    T <: LinearAlgebra.BlasFloat && (M isa Matrix || on_gpu(M)) || return nothing
    isnothing(cutoff) || cutoff >= 0 || throw(ArgumentError("cutoff must be nonnegative."))
    scale = maximum(abs, M)
    isfinite(scale) && scale > 0 || return nothing
    k = Int(maxdim)
    # Work on the taller orientation. Use a local generator by default so
    # threaded calls neither share state nor perturb the simulation RNG.
    wide = size(M, 1) < size(M, 2)
    A = (wide ? adjoint(M) : M) ./ scale
    generator = isnothing(rng) ? Random.Xoshiro(901) : rng
    Ω = Random.randn(generator, T, d, k + SKETCH_EXTRA)
    sketch = on_gpu(M) ? copyto!(similar(M, size(Ω)), Ω) : Ω
    Q = sketch_basis!(A * sketch)
    for _ in 1:SKETCH_ITERATIONS
        sketch_basis!(LinearAlgebra.mul!(sketch, A', Q))
        sketch_basis!(LinearAlgebra.mul!(Q, A, sketch))
    end
    F = robust_svd(Q' * A)
    s = TI.to_cpu(F.S)
    # Recompute exactly at a numerical null space, relative cutoff or tie.
    # The extra Ritz values let us check the gap on both sides of the cut.
    tol = sqrt(eps(real(T)))
    all(isfinite, s) && s[k] > tol * s[1] && s[k] - s[k + 1] > tol * s[k] || return nothing
    if !isnothing(trunc)
        TI.kept_count(s, trunc) == k || return nothing
    end
    total = measure_error || !isnothing(cutoff) ? sum(abs2, A) : zero(real(T))
    # The projected tail is a lower bound on the optimal rank-k error
    # in the original matrix. If the cutoff could select a smaller rank,
    # leave that decision to the full spectrum.
    if !isnothing(cutoff) && sum(abs2, view(s, (k + 1):length(s))) <= cutoff * total
        return nothing
    end
    U = Q * F.U[:, 1:k]
    S = F.S[1:k]
    Vt = F.Vt[1:k, :]
    # Only factorize_svd and gate truncation report a residual. Accumulate
    # it in the scaled copy, including the part outside Q. Subtracting two
    # nearly equal energies would lose small residuals.
    err = zero(real(T))
    if measure_error
        LinearAlgebra.mul!(A, U .* transpose(S), Vt, -one(T), one(T))
        err = sum(abs2, A) / total
        isfinite(err) && 0 <= err <= 1 || return nothing
    end
    isfinite(s[1] * scale) || return nothing
    S .*= scale
    wide && return (; U = copy(Vt'), S, Vt = copy(U'), err)
    return (; U, S, Vt, err)
end
