# Diagonal messages need no eigensolve. On the GPU use one reduction,
# rather than scanning the off-diagonal entries on the host.
diagonal_message(M::Matrix) = LinearAlgebra.isdiag(M)
function diagonal_message(M)
    return mapreduce((x, i) -> i[1] == i[2] || iszero(x), &, M, CartesianIndices(M); init = true)
end

# Preserve the CPU eigensolve and its eigenvalue ordering.
function message_eigen(M::Matrix{T}, cutoff) where {T}
    W = convert(Matrix{promote_type(T, Float64)}, M)
    values, vectors = LinearAlgebra.eigen(LinearAlgebra.Hermitian(W); sortby = x -> -abs(x))
    return real(T).(values), convert(Matrix{T}, vectors)
end

# On the device, take single-precision eigenpairs as candidates and test each
# against the original matrix, relative to its distance from the cutoff. A large
# residual can change the rank or the inverse root.
function message_eigen(M::AbstractMatrix{T}, cutoff) where {T}
    real(T) === Float32 || return LinearAlgebra.eigen(LinearAlgebra.Hermitian(M))
    A = similar(M)
    A .= LinearAlgebra.Hermitian(M)
    s, U = LinearAlgebra.eigen(LinearAlgebra.Hermitian(A))
    gap = abs.(abs.(s) .- Float32(cutoff))
    # Target roughly two thirds of the working precision in the scaled residual.
    tol = cbrt(eps(Float32))^2
    if all(gap .> tol .* abs.(s))
        residual = A * U
        residual .= (residual .- U .* transpose(s)) ./ transpose(gap)
        LinearAlgebra.norm(residual) < tol && return s, U
    end

    # Recompute from the original message in double precision on the GPU.
    W = promote_type(T, Float64).(M)
    values, vectors = LinearAlgebra.eigen(LinearAlgebra.Hermitian(W))
    return Float32.(values), T.(vectors)
end

on_device(ref, x::AbstractArray) = copyto!(similar(ref, eltype(x), size(x)), x)
on_device(ref, x::LinearAlgebra.Diagonal) = LinearAlgebra.Diagonal(on_device(ref, x.diag))

# Read the same Hermitian triangle as safe_eigen, including for (b′, b) storage.
# The roots take the scalar type `T` of the site tensor: a gate leaves real
# singular values as the message on its bond, even in a complex state.
function environment_roots(M::AbstractMatrix, cutoff, ::Type{T} = eltype(M)) where {T}
    reversed = M isa LinearAlgebra.Transpose
    stored = reversed ? parent(M) : M
    if !(stored isa Matrix) && size(stored, 1) < DEVICE_EIGEN_MINDIM
        # Each device call has a fixed cost. Compute small roots on the CPU.
        host = Array(stored)
        w = environment_roots(reversed ? transpose(host) : host, cutoff, T)
        isnothing(w) && return nothing
        return (; forward = on_device(stored, w.forward), inverse = on_device(stored, w.inverse), w.invertible)
    end
    if diagonal_message(stored)
        λ = real.(diag(stored))
        U = I
    else
        λ, U = message_eigen(stored, cutoff)
        reversed && (U .= conj.(U))
        eltype(U) == T || (U = T.(U))
    end
    lo, hi = extrema(λ)
    isfinite(lo) && isfinite(hi) && lo >= -cutoff || return nothing
    d = map(x -> x <= cutoff ? zero(T) : T(sqrt(x)), λ)
    root(v) = U === I ? LinearAlgebra.Diagonal(v) : (U * LinearAlgebra.Diagonal(v)) * U'
    return (;
        forward = root(d),
        inverse = root(map(x -> iszero(x) ? x : inv(x), d)),
        invertible = lo > cutoff,
    )
end

# The CPU has LAPACK's triangular condition estimator. On CUDA, compute
# the one-norm condition number using the free QR buffer for the inverse.
qr_condition(R::Matrix, scratch) = LinearAlgebra.cond(LinearAlgebra.UpperTriangular(R), 1)
function qr_condition(R::AbstractMatrix{T}, scratch) where {T}
    any(iszero, diag(R)) && return real(T)(Inf)
    Rinv = reshape(view(scratch, 1:length(R)), size(R))
    copyto!(Rinv, I)
    LinearAlgebra.rdiv!(Rinv, LinearAlgebra.UpperTriangular(R))
    return LinearAlgebra.opnorm(R, 1) * LinearAlgebra.opnorm(Rinv, 1)
end

# Absorb a weight on the first leg and move that leg to the end.
function apply_weight!(dest, src, M; take_adjoint = false)
    d = size(M, 1)
    X = transpose(reshape(src, d, :))
    Y = reshape(dest, :, d)
    if M isa LinearAlgebra.Diagonal
        # Both diagonal roots are real, even for complex tensors.
        Y .= X .* transpose(M.diag)
    else
        LinearAlgebra.mul!(Y, X, take_adjoint ? M' : M)
    end
end

function TI.fused_gauged_qr(ψ::Tensor, right, envs::Vector, cutoff; reduce_only = false)
    (isempty(envs) || TI.isgraded(ψ)) && return nothing
    setup = fused_setup(ψ, envs)
    isnothing(setup) && return nothing
    data, dims, legs, slots, covered = setup
    if blas_vectors(data, slots)
        return on_data(x -> gauged_qr_cpu(x, dims, legs, slots, covered, right, cutoff, reduce_only), data)
    end
    data isa DenseVector{<:LinearAlgebra.BlasFloat} && !isempty(data) || return nothing
    # CUDA.jl dispatches the LAPACK calls below to cuSOLVER and rdiv! to cuBLAS.
    (data isa Vector || on_gpu(data)) || return nothing
    rest = legs[.!covered]
    issetequal(rest, right) || return nothing
    T = eltype(data)
    compatible(M) = promote_type(eltype(M), T) == T && on_gpu(M) == on_gpu(data)
    slots = matrix_slots(slots)
    all(slot -> compatible(last(slot)), slots) || return nothing

    weights = [environment_roots(M, cutoff, T) for (_, M) in slots]
    any(isnothing, weights) && return nothing
    left = first.(slots)
    order = [left; findall(!, covered)]
    d = dims[first(left)]
    if reduce_only && length(left) == 1 && d <= length(data) ÷ d
        # With a single weight the unweighted identity is just its
        # conjugated pseudo-inverse. The site contracts by transpose.
        w = only(weights)
        packed = first(left) == 1 ? data : permutedims(reshape(data, dims...), order)
        M = reshape(packed, d, :)
        if w.forward isa LinearAlgebra.Diagonal
            Q = diagonal_matrix(w.inverse.diag)
            R = w.forward.diag .* M
        else
            Q = conj.(w.inverse)
            R = transpose(w.forward) * M
        end
    else
        buffers = fused_buffers(data, eltype(data), length(data))
        Q, R = weighted_qr(data, dims, order, weights, buffers, reduce_only)
    end
    q = Index(size(R, 1), "Link,qr")
    return TI.wrap_array(Q, Index[legs[left]; q]), TI.wrap_array(R, Index[q; rest])
end

# On the CPU, legs that are neither weighted nor in `right` (such as the ancilla of a thermal state) can
# stay on Q too.
function gauged_qr_cpu(a::Vector{T}, dims, legs, slots, covered, right, cutoff, reduce_only) where {T}
    all(in(legs), right) || return nothing
    left, rest = Int[s.leg for s in slots], Int[]
    weights = Root{T}[]
    for s in slots
        w = environment_root(T, s, cutoff)
        isnothing(w) && return nothing
        push!(weights, w)
    end
    for k in eachindex(legs)
        if legs[k] in right
            covered[k] && return nothing
            push!(rest, k)
        elseif !covered[k]
            push!(left, k)
            push!(weights, no_environment(T, dims[k]))
        end
    end
    Q, R, k = gauged_qr(a, dims, left, rest, weights, reduce_only)
    q = Index(k, QR_TAGS)
    return Tensor(Q, push!(legs[left], q), nothing), Tensor(R, pushfirst!(legs[rest], q), nothing)
end
const QR_TAGS = [:Link, :qr]

function weighted_qr(data::DenseVector{T}, dims, order, weights, (a, b), reduce_only) where {T}
    n = length(data)
    x, y = view(a, 1:n), view(b, 1:n)
    pack!(dest) = permutedims!(reshape(dest, dims[order]...), reshape(data, dims...), order)
    pack!(x)
    rows::Int = 1
    for w in weights
        apply_weight!(y, x, w.forward)
        rows *= size(w.forward, 1)
        x, y = y, x
    end

    # The gate and bond indices now come first. Transpose into the other
    # buffer so QR can overwrite its input without modifying the state.
    A = reshape(y, rows, :)
    LinearAlgebra.transpose!(A, reshape(x, :, rows))
    k = min(size(A)...)
    Q = similar(data, rows, k)
    if reduce_only && rows == k
        # Preserve the weighted side and apply the inverse weights to I.
        # The solve below requires a triangular R and cannot be used here.
        R = copy(A)
        copyto!(view(A, :, 1:k), I)
    else
        _, τ = LinearAlgebra.LAPACK.geqrf!(A)
        R = LinearAlgebra.triu!(A[1:k, :])
        # Wψ = QR implies W⁻¹Q = ψ/R when no directions were discarded.
        # Skip the solve if the estimated loss exceeds a quarter of the digits.
        if k == size(R, 2) && all(w -> w.invertible, weights) &&
                qr_condition(R, x) < eps(real(T))^(-0.25)
            pack!(Q)
            return LinearAlgebra.rdiv!(Q, LinearAlgebra.UpperTriangular(R)), R
        end
        LinearAlgebra.LAPACK.orgqr!(view(A, :, 1:k), τ)
    end

    x, y = view(y, 1:(rows * k)), view(x, 1:(rows * k))
    for w in weights
        apply_weight!(y, x, w.inverse; take_adjoint = true)
        x, y = y, x
    end
    LinearAlgebra.transpose!(Q, reshape(x, k, rows))
    return Q, R
end
