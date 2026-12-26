# A block holds up to 32 columns, one per warp. Each lane keeps one row
# of its column in a register. The only shared data are the reflectors.
@inline function qr_reduce(op, x)
    for offset in (16, 8, 4, 2, 1)
        x = op(x, CUDA.shfl_xor_sync(0xffffffff, x, offset))
    end
    return x
end

# H = I - τvv' with H' * x = βe₁ and real β. Scale first so a small
# nonzero column cannot disappear when squaring its entries.
@inline function qr_reflector(x, row, p)
    T = typeof(x)
    α = CUDA.shfl_sync(0xffffffff, x, p)
    y = row > p ? x : zero(T)
    tail = qr_reduce(max, max(abs(real(y)), abs(imag(y))))
    if iszero(tail) && iszero(imag(α))
        return zero(T), zero(T), α
    end
    scale = max(tail, abs(real(α)), abs(imag(α)))
    a, u = α / scale, y / scale
    b = -copysign(sqrt(abs2(a) + qr_reduce(+, abs2(u))), real(a))
    z = a - b
    return u * (conj(z) / abs2(z)), one(T) - a / b, T(b * scale)
end

function warp_qr_kernel!(Q, R, A, m, k)
    T = eltype(A)
    row, col = CUDA.threadIdx().x, CUDA.threadIdx().y
    V = CUDA.CuStaticSharedArray(T, (32, 32))
    @inbounds begin
        x = row <= m ? A[row, col] : zero(T)
        for p in Int32(1):k
            if col == p
                v, τ, β = qr_reflector(x, row, p)
                V[row, p] = row == p ? τ : v
                x = row < p ? x : row == p ? β : zero(T)
            end
            CUDA.sync_threads()
            if col > p
                v = row == p ? one(T) : V[row, p]
                x -= v * (conj(V[p, p]) * qr_reduce(+, conj(v) * x))
            end
        end
        row <= k && (R[row, col] = x)
        if col <= k
            q = row == col ? one(T) : zero(T)
            for p in col:-Int32(1):Int32(1)
                v = row == p ? one(T) : V[row, p]
                q -= v * (V[p, p] * qr_reduce(+, conj(v) * q))
            end
            row <= m && (Q[row, col] = q)
        end
    end
    return
end

function warp_qr(A)
    m, n = size(A)
    k = min(m, n)
    Q, R = similar(A, m, k), similar(A, k, n)
    CUDA.@cuda threads=(32, n) maxregs=56 warp_qr_kernel!(Q, R, A, Int32(m), Int32(k))
    return Q, R
end

# For larger problems use cuSOLVER. Extract the triangle with a single
# kernel instead of first copying a rectangle and then clearing half.
function upper_entry!(i, A, R, m, n)
    col, row = divrem(i - 1, n)
    @inbounds R[i] = row <= col ? A[col * m + row + 1] : zero(eltype(A))
    return
end
function N.upper_factor(A::CuArray{T, 2}) where {T <: BlasFloat}
    m, n = size(A)
    R = similar(A, n, n)
    TI.parallel_for(upper_entry!, A, length(R), A, R, m, n)
    return R
end

function N.matrix_qr_factors(A::CuArray{T, 2}) where {T <: BlasFloat}
    isempty(A) && return N.generic_qr(A)
    maximum(size(A)) <= 32 && return warp_qr(A)
    return N.packed_qr!(copy(A))
end

# cuSOLVER's batched Jacobi algorithm also handles a single small
# matrix. The batched API returns full U and V, not V-adjoint.
function N.robust_svd(A::CuArray{T, 2}) where {T <: BlasFloat}
    m, n = size(A)
    k = min(m, n)
    if max(m, n) > 32 || k < (T === ComplexF64 ? 16 : 8)
        return LinearAlgebra.svd(A)
    end
    batch = reshape(A, m, n, 1)
    applicable(LinearAlgebra.svd, batch) || return LinearAlgebra.svd(A)
    U, S, V = LinearAlgebra.svd(batch)
    u, v = reshape(U, m, m), reshape(V, n, n)
    return (; U = m == k ? u : u[:, 1:k], S = vec(S), Vt = adjoint(n == k ? v : v[:, 1:k]))
end

# Independent cuSOLVER QR calls on medium charge blocks leave room for
# one another. Limit concurrent solver workspaces and leave larger or
# extremely narrow splits on the caller's stream.
function N.factor_blocks(f::Union{typeof(N.matrix_qr_factors), typeof(TI.isometric_split)},
        matrices::Vector{M}) where {T <: BlasFloat, M <: CuArray{T, 2}}
    workers = min(4, Threads.nthreads(), length(matrices))
    if workers < 2 || !all(A -> 64 <= min(size(A)...) && max(size(A)...) <= 512, matrices)
        return map(f, matrices)
    end
    order = sortperm(matrices; by = A -> length(A) * min(size(A)...), rev = true)
    results = Vector{Tuple{M, M}}(undef, length(matrices))
    # Wait for the split on the caller's stream, then for each task's
    # own stream before the caller assembles Q and R. Keep the same GPU.
    ctx = CUDA.context()
    CUDA.synchronize()
    @sync for worker in 1:workers
        Threads.@spawn CUDA.context!(ctx) do
            for j in worker:workers:length(order)
                i = order[j]
                results[i] = f(matrices[i])
            end
            CUDA.synchronize()
        end
    end
    return results
end
