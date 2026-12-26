# The fused belief-propagation kernels of fused_kernels.jl on the arrays of the CPU. A sweep calls them
# once per message, often on tensors of a few hundred entries, so everything here works on plain
# `Vector`s of one element type and picks loops, one matrix product or a product per slice by size.

part(x, o, m, n) = reshape(view(x, (o + 1):(o + m * n)), m, n)
as_vector(::Type{T}, x::Vector{T}) where {T} = x
as_vector(::Type{T}, x::AbstractVector) where {T} = convert(Vector{T}, x)

# Whether all of these are vectors that BLAS takes on the CPU, and the type of their products
is_blas_vector(x) = x isa Vector{ComplexF64} || x isa Vector{Float64} || x isa Vector{ComplexF32} || x isa Vector{Float32}
blas_vectors(a, slots) = is_blas_vector(a) && all(s -> is_blas_vector(s.data), slots)

# (lead, rest) -> (rest, lead): move the first legs of a tensor behind the others.
rotate!(dst::Vector, src::Vector, lead, rest) = swap_groups!(dst, src, 1, lead, rest, 1)

# O[a, b′, c] = Σ_b C[a, b, c] M[b, b′], or M[b′, b] if `flipped`, with a in 1:pre and c in 1:post
function absorb!(O::Vector{T}, C::Vector{T}, M::Vector{T}, flipped::Bool, pre, D, post) where {T}
    if D <= 3 || (D == 4 && pre >= 4)
        return absorb_loops!(O, C, M, flipped, pre, D, post)
    elseif pre == 1
        LinearAlgebra.BLAS.gemm!(flipped ? 'N' : 'T', 'N', one(T), part(M, 0, D, D), part(C, 0, D, post), zero(T), part(O, 0, D, post))
    else
        for c in 0:(post - 1)
            o = c * pre * D
            LinearAlgebra.BLAS.gemm!('N', flipped ? 'T' : 'N', one(T), part(C, o, pre, D), part(M, 0, D, D), zero(T), part(O, o, pre, D))
        end
    end
    return O
end
function absorb_loops!(O, C, M, flipped, pre, D, post)
    along, across = flipped ? (D, 1) : (1, D)       # the distances between the b and the b′ in M
    @inbounds for c in 0:(post - 1), new in 0:(D - 1)
        base = c * D * pre
        o = base + new * pre
        x = M[1 + new * across]
        @simd ivdep for a in 1:pre
            O[o + a] = C[base + a] * x
        end
        for b in 1:(D - 1)
            x = M[1 + b * along + new * across]
            i = base + b * pre
            @simd ivdep for a in 1:pre
                O[o + a] += C[i + a] * x
            end
        end
    end
    return O
end

# The product of the dimensions of legs start, start + 1, …, stop - 1, counted around the end
function cyclic_span(dims, start, stop)
    span, k = 1, start
    @inbounds while k != stop
        span *= dims[k]
        k = k == length(dims) ? 1 : k + 1
    end
    return span
end

# Fewer legs in front than this make for slices too thin for BLAS. They go behind the others first.
const THIN = 4
is_thin(pre, D) = 1 < pre <= THIN && D > 3

# ψ's entries `a` with every message absorbed, and the leg `start` that comes first in the result, the
# others following in cyclic order. The result is `a` itself or one of the two buffers. A message on the
# first leg takes a single matrix product, which can leave the new leg last. If the next leg matters too
# (another message, or the leg `kout` the caller closes) that one is then first, with nothing copied.
function absorb_slots(a::Vector{T}, dims, slots, kout, b1::Vector{T}, b2::Vector{T}) where {T}
    n = length(a)
    cur, start = a, 1
    sort!(slots; by = s -> s.leg)
    for (j, s) in enumerate(slots)
        D = dims[s.leg]
        pre = cyclic_span(dims, start, s.leg)
        out = cur === b1 ? b2 : b1
        if is_thin(pre, D)
            rotate!(out, cur, pre, n ÷ pre)
            cur, out = out, (out === b1 ? b2 : b1)
            start, pre = s.leg, 1
        end
        M = as_vector(T, s.data)
        next = s.leg == length(dims) ? 1 : s.leg + 1
        if pre == 1 && D > 3 && (next == kout || (j < length(slots) && slots[j + 1].leg == next))
            LinearAlgebra.BLAS.gemm!('T', s.flipped ? 'T' : 'N', one(T), part(cur, 0, D, n ÷ D), part(M, 0, D, D), zero(T), part(out, 0, n ÷ D, D))
            start = next
        else
            absorb!(out, cur, M, s.flipped, pre, D, n ÷ (pre * D))
        end
        cur = out
    end
    return cur, start
end

# `a` in the order of legs that `absorb_slots` left its result in
rotated(a, dims, start, buffer) = start == 1 ? a : (lead = cyclic_span(dims, 1, start); rotate!(buffer, a, lead, length(a) ÷ lead))

function norm_message(a::Vector{T}, dims, slots, kout) where {T}
    n, D = length(a), dims[kout]
    b1, b2 = kernel_buffers(T, n)
    cur, start = absorb_slots(a, dims, slots, kout, b1, b2)
    pre = cyclic_span(dims, start, kout)
    if is_thin(pre, D) && pre * D < n
        out = cur === b1 ? b2 : b1
        rotate!(out, cur, pre, n ÷ pre)
        cur, start, pre = out, kout, 1
    end
    Ψ = rotated(a, dims, start, cur === b1 ? b2 : b1)
    R = Vector{T}(undef, D^2)
    close_message!(R, Ψ, cur, pre, D, n ÷ (pre * D))
    return R
end

# R[b′, b] = Σ conj(Ψ[a, b′, c]) X[a, b, c]
function close_message!(R::Vector{T}, Ψ::Vector{T}, X::Vector{T}, pre, D, post) where {T}
    if D <= 3
        for b in 0:(D - 1), new in 0:(D - 1)
            R[1 + new + b * D] = slice_dot(Ψ, X, pre, D, post, new * pre, b * pre)
        end
    elseif pre == 1
        # Σ Ψ X† is the conjugate
        LinearAlgebra.BLAS.gemm!('N', 'C', one(T), part(Ψ, 0, D, post), part(X, 0, D, post), zero(T), part(R, 0, D, D))
        T <: Complex && (R .= conj.(R))
    else
        fill!(R, zero(T))
        for c in 0:(post - 1)
            o = c * pre * D
            LinearAlgebra.BLAS.gemm!('C', 'N', one(T), part(Ψ, o, pre, D), part(X, o, pre, D), one(T), part(R, 0, D, D))
        end
    end
    return R
end
function slice_dot(Ψ::Vector{T}, X::Vector{T}, pre, D, post, i, j) where {T}
    s = zero(T)
    @inbounds for _ in 1:post
        @simd for a in 1:pre
            s += conj(Ψ[i + a]) * X[j + a]
        end
        i += pre * D
        j += pre * D
    end
    return s
end

function norm_scalar(a::Vector{T}, dims, slots) where {T}
    isempty(slots) && return LinearAlgebra.dot(a, a)
    # The last leg is closed by the message out of it, which saves a product with the whole tensor.
    k = argmax(j -> slots[j].leg, eachindex(slots))
    last_slot = slots[k]
    R = norm_message(a, dims, deleteat!(copy(slots), k), last_slot.leg)
    return pair_matrices(R, as_vector(T, last_slot.data), last_slot.flipped, last_slot.dim)
end
# Σ R[b′, b] M[b, b′]
function pair_matrices(R::Vector{T}, M::Vector{T}, flipped, D) where {T}
    along, across = flipped ? (D, 1) : (1, D)
    s = zero(T)
    @inbounds for b in 0:(D - 1), new in 0:(D - 1)
        s += R[1 + new + b * D] * M[1 + b * along + new * across]
    end
    return s
end

# Two buffers of at least `n` entries, kept in the kernel workspace if one is open
function kernel_buffers(::Type{T}, n) where {T}
    pool = TI.kernel_workspace()
    isnothing(pool) && return Vector{T}(undef, n), Vector{T}(undef, n)
    buffers = get(pool, Vector{T}, nothing)
    if !(buffers isa NTuple{2, Vector{T}}) || length(first(buffers)) < n
        buffers = pool[Vector{T}] = (Vector{T}(undef, n), Vector{T}(undef, n))
    end
    return buffers
end

# Run a kernel in the element type of the products. Real messages on a complex tensor are converted,
# which costs little: they are much smaller than it.
function in_product_type(f::F, a, slots) where {F}
    T = eltype_of(a)
    for s in slots
        T = promote_type(T, eltype_of(s.data))
    end
    T === eltype_of(a) && return on_data(f, a)
    return on_data(f, as_vector(T, a))
end
eltype_of(x) = on_data(eltype, x)::Type

# The square root of a Hermitian environment on one leg and its pseudo-inverse, both as they multiply the
# leg from the right: d×d matrices, or their diagonals. A leg without an environment has empty ones.
struct Root{T}
    d::Int
    diagonal::Bool
    forward::Vector{T}
    inverse::Vector{T}
    invertible::Bool
end
no_environment(::Type{T}, d) where {T} = Root{T}(d, true, T[], T[], true)

# LAPACK's plain QR iteration has the least to set up. Like `eigen(Hermitian(M))` this reads the upper
# triangle, and it works in double precision so that roundoff does not decide which values are kept.
const SMALL_EIGEN = 32
function hermitian_eigen(M::Vector{S}, d) where {S}
    W = convert(Matrix{promote_type(S, Float64)}, part(M, 0, d, d))
    d <= SMALL_EIGEN && return LinearAlgebra.LAPACK.syev!('V', 'U', W)
    F = LinearAlgebra.eigen!(LinearAlgebra.Hermitian(W))
    return F.values, F.vectors
end

# `nothing` for environments that are not positive up to `cutoff`, which the caller leaves to the
# generic code.
environment_root(::Type{T}, s::Slot, cutoff) where {T} = on_data(M -> environment_root(T, M, s.flipped, s.dim, cutoff), s.data)
function environment_root(::Type{T}, M::Vector{S}, flipped, d, cutoff) where {T, S}
    promote_type(T, S) == T || return nothing
    diagonal = is_diagonal(M, d)
    if diagonal
        λ = Float64[real(M[1 + (j - 1) * (d + 1)]) for j in 1:d]
        U = Matrix{T}(undef, 0, 0)
    else
        values, vectors = hermitian_eigen(M, d)
        λ = values
        flipped && (vectors .= conj.(vectors))
        U = convert(Matrix{T}, vectors)
    end
    lo, hi = extrema(λ)
    isfinite(lo) && isfinite(hi) && lo >= -cutoff || return nothing
    roots = T[x <= cutoff ? zero(T) : T(sqrt(x)) for x in λ]
    inverses = T[iszero(x) ? x : inv(x) for x in roots]
    diagonal && return Root{T}(d, true, roots, inverses, lo > cutoff)
    return Root{T}(d, false, sandwich(U, roots), sandwich(U, inverses), lo > cutoff)
end
function is_diagonal(M, d)
    @inbounds for j in 1:d, i in 1:d
        i == j || iszero(M[i + (j - 1) * d]) || return false
    end
    return true
end
function sandwich(U::Matrix{T}, x) where {T}
    d = length(x)
    X = Vector{T}(undef, d^2)
    LinearAlgebra.BLAS.gemm!('N', 'C', one(T), U .* transpose(x), U, zero(T), reshape(X, d, d))
    return X
end

# Multiply the first leg of (d, rest) by a root, or by the adjoint of its inverse, and move it to the end.
function weigh!(dst::Vector{T}, src::Vector{T}, w::Root{T}, rest; undo = false) where {T}
    X = undo ? w.inverse : w.forward
    d = w.d
    if isempty(X)
        rotate!(dst, src, d, rest)
    elseif w.diagonal
        @inbounds for j in 1:d
            x = X[j]
            @simd ivdep for i in 1:rest
                dst[i + (j - 1) * rest] = src[j + (i - 1) * d] * x
            end
        end
    else
        LinearAlgebra.BLAS.gemm!('T', undo ? 'C' : 'N', one(T), part(src, 0, d, rest), part(X, 0, d, d), zero(T), part(dst, 0, rest, d))
    end
    return dst
end

# The factors of `TI.fused_gauged_qr` as flat vectors, with the legs at positions `left` (with the roots
# `weights`) and the new one on Q, and the new one and the legs `right` on R; and the size of the bond.
function gauged_qr(a::Vector{T}, dims, left, right, weights::Vector{Root{T}}, reduce_only) where {T}
    n = length(a)
    order = [left; right]
    rows = prod(k -> dims[k], left; init = 1)
    cols = n ÷ rows
    if reduce_only && length(left) == 1 && rows <= cols
        # With a single weight the unweighted identity is just its conjugated pseudo-inverse. The site
        # contracts by transpose.
        w = only(weights)
        flat = is_identity(order) ? copy(a) : permute!(Vector{T}(undef, n), a, dims, order)
        isempty(w.forward) && return vec(Matrix{T}(I, rows, rows)), flat, rows
        M = reshape(flat, rows, cols)
        R = Matrix{T}(undef, rows, cols)
        w.diagonal && return vec(diagonal_matrix(w.inverse)), vec(R .= w.forward .* M), rows
        LinearAlgebra.BLAS.gemm!('T', 'N', one(T), reshape(w.forward, rows, rows), M, zero(T), R)
        return conj!(copy(w.inverse)), vec(R), rows
    end
    x, y = kernel_buffers(T, n)
    is_identity(order) ? copyto!(x, a) : permute!(x, a, dims, order)
    for w in weights
        weigh!(y, x, w, n ÷ w.d)
        x, y = y, x
    end
    # The columns now come first. Transpose, so that the QR can overwrite its input.
    rotate!(y, x, cols, rows)
    A = part(y, 0, rows, cols)
    k = min(rows, cols)
    if reduce_only && rows == k
        # Keep the weighted matrix and undo the weights on the identity.
        R = y[1:n]
        fill!(view(x, 1:(k * k)), zero(T))
        for j in 1:k
            x[1 + (j - 1) * (k + 1)] = one(T)
        end
    else
        _, τ = LinearAlgebra.LAPACK.geqrf!(A)
        R = zeros(T, k * cols)
        @inbounds for j in 1:cols, i in 1:min(j, k)
            R[i + (j - 1) * k] = y[i + (j - 1) * rows]
        end
        # Wψ = QR implies W⁻¹Q = ψ/R when no directions were discarded.
        # Skip the solve if the estimated loss exceeds a quarter of the digits.
        if k == cols && all(w -> w.invertible, weights)
            U = LinearAlgebra.UpperTriangular(reshape(R, k, k))
            if LinearAlgebra.cond(U, 1) < eps(real(T))^(-0.25)
                Q = is_identity(order) ? copy(a) : permute!(Vector{T}(undef, n), a, dims, order)
                LinearAlgebra.rdiv!(reshape(Q, rows, k), U)
                return reshape(Q, n), R, k
            end
        end
        LinearAlgebra.LAPACK.orgqr!(part(y, 0, rows, k), τ)
        copyto!(x, 1, y, 1, rows * k)
    end
    # x holds Q as (left..., bond). Undoing the weights moves the legs behind the bond.
    m = rows * k
    for w in weights
        weigh!(y, x, w, m ÷ w.d; undo = true)
        x, y = y, x
    end
    Q = Vector{T}(undef, m)
    rotate!(Q, x, k, rows)
    return Q, R, k
end

# L, R and S of a dense SVD split, with the rank `rank(s)` picks and its error, as flat vectors.
function svd_factors(M::Matrix{T}, ortho, rank::P) where {T, P}
    m, n = size(M)
    F = robust_svd(M)       # iterates V, not Vt
    U, s, Vt = F.U, F.S, F.Vt
    k, err = isnothing(rank) ? (length(s), 0.0) : rank(s)
    L, R = Vector{T}(undef, m * k), Vector{T}(undef, k * n)
    W = ortho == "none" ? sqrt.(s) : s
    @inbounds for j in 1:k
        x = ortho == "left" ? one(real(T)) : W[j]
        @simd for i in 1:m
            L[i + (j - 1) * m] = U[i, j] * x
        end
    end
    @inbounds for j in 1:n
        @simd for i in 1:k
            R[i + (j - 1) * k] = Vt[i, j]
        end
        ortho == "right" && continue
        @simd for i in 1:k
            R[i + (j - 1) * k] *= W[i]
        end
    end
    S = zeros(real(T), k^2)
    for j in 1:k
        S[1 + (j - 1) * (k + 1)] = s[j]
    end
    return L, R, S, k, Float64(err)
end
