# Factorisations. `left` holds the row legs, the other legs are the columns, and each new bond is
# shared by the two factors either side of it. A graded tensor is one matrix per charge, and the bond
# carries that charge into the left factor and out of the right one. A dense tensor is one matrix.
# Another tensor as `left` stands for the legs it shares, but every index given explicitly has to exist.
row_legs(t::Tensor, left) = row_legs(t.legs, left)
row_legs(legs::Vector{Index}, left::Tensor) = row_legs(legs, TI.commoninds(left, legs))
row_legs(legs::Vector{Index}, left) = Index[legs[@something(findfirst(==(i), legs), missing_leg(i, legs))] for i in legs_of(left)]
@noinline missing_leg(i, legs) = throw(ArgumentError("Cannot split across $i: the tensor has the indices $(join(legs, " "))."))

struct Blocks{M <: AbstractMatrix}
    matrices::Vector{M}
    charges::Vector{Charge}
    symmetry::Union{Nothing, Symmetry}      # `nothing` for a dense tensor
end
similar_blocks(B::Blocks, matrices) = Blocks(matrices, B.charges, B.symmetry)

# The matrices from `cols` to `rows`, which are the legs of `t` in some order.
function blocks_of(t::Tensor, rows, cols)
    isnothing(t.layout) && return Blocks([TI.matrix(t, rows, cols)], Charge[], nothing)
    F = fusion(t.layout, leg_positions(t, Index[rows..., cols...]), length(rows))
    isempty(F.charges) && throw(ArgumentError("Cannot factorise $t: no entry conserves charge across $rows."))
    data = as_matrices(t.data, F)
    return Blocks([reshape(data[(F.offsets[k] + 1):F.offsets[k + 1]], F.sizes[k]) for k in eachindex(F.charges)], F.charges, t.layout.symmetry)
end

function tensor_of_blocks(B::Blocks, rows, cols)
    legs = Index[rows..., cols...]
    isnothing(B.symmetry) && return Tensor(vec(plain(only(B.matrices))), legs)
    l = layout(legs, B.symmetry)
    F = fusion(l, collect(eachindex(legs)), length(rows))
    data = fill!(similar(first(B.matrices), l.length), 0)
    for (c, M) in zip(B.charges, B.matrices)
        k = charge_position(F, c)
        k == 0 || copyto!(data, F.offsets[k] + 1, vec(plain(M)), 1, length(M))
    end
    return Tensor(from_matrices(data, F), legs)
end
# `Vt` can be a lazy adjoint
plain(A::LinearAlgebra.AdjOrTrans) = copy(A)
plain(A) = A

# A bond with the dimensions `dims` in the blocks of B, as the column leg of the left factor.
bond(B::Blocks, dims; tags) =
    isnothing(B.symmetry) ? Index(only(dims); tags) : Index(Sectors(B.symmetry, B.charges, collect(Int, dims)); tags, out = false)

# Keep the first dims[k] columns, or rows, of block k. Blocks that lose all of them are left out.
function shrink(B::Blocks, dims, side)
    all(k -> dims[k] == size(B.matrices[k], side), eachindex(dims)) && return B
    keep = isnothing(B.symmetry) ? [1] : findall(>(0), dims)
    part(M, d) = side == 1 ? M[1:d, :] : M[:, 1:d]
    return Blocks([part(B.matrices[k], dims[k]) for k in keep], isnothing(B.symmetry) ? B.charges : B.charges[keep], B.symmetry)
end

# LAPACK's divide and conquer can fail to converge where QR iteration succeeds.
function robust_svd(M)
    try
        return LinearAlgebra.svd(M)
    catch err
        M isa Matrix && err isa LinearAlgebra.LAPACKException || rethrow()
        return LinearAlgebra.svd(M; alg = LinearAlgebra.QRIteration())
    end
end

# A device factorises many small blocks far slower than the CPU, transfers included. If the blocks of `t`
# are small, `f(t)` runs on the CPU and its tensors move to the device of `t`.
const DEVICE_BLOCK_MINDIM = 128
function factorize_small_on_cpu(f, t::Tensor, left)
    TI.batched_device(t.data) && !isnothing(t.layout) || return f(t)
    rows = row_legs(t, left)
    F = fusion(t.layout, leg_positions(t, Index[rows; TI.uniqueinds(t, rows)]), length(rows))
    maximum(s -> min(s...), F.sizes; init = 0) < DEVICE_BLOCK_MINDIM || return f(t)
    storage = TI.storage_family(typeof(t.data))
    return map(x -> x isa Tensor ? adapt(storage, x) : x, f(TI.to_cpu(t)))
end

# Factor charge sectors independently, keeping the results in charge order
# for global truncation. Only native, single-threaded CPU LAPACK calls are
# eligible. User callbacks may have state or their own threading policy.
function factor_blocks(f::F, matrices) where {F}
    if length(matrices) < 2 || Threads.nthreads() == 1 ||
            !(f === robust_svd || f === matrix_qr_factors || f === TI.isometric_split) ||
            !(eltype(matrices) <: Matrix{<:LinearAlgebra.BlasFloat}) ||
            LinearAlgebra.BLAS.get_num_threads() != 1
        return map(f, matrices)
    end
    # The largest block must run on one thread. Split only if the remaining
    # work amortizes creating another task. Start the larger blocks first.
    work(A) = length(A) * min(size(A)...)
    rest = sum(work, matrices) - maximum(work, matrices)
    workers = min(Threads.nthreads(), length(matrices), 1 + rest ÷ 32^3)
    workers < 2 && return map(f, matrices)
    factor = f === matrix_qr_factors ? concurrent_qr_factors :
        f === TI.isometric_split ? M -> TI.isometric_split(M, concurrent_qr_factors) : f
    order = sortperm(matrices; by = work, rev = true)
    results = Vector{Base.promote_op(f, eltype(matrices))}(undef, length(matrices))
    TI.threaded_slices(workers) do worker
        for j in worker:workers:length(order)
            i = order[j]
            results[i] = factor(matrices[i])
        end
    end
    return results
end

struct BlockSVD
    U::Blocks
    s::Vector
    Vt::Blocks
    rows::Vector{Index}
    cols::Vector{Index}
    err::Float64
end
bond(F::BlockSVD; tags) = bond(F.U, length.(F.s); tags)

# `rank(s)` returns how many of all singular values, in decreasing order, to keep, and the error.
function block_svd(t::Tensor, left, rank = nothing, matrix_svd = robust_svd;
        randomized::Bool = false, maxdim = nothing, cutoff = nothing, trunc = nothing, rng = nothing, measure_error = false)
    rows = row_legs(t, left)
    cols = TI.uniqueinds(t, rows)
    B = blocks_of(t, rows, cols)
    # A global rank across charges cannot be allocated from separate sketches.
    if randomized && isnothing(B.symmetry) && matrix_svd === robust_svd
        F = range_svd(only(B.matrices), maxdim, measure_error; cutoff, trunc, rng)
        if !isnothing(F)
            return BlockSVD(similar_blocks(B, [F.U]), [F.S], similar_blocks(B, [F.Vt]), rows, cols, Float64(F.err))
        end
    end
    Fs = factor_blocks(matrix_svd, B.matrices)
    U, Vt = similar_blocks(B, [F.U for F in Fs]), similar_blocks(B, [F.Vt for F in Fs])
    isnothing(rank) && return BlockSVD(U, [F.S for F in Fs], Vt, rows, cols, 0.0)
    values = [TI.to_cpu(F.S) for F in Fs]
    dims, err = kept_per_block(values, rank)
    s = [length(F.S) == d ? F.S : F.S[1:d] for (F, d) in zip(Fs, dims) if d > 0]
    return BlockSVD(shrink(U, dims, 2), s, shrink(Vt, dims, 1), rows, cols, Float64(err))
end

# A tie can include several vectors from one charge sector. Their basis is
# arbitrary, so prefer whole groups when the remaining rank allows it.
function order_tie(tied, keep)
    by_block = sort(tied; by = last)
    last(by_block[keep]) == last(by_block[keep + 1]) || return by_block
    take = falses(length(by_block))
    start = 1
    for j in 2:(length(by_block) + 1)
        j <= length(by_block) && last(by_block[j]) == last(by_block[start]) && continue
        if j - start <= keep
            take[start:(j - 1)] .= true
            keep -= j - start
        end
        start = j
    end
    return [by_block[take]; by_block[.!take]]
end

# Roundoff should not choose between charge sectors with equal singular values.
const TIE_RTOL = 1.0e-6
function kept_per_block(values, rank)
    length(values) == 1 && return ((k, err) = rank(only(values)); ([k], err))
    order = sort!([(-x, b) for (b, s) in enumerate(values) for x in s])
    spectrum = [-first(p) for p in order]
    k, err = rank(spectrum)
    k == length(order) && return length.(values), err

    # Only reorder ties with nonzero weight. For a null space, keep the
    # original block order so later updates see the same available sectors.
    tied(j) = spectrum[j + 1] >= (1 - TIE_RTOL) * spectrum[j]
    if k > 0 && !iszero(spectrum[k]) && tied(k)
        lo, hi = k, k + 1
        while lo > 1 && tied(lo - 1)
            lo -= 1
        end
        while hi < length(order) && tied(hi)
            hi += 1
        end
        preferred = order_tie(view(order, lo:hi), k - lo + 1)
        # Recheck the cutoff and weight for the values actually retained.
        spectrum[lo:hi] .= .-first.(preferred)
        new_k, new_err = rank(spectrum)
        if new_k == k
            order[lo:hi] = preferred
            err = new_err
        end
    end
    dims = zeros(Int, length(values))
    foreach(p -> dims[last(p)] += 1, @view order[1:k])
    return dims, err
end

svd_rank(maxdim, cutoff, mindim) =
    isnothing(maxdim) && isnothing(cutoff) ? nothing : s -> TI.kept_singular_values(s, maxdim, cutoff, mindim)

function diagonal_matrix(s::AbstractVector)
    n = length(s)
    data = fill!(similar(s, n^2), 0)
    data[1:(n + 1):(n^2)] .= s
    return reshape(data, n, n)
end

# The three factors, with S from its bond `v` with V to its bond `u` with U.
function svd_tensors(F::BlockSVD, u::Index, v::Index)
    S = tensor_of_blocks(similar_blocks(F.U, map(diagonal_matrix, F.s)), (TI.dag(u),), (v,))
    return tensor_of_blocks(F.U, F.rows, (u,)), S, tensor_of_blocks(F.Vt, (TI.dag(v),), F.cols)
end

"""
    svd(t::Tensor, left; maxdim = nothing, cutoff = nothing, randomized = false, rng = nothing)

Split a labelled tensor across `left`. With `randomized = true`, a native dense
split may use a randomized range finder if the smaller dimension is at least
192 and `maxdim` is at most one eighth of it. A local fixed seed is used
unless `rng` is supplied. The default uses the full spectrum.
"""
function LinearAlgebra.svd(t::Tensor, left; lefttags = "Link,u", righttags = "Link,v",
        maxdim = nothing, cutoff = nothing, mindim = nothing, matrix_svd = robust_svd,
        randomized::Bool = false, rng = nothing)
    return factorize_small_on_cpu(t, left) do t
        F = block_svd(t, left, svd_rank(maxdim, cutoff, mindim), matrix_svd; randomized, maxdim, cutoff, rng)
        svd_tensors(F, bond(F; tags = lefttags), bond(F; tags = righttags))
    end
end

function TI.truncated_svd(t::Tensor, left; trunc::TI.TruncationStrategy,
        matrix_svd = robust_svd, randomized::Bool = false, rng = nothing)
    return factorize_small_on_cpu(t, left) do t
        F = block_svd(t, left, s -> (TI.kept_count(s, trunc), 0.0), matrix_svd; randomized, maxdim = trunc.maxdim, trunc, rng)
        svd_tensors(F, bond(F; tags = "Link,u"), bond(F; tags = "Link,v"))
    end
end

function TI.factorize_svd(t::Tensor, left; ortho = "left", tags = "Link,fact",
        maxdim = nothing, cutoff = nothing, mindim = nothing, matrix_svd = robust_svd,
        randomized::Bool = false, rng = nothing)
    ortho in ("left", "right", "none") || throw(ArgumentError("ortho must be \"left\", \"right\" or \"none\", got $(repr(ortho))."))
    return factorize_small_on_cpu(t, left) do t
        rank = svd_rank(maxdim, cutoff, mindim)
        split_svd(t, left, ortho, tags, rank, matrix_svd; randomized, maxdim, cutoff, rng)
    end
end
function split_svd(t::Tensor, left, ortho, tags, rank, matrix_svd; randomized = false, maxdim = nothing, kwargs...)
    if isnothing(t.layout) && matrix_svd === robust_svd && is_blas_vector(t.data)
        rows = row_legs(t, left)
        cols = TI.uniqueinds(t, rows)
        if !(randomized && TI.sketch_eligible(TI.dim(rows), TI.dim(cols), maxdim))
            x = permuted_data(t, Index[rows; cols])
            L, R, S, k, err = on_data(x -> svd_factors(reshape(x, TI.dim(rows), :), ortho, rank), x)
            l = Index(k; tags = something(tags, "Link,fact"))
            r = TI.sim(l)
            return Tensor(L, push!(rows, l), nothing), Tensor(R, pushfirst!(cols, l), nothing), Tensor(S, Index[l, r], nothing), err
        end
    end
    F = block_svd(t, left, rank, matrix_svd; measure_error = true, randomized, maxdim, kwargs...)
    l = bond(F; tags = something(tags, "Link,fact"))
    weight(s) = ortho == "none" ? sqrt.(s) : s
    L = ortho == "left" ? F.U : similar_blocks(F.U, [U .* transpose(weight(s)) for (U, s) in zip(F.U.matrices, F.s)])
    R = ortho == "right" ? F.Vt : similar_blocks(F.Vt, [weight(s) .* Vt for (Vt, s) in zip(F.Vt.matrices, F.s)])
    S = tensor_of_blocks(similar_blocks(F.U, map(diagonal_matrix, F.s)), (TI.dag(l),), (TI.sim(l),))
    return tensor_of_blocks(L, F.rows, (l,)), tensor_of_blocks(R, (TI.dag(l),), F.cols), S, F.err
end

# Extract R before turning the packed Householder vectors into Q. Only
# the first k columns are needed for the thin Q, even for a wide split.
function packed_qr!(A)
    _, τ = LinearAlgebra.LAPACK.geqrf!(A)
    m, n = size(A)
    if m < n
        Q = A[:, 1:m]
        R = LinearAlgebra.triu!(A)
    else
        R = upper_factor(A)
        Q = A
    end
    LinearAlgebra.LAPACK.orgqr!(Q, τ)
    return Q, R
end

function upper_factor(A::Matrix)
    m, n = size(A)
    R = similar(A, n, n)
    for j in 1:n
        copyto!(R, (j - 1) * n + 1, A, (j - 1) * m + 1, j)
        @inbounds for i in (j + 1):n
            R[i, j] = zero(eltype(R))
        end
    end
    return R
end

# LAPACK's compact WY path wins on medium and strongly rectangular
# problems. Small panels and large near-square splits benefit from
# generating Q directly and avoiding a separate matrix for the identity.
function matrix_qr_factors(M::Matrix{T}) where {T <: LinearAlgebra.BlasFloat}
    m, n = size(M)
    k = min(m, n)
    if max(m, n) <= 48 || (n <= 16 && m >= n) ||
            (k >= (T <: Complex ? 256 : 384) && max(m, n) <= 2 * k)
        return packed_qr!(copy(M))
    end
    return generic_qr(M)
end

function TI.isometric_split(M, qr_factors = matrix_qr_factors)
    m, n = size(M)
    m > n && return qr_factors(M)
    Q = similar(M, m, m)
    copyto!(Q, I)
    # A dense reshape may alias the input tensor.
    return Q, copy(M)
end

matrix_qr_factors(M) = generic_qr(M)

# The compact WY path makes many small BLAS calls. OpenBLAS can take a lock in each, so that they hold
# each other up when several blocks are factorised at once.
function concurrent_qr_factors(M)
    k = min(size(M)...)
    return k <= 64 || max(size(M)...) <= 2k ? packed_qr!(copy(M)) : matrix_qr_factors(M)
end
function generic_qr(M)
    F = LinearAlgebra.qr(M)
    k = min(size(F.factors)...)
    return thin_q(F, k), LinearAlgebra.triu!(F.factors[1:k, :])
end

function LinearAlgebra.qr(t::Tensor, left; tags = "Link,qr", matrix_qr = matrix_qr_factors)
    return factorize_small_on_cpu(t -> split_qr(t, left, tags, matrix_qr), t, left)
end
function split_qr(t::Tensor, left, tags, matrix_qr)
    rows = row_legs(t, left)
    cols = TI.uniqueinds(t, rows)
    if isnothing(t.layout)
        Q, R = matrix_qr(TI.matrix(t, rows, cols))
        q = Index(size(Q, 2); tags)
        return Tensor(vec(plain(Q)), push!(rows, q)), Tensor(vec(plain(R)), pushfirst!(cols, q))
    end
    B = blocks_of(t, rows, cols)
    factors = factor_blocks(matrix_qr, B.matrices)
    Q, R = similar_blocks(B, first.(factors)), similar_blocks(B, last.(factors))
    q = bond(Q, size.(Q.matrices, 2); tags)
    return tensor_of_blocks(Q, rows, (q,)), tensor_of_blocks(R, (TI.dag(q),), cols)
end

# t = L R with the bond's weights on R (`ortho = "left"`) or L (`"right"`), truncated if asked to.
function LinearAlgebra.factorize(t::Tensor, left...; ortho = "left", tags = "Link,fact", maxdim = nothing, cutoff = nothing, matrix_qr = TI.isometric_split, kwargs...)
    rows = row_legs(t, flatten_legs(left...))
    if !isnothing(maxdim) || !isnothing(cutoff) || !(ortho in ("left", "right"))
        L, R, _, _ = TI.factorize_svd(t, rows; ortho, tags, maxdim, cutoff, kwargs...)
        return L, R
    end
    ortho == "left" && return LinearAlgebra.qr(t, rows; tags, matrix_qr)
    Q, L = LinearAlgebra.qr(t, TI.uniqueinds(t, rows); tags, matrix_qr)
    return L, Q
end

# The exponential of an operator, as a matrix from the unprimed legs to the primed ones.
function Base.exp(t::Tensor)
    cols = TI.inds(t; plev = 0)
    rows = t.legs[leg_positions(t, Index[TI.prime(cols); cols])[eachindex(cols)]]
    B = blocks_of(t, rows, cols)
    return tensor_of_blocks(similar_blocks(B, map(LinearAlgebra.exp, B.matrices)), rows, cols)
end

thin_q(F, k) = convert(TI.storage_family(typeof(F.factors)), F.Q)[:, 1:k]
thin_q(F::LinearAlgebra.QRCompactWY{<:Any, <:Matrix}, k) = Matrix(F.Q)

# M[l, r] = Σₖ U[l, k] D[k] conj(U[r, k]) for a Hermitian matrix, by decreasing magnitude within each
# charge. `U` carries the legs `right` with the arrows of `left`, and `D` the bond k′ then k.
function LinearAlgebra.eigen(t::Tensor, left, right; ishermitian::Bool = false, cutoff::Nothing = nothing)
    ishermitian || throw(ArgumentError("Only Hermitian eigendecompositions are supported."))
    legs = t.legs[leg_positions(t, Index[legs_of(left); legs_of(right)])]
    n = length(legs) ÷ 2
    rows, cols = legs[1:n], legs[(n + 1):end]
    B = blocks_of(t, rows, cols)
    factors = map(B.matrices) do M
        λ, W = LinearAlgebra.eigen(LinearAlgebra.Hermitian(M))
        order = sortperm(TI.to_cpu(λ); by = abs, rev = true)
        diagonal_matrix(λ[order]), W[:, order]
    end
    D, U = similar_blocks(B, first.(factors)), similar_blocks(B, last.(factors))
    k = bond(U, size.(U.matrices, 2); tags = "Link,eigen")
    return tensor_of_blocks(D, (TI.dag(TI.prime(k)),), (k,)), tensor_of_blocks(U, TI.dag(cols), (k,))
end
function LinearAlgebra.eigen(t::Tensor; kwargs...)
    right = TI.inds(t; plev = 0)
    return LinearAlgebra.eigen(t, TI.prime(right), right; kwargs...)
end

# Large eigenproblems on a device stay there; small ones are faster on the CPU.
function TI.eigen_input(t::Tensor, T)
    TI.batched_device(t.data) && maximum(leg_dims(t.legs)) >= DEVICE_EIGEN_MINDIM && return with_data(t, convert.(T, t.data))
    return TI.to_cpu(t, T)
end
