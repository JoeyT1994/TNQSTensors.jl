is_identity(p) = all(k -> @inbounds(p[k] == k), eachindex(p))

# The entries of `src`, of dimensions `dims`, with leg `p[k]` moved to position `k`.
# Keep swaps of adjacent groups of axes on flat device storage.
function permute(src::AbstractVector, dims, p)
    swap = TI.batched_device(src) ? adjacent_swap(dims, p) : nothing
    if !isnothing(swap)
        run, nx, ny, _ = swap
        return device_swap!(similar(src), src, run, nx, ny)
    end
    return vec(permutedims(reshape(src, dims...), p))
end
device_swap!(dst, src, run, nx, ny) = linear_swap!(dst, src, run, nx, ny)
function linear_swap!(dst, src, run, nx, ny)
    I = device_index_type(length(src))
    TI.parallel_for(swap_entry!, src, length(src), dst, src, I(run), I(nx), I(ny))
    return dst
end
@inline function swap_entry!(k, dst, src, run::I, nx, ny) where {I}
    j, r = divrem(I(k) - one(I), run)
    j, y = divrem(j, ny)
    b, x = divrem(j, nx)
    @inbounds dst[k] = src[((b * ny + y) * nx + x) * run + r + one(I)]
    return
end

permute(src::Vector, dims, p) = permute!(similar(src), src, dims, p)

# Give each worker at least 2 MiB of output to amortize task scheduling.
const RUN_CHUNK_BYTES = 2 * 1024^2
function run_workers(src)
    return min(Threads.nthreads(), sizeof(src) ÷ RUN_CHUNK_BYTES)
end

# On the CPU, with the rank a run-time value: legs that stay adjacent are fused, and the loop runs
# over blocks spanned by the leading output leg and the leg with unit stride in the input. `dst` can be a
# longer buffer.
function permute!(dst::Vector{T}, src::Vector{T}, dims::Vector{Int}, p::Vector{Int}) where {T}
    length(dst) >= length(src) == prod(dims; init = 1) || throw(DimensionMismatch("Wrong number of entries."))
    swap = adjacent_swap(dims, p)
    # Stream long runs and large copies. A swap with no leading run
    # still needs the tiled transpose or short-stride kernel.
    if !isnothing(swap) && first(swap) < 32 && (first(swap) == 1 || run_workers(src) < 2)
        return swap_groups!(dst, src, swap...)
    end
    strides = cumprod([1; dims])
    ds, ss = Int[], Int[]       # dimensions and input strides of the fused output legs
    for i in p
        dims[i] == 1 && continue
        if !isempty(ds) && strides[i] == ss[end] * ds[end]
            ds[end] *= dims[i]
        else
            push!(ds, dims[i])
            push!(ss, strides[i])
        end
    end
    length(ds) <= 1 && return copyto!(dst, 1, src, 1, length(src))
    # the output leg that is contiguous in the input, brought next to the leading one
    outs = cumprod([1; ds])
    u = something(findfirst(==(1), ss), 1)
    if u == 1
        return permute_runs!(dst, src, ds, ss)
    end
    others = [k for k in 2:length(ds) if k != u]
    outer_loop!(dst, src, ds[1], ss[1], ds[u], outs[u], ds[others], ss[others], outs[others])
    return dst
end

# Recognize (leading, x, y, batches) -> (leading, y, x, batches).
# Each group can span several legs. No stride vectors or counters are needed.
function adjacent_swap(dims, p)
    lo = findfirst(i -> p[i] != i, eachindex(p))
    isnothing(lo) && return nothing
    mid = p[lo]
    hi = findlast(i -> p[i] != i, eachindex(p))
    # The first run must be mid:hi, followed by lo:mid-1.
    for i in lo:hi
        expected = mid + i - lo
        p[i] == (expected <= hi ? expected : expected - (hi-lo+1)) || return nothing
    end
    span(i, j) = prod(k -> dims[k], i:j; init = 1)
    return span(1, lo - 1), span(lo, mid - 1), span(mid, hi), span(hi + 1, length(p))
end

function swap_groups!(dst, src, run, nx, ny, batches)
    if run == 1
        # A short, strided input such as the physical leg of an MPS.
        if nx <= 4
            for b in 0:(batches-1), x in 0:(nx-1)
                o = (b * nx + x) * ny
                i = b * nx * ny + x
                @inbounds @simd for y in 1:ny
                    dst[o + y] = src[i + (y-1) * nx + 1]
                end
            end
        else
            outer_loop!(dst, src, ny, nx, nx, ny, (batches,), (nx*ny,), (nx*ny,))
        end
        return dst
    end
    # Copy contiguous runs in output order, blocking the two swapped axes.
    tile = PERMUTE_TILE
    for b in 0:(batches-1), x0 in 0:tile:(nx-1), y0 in 0:tile:(ny-1)
        base = b * nx * ny
        for x in x0:min(x0+tile-1,nx-1), y in y0:min(y0+tile-1,ny-1)
            copy_run!(dst, (base + x*ny + y)*run, src, (base + y*nx + x)*run, run)
        end
    end
    return dst
end

# The leading output leg is contiguous in the input too: copy runs.
function permute_runs!(dst, src, ds, ss)
    runs = length(src) ÷ ds[1]
    parts = min(run_workers(src), runs)
    if parts < 2
        copy_runs!(dst, src, ds, ss, 0, runs)
    else
        TI.threaded_slices(parts) do j
            copy_runs!(dst, src, ds, ss, (j-1)*runs ÷ parts, j*runs ÷ parts)
        end
    end
    return dst
end

# Each worker owns a contiguous range of output runs. Decode its initial
# input offset just once, then advance the mixed-radix counter as usual.
function copy_runs!(dst, src, ds, ss, start, stop)
    n = ds[1]
    counter = zeros(Int, length(ds))
    offset = 0
    r = start
    for k in 2:length(ds)
        r == 0 && break
        r, counter[k] = divrem(r, ds[k])
        offset += ss[k] * counter[k]
    end
    for o in (start*n):n:(stop*n - 1)
        copy_run!(dst, o, src, offset, n)
        k = 2
        @inbounds while k <= length(ds)
            counter[k] += 1
            offset += ss[k]
            counter[k] < ds[k] && break
            offset -= ss[k] * ds[k]
            counter[k] = 0
            k += 1
        end
    end
    return dst
end

@inline function copy_run!(dst, o, src, i, n)
    n >= 32 && return copyto!(dst, o + 1, src, i + 1, n)
    @inbounds @simd for k in 1:n
        dst[o + k] = src[i + k]
    end
    return dst
end

# Transposes of (n1, n2) blocks, over every position of the other legs. Tiles keep both the reads
# and the writes of a large block in the cache.
const PERMUTE_TILE = 16
function outer_loop!(dst, src, n1, s1, n2, o2, ds, ss, os)
    counter = zeros(Int, length(ds))
    i, o = 0, 0
    for _ in 1:prod(ds; init = 1)
        for b0 in 0:PERMUTE_TILE:(n2 - 1), a0 in 0:PERMUTE_TILE:(n1 - 1)
            for b in b0:min(b0 + PERMUTE_TILE, n2) - 1
                @inbounds @simd for a in a0:min(a0 + PERMUTE_TILE, n1) - 1
                    dst[o + b * o2 + a + 1] = src[i + a * s1 + b + 1]
                end
            end
        end
        k = 1
        @inbounds while k <= length(ds)
            counter[k] += 1
            i += ss[k]
            o += os[k]
            counter[k] < ds[k] && break
            i -= ss[k] * ds[k]
            o -= os[k] * ds[k]
            counter[k] = 0
            k += 1
        end
    end
    return dst
end

# Whether positions `p` are the run starting at `first`.
isrun(p, first) = all(k -> @inbounds(p[k] == first + k - 1), eachindex(p))

# Two independent packing buffers and reusable host metadata. They never
# become part of a result. The kernel workspace is task-local and weakly held
# between calls, so the GC can reclaim it even for long-lived tasks.
struct DenseScratch{T}
    positions::NTuple{4, Vector{Int}}
    permutation::Vector{Int}
    dims::Vector{Int}
    buffers::Vector{Vector{T}}
end
dense_scratch(x, y) = nothing
function dense_scratch(::Vector{T}, ::Vector{T}) where {T <: LinearAlgebra.BlasFloat}
    pool = TI.reusable_workspace()
    scratch = get(pool, :dense_pack, nothing)
    if !(scratch isa DenseScratch{T})
        scratch = pool[:dense_pack] = DenseScratch(ntuple(_ -> Int[], 4), Int[], Int[], [T[], T[]])
    end
    return scratch::DenseScratch{T}
end

# Keep spare capacity for changing small operands only. A large pack should
# release its storage when the next product needs a different size.
const RESIZE_PACK_BYTES = 2 * 1024^2

# One operand as a matrix with its contracted legs `c` on one side and the free legs `f` on the
# other. Returns the data and whether the contracted legs come first. Copies only if they must move.
function operand(data, legs, c, f, slot, scratch)
    n = length(c)
    isrun(c, 1) && isrun(f, n + 1) && return data, true
    isrun(f, 1) && isrun(c, length(f) + 1) && return data, false
    first_side = !isempty(c) && c[1] == 1       # keep the leading leg in place
    left, right = first_side ? (c, f) : (f, c)
    if isnothing(scratch)
        return permute(data, leg_dims(legs), [left; right]), first_side
    end
    p = resize!(scratch.permutation, length(legs))
    copyto!(p, 1, left, 1, length(left))
    copyto!(p, length(left)+1, right, 1, length(right))
    dims = resize!(scratch.dims, length(legs))
    for i in eachindex(legs)
        dims[i] = legs[i].dim
    end
    dst = scratch.buffers[slot]
    if length(dst) != length(data)
        # Before Julia 1.11, reshape for BLAS can leave a vector shared
        # and prevent subsequent resizing.
        if VERSION >= v"1.11" && max(sizeof(dst), sizeof(data)) <= RESIZE_PACK_BYTES
            resize!(dst, length(data))
        else
            dst = scratch.buffers[slot] = similar(data)
        end
    end
    return permute!(dst, data, dims, p), first_side
end
needs_copy(c, f) = !((isrun(c, 1) && isrun(f, length(c) + 1)) || (isrun(f, 1) && isrun(c, length(f) + 1)))

# The places of the contracted (c) and free (f) legs of two tensors
function match_legs(as::Vector{Index}, bs::Vector{Index}, scratch = nothing)
    ca, fa, cb, fb = isnothing(scratch) ? ntuple(_ -> Int[], 4) : map(empty!, scratch.positions)
    for (k, i) in enumerate(as)
        m = findfirst(==(i), bs)
        isnothing(m) ? push!(fa, k) : (push!(ca, k); push!(cb, m))
    end
    for m in eachindex(bs)
        m in cb || push!(fb, m)
    end
    return ca, fa, cb, fb
end

function Base.:*(a::Tensor, b::Tensor)
    # a tensor without legs is a number, which can be on the CPU when the other one is not
    isempty(a.legs) && return b * TI.scalar(a)
    isempty(b.legs) && return a * TI.scalar(b)
    if isnothing(a.layout) && isnothing(b.layout)
        return dense_product(a.data, a.legs, b.data, b.legs)
    end
    if a.data isa Vector && b.data isa Vector && !isnothing(a.layout) && !isnothing(b.layout)
        q = grouped_legs(a.legs, b.legs)
        q > 0 && return grouped_blocks(a, b, a.layout, b.layout, q)
    end
    ca, fa, cb, fb = match_legs(a.legs, b.legs)
    return contract_blocks(a, ca, fa, b, cb, fb)
end

# Count a shared suffix/prefix without constructing four position vectors.
# Any other shared leg invalidates this path, even when the suffix matches.
function grouped_legs(as, bs)
    n = 0
    @inbounds for i in eachindex(as)
        j = findfirst(==(as[i]), bs)
        if isnothing(j)
            n == 0 || return -1
        else
            n += 1
            j == n || return -1
            as[i].dim == bs[j].dim || throw(DimensionMismatch("Contracted index dimensions differ."))
        end
    end
    return n
end

include("direct.jl")

# Specialize once on storage, independent of rank and leg sizes.
function dense_product(x::AbstractVector{T}, as, y::AbstractVector{S}, bs) where {T, S}
    q = grouped_legs(as, bs)
    if q >= 0
        m = length(as) - q
        legs = Vector{Index}(undef, m + length(bs) - q)
        copyto!(legs, 1, as, 1, m)
        copyto!(legs, m + 1, bs, q + 1, length(bs) - q)
        n = 1
        @inbounds for j in 1:q
            n *= bs[j].dim
        end
        R = promote_type(T, S)
        data = multiply(in_type(R, x), false, in_type(R, y), true, length(x) ÷ n, n, length(y) ÷ n)
        return Tensor(data, legs, nothing)
    end
    scratch = dense_scratch(x, y)
    ca, fa, cb, fb = match_legs(as, bs, scratch)
    n = 1
    for j in eachindex(ca)
        d = as[ca[j]].dim
        d == bs[cb[j]].dim || throw(DimensionMismatch("Contracted index dimensions differ."))
        n *= d
    end
    legs = Vector{Index}(undef, length(fa) + length(fb))
    for i in eachindex(fa)
        legs[i] = as[fa[i]]
    end
    for i in eachindex(fb)
        legs[length(fa) + i] = bs[fb[i]]
    end
    m, k = length(x) ÷ n, length(y) ÷ n
    if T === S && T <: LinearAlgebra.BlasFloat && TI.batched_device(x) && TI.batched_device(y) &&
            use_direct(m, n, k, ca, fa, cb, fb)
        data = direct_product(x, as, ca, fa, y, bs, cb, fb, m, n, k)
        return Tensor(data, legs, nothing)
    end
    # The shared axes currently follow A. Following B instead always
    # requires packing A, and only helps if B then needs no packing.
    if !issorted(cb) && (needs_copy(ca, fa) || length(y) > length(x))
        if isrun(fb, 1) || isrun(fb, length(cb) + 1)
            # The shared positions in B form a consecutive range. Use
            # them directly as the inverse permutation of A's positions.
            offset = isrun(fb, 1) ? length(fb) : 0
            tmp = isnothing(scratch) ? similar(ca) : resize!(scratch.permutation, length(ca))
            for i in eachindex(cb)
                tmp[cb[i] - offset] = ca[i]
                cb[i] = i + offset
            end
            copyto!(ca, tmp)
        end
    end
    A, a_first = operand(x, as, ca, fa, 1, scratch)
    B, b_first = operand(y, bs, cb, fb, 2, scratch)
    R = promote_type(T, S)
    data = multiply(in_type(R, A), a_first, in_type(R, B), b_first, m, n, k)
    return Tensor(data, legs, nothing)
end

# Layouts in the same symmetry for two tensors of which one, or both, can be dense
function common_layouts(as, la, bs, lb)
    symmetry = isnothing(la) ? (isnothing(lb) ? U1 : lb.symmetry) : la.symmetry
    return isnothing(la) ? layout(as, symmetry) : la, isnothing(lb) ? layout(bs, symmetry) : lb
end
function check_arrows(as, la::Layout, ca, bs, lb::Layout, cb)
    for (i, j) in zip(ca, cb)
        (sa, outa), (sb, outb) = la.kinds[i], lb.kinds[j]
        sa == sb || throw(DimensionMismatch("Cannot contract $(as[i]) with $(bs[j]): their charges differ."))
        outa != outb || all(==(NEUTRAL), sa.charges) ||
            throw(ArgumentError("Cannot contract $(as[i]) with $(bs[j]): their arrows agree. Take the dag of one side."))
    end
    return
end

# Layouts fix the charge sectors and arrows, independent of the index ids
# and values. For a shared suffix/prefix the split alone fixes the fusions.
const GROUPED_BLOCKS = Dict{Tuple{Layout, Layout, Int}, Tuple{Layout, Fusion, Fusion, Fusion}}()

function grouped_blocks(a, b, la::Layout, lb::Layout, q)
    m = length(a.legs) - q
    legs = Vector{Index}(undef, m + length(b.legs) - q)
    copyto!(legs, 1, a.legs, 1, m)
    copyto!(legs, m + 1, b.legs, q + 1, length(b.legs) - q)
    plans = plan!(GROUPED_BLOCKS, (la, lb, q), MAX_LAYOUTS) do
        check_arrows(a.legs, la, m+1:m+q, b.legs, lb, 1:q)
        block_fusions(la, collect(eachindex(a.legs)), lb, collect(eachindex(b.legs)), legs, m, q)
    end
    return contract_fused(a.data, b.data, legs, plans...)
end

function block_fusions(la, pa, lb, pb, legs, m, q)
    lc = layout(legs, la.symmetry)
    # The columns of B are those of the result, which so needs no signs.
    A, B = fusion(la, pa, m), fusion(lb, pb, q; ordered = true)
    C = fusion(lc, collect(eachindex(legs)), m; ordered = true)
    return lc, A, B, C
end

function contract_blocks(a::Tensor, ca, fa, b::Tensor, cb, fb, multiply! = multiply_blocks!)
    la, lb = common_layouts(a.legs, a.layout, b.legs, b.layout)
    check_arrows(a.legs, la, ca, b.legs, lb, cb)
    if length(a) < length(b) && !issorted(cb)       # keep the order of the larger operand
        order = sortperm(cb)
        ca, cb = ca[order], cb[order]
    end
    legs = Index[a.legs[fa]; b.legs[fb]]
    plans = block_fusions(la, [fa; ca], lb, [cb; fb], legs, length(fa), length(cb))
    return contract_fused(a.data, b.data, legs, plans..., multiply!)
end

function contract_fused(a::AbstractVector, b::AbstractVector, legs, lc, A, B, C, multiply! = multiply_blocks!)
    T = promote_type(eltype(a), eltype(b))
    # Only the result leaves this function, so the matrices can live in pooled buffers.
    x = as_matrices(in_type(T, a), A, n -> pooled(a, T, n, 1))
    y = as_matrices(in_type(T, b), B, n -> pooled(a, T, n, 2))
    out = result_vector(a, T, lc.length)
    if C.copies.identity
        multiply!(out, C, x, A, y, B)
    else
        to_a!(out, multiply!(pooled(a, T, lc.length, 3), C, x, A, y, B), C.copies)
    end
    return Tensor(out, legs, any(TI.isgraded, legs) ? lc : nothing)
end

# A buffer of at least `n` entries, kept in the kernel workspace if one is open and on the CPU in that of
# the task otherwise, which a GC can free.
function pooled(ref::AbstractVector, ::Type{T}, n, slot) where {T}
    pool = ref isa Vector ? TI.reusable_workspace() : TI.kernel_workspace()
    isnothing(pool) && return similar(ref, T, n)
    key = (:blocks, slot, TI.device_key(ref), T)
    buffer = get(pool, key, nothing)
    if isnothing(buffer) || length(buffer) < n
        buffer = pool[key] = similar(ref, T, n)
    end
    return buffer
end

# The entries of a tensor as the matrices of a fusion, one after another, and back.
as_matrices(data, F::Fusion, buffer = n -> similar(data, n)) = F.copies.identity ? data : to_b!(buffer(length(data)), data, F.copies)
from_matrices(data, F::Fusion) = F.copies.identity ? data : to_a!(similar(data), data, F.copies)
charge_position(F::Fusion, c) = (r = searchsorted(F.charges, c); isempty(r) ? 0 : first(r))

function multiply_blocks!(data::AbstractVector{T}, C::Fusion, a::AbstractVector{T}, A::Fusion, b::AbstractVector{T}, B::Fusion) where {T}
    TI.batched_device(data) && return multiply_on_device!(data, C, a, A, b, B)
    if T <: LinearAlgebra.BlasFloat && data isa Vector && a isa Vector && b isa Vector
        return multiply_cpu!(data, C, a, A, b, B)
    end
    for (k, c) in enumerate(C.charges)
        i, j = charge_position(A, c), charge_position(B, c)
        if i == 0 || j == 0
            fill!(view(data, (C.offsets[k] + 1):C.offsets[k + 1]), 0)
        else
            block_product!(data, C.offsets[k], a, A.offsets[i], b, B.offsets[j], C.sizes[k]..., A.sizes[i][2])
        end
    end
    return data
end

# The offsets in each product refer to disjoint output blocks. A missing
# input charge has zero reduction length and still needs an output block.
struct CPUProducts
    blocks::Vector{NTuple{6, Int}}
    remaining_work::Int
end

function cpu_products(C, A, B)
    blocks = NTuple{6, Int}[]
    for (p, c) in enumerate(C.charges)
        i, j = charge_position(A, c), charge_position(B, c)
        m, k = C.sizes[p]
        if i == 0 || j == 0
            push!(blocks, (C.offsets[p], 0, 0, m, k, 0))
        else
            push!(blocks, (C.offsets[p], A.offsets[i], B.offsets[j], m, k, A.sizes[i][2]))
        end
    end
    work(b) = b[4] * b[5] * b[6]
    sort!(blocks; by = work, rev = true)
    # The largest product must run in full on one worker. Only the
    # remaining work can benefit from spawning additional tasks.
    return CPUProducts(blocks, sum(i -> work(blocks[i]), 2:length(blocks); init = 0))
end

function cpu_slice!(data, a, b, blocks, first, step)
    for p in first:step:length(blocks)
        co, ao, bo, m, k, n = blocks[p]
        if iszero(n)
            fill!(view(data, co+1:co+m*k), 0)
        else
            block_product!(data, co, a, ao, b, bo, m, k, n)
        end
    end
    return data
end

function multiply_cpu!(data::Vector{T}, C, a, A, b, B) where {T}
    plan = plan!(() -> cpu_products(C, A, B), C.products, (:cpu, A, B))::CPUProducts
    blocks = plan.blocks
    # Budget 2^19 real multiply-adds per additional Julia worker. Leave
    # fine-grained products and multithreaded BLAS on the calling task.
    grain = T <: Complex ? 2^17 : 2^19
    workers = min(Threads.nthreads(), length(blocks), 1 + plan.remaining_work ÷ grain)
    if workers < 2 || LinearAlgebra.BLAS.get_num_threads() != 1
        return cpu_slice!(data, a, b, blocks, 1, 1)
    end
    # Distribute large blocks first, then assign the next largest to the
    # worker that started with the smallest share.
    function run(j)
        cpu_slice!(data, a, b, blocks, j, 2workers)
        cpu_slice!(data, a, b, blocks, 2workers + 1 - j, 2workers)
    end
    @sync begin
        for j in 2:workers
            Threads.@spawn run(j)
        end
        run(1)
    end
    return data
end

# On a device every BLAS call has a fixed cost, so all small products share one call in which each entry of
# the result is a sum of its own. Column p of their table holds how many entries come before product p, the
# offsets of the three matrices, m and n.
const DEVICE_SUM_LENGTH = 256
const DEVICE_SUM_WORK = 2^18
function multiply_on_device!(data::AbstractVector{T}, C::Fusion, a, A::Fusion, b, B::Fusion) where {T}
    table, entries, large = plan!(() -> device_products(C, A, B, data), C.products, (TI.device_key(data), A, B))
    TI.parallel_for(sum_entry!, data, entries, data, a, b, table)
    part(x, o, m, n) = reshape(view(x, (o + 1):(o + m * n)), m, n)
    for (o, i, j, m, k, n) in large
        TI.matrix_mul!(part(data, o, m, k), part(a, i, m, n), part(b, j, n, k))
    end
    return data
end
function device_products(C::Fusion, A::Fusion, B::Fusion, ref)
    small, large = NTuple{6, Int}[], NTuple{6, Int}[]
    entries = 0
    for (p, c) in enumerate(C.charges)
        i, j = charge_position(A, c), charge_position(B, c)
        m, k = C.sizes[p]
        n = i == 0 || j == 0 ? 0 : A.sizes[i][2]        # without a term the entry is zero
        if n <= DEVICE_SUM_LENGTH && m * k * n <= DEVICE_SUM_WORK
            push!(small, (entries, C.offsets[p], n == 0 ? 0 : A.offsets[i], n == 0 ? 0 : B.offsets[j], m, n))
            entries += m * k
        else
            push!(large, (C.offsets[p], A.offsets[i], B.offsets[j], m, k, n))
        end
    end
    # A small product can sit after a large block in any of the three tensors.
    I = device_index_type(max(A.offsets[end], B.offsets[end], C.offsets[end]))
    table = I[small[p][r] for r in 1:6, p in eachindex(small)]
    return copyto!(similar(ref, I, size(table)), table), entries, large
end
@inline function sum_entry!(e, c, a, b, table)
    I = eltype(table)
    @inbounds begin
        p = block_of(e, table)
        rest = (e % I) - one(I) - table[1, p]
        m, n = table[5, p], table[6, p]
        column, row = divrem(rest, m)
        i, j = table[3, p] + row + one(I), table[4, p] + column * n
        x = zero(eltype(c))
        for l in one(I):n
            x += a[i] * b[j + l]
            i += m
        end
        c[table[2, p] + rest + one(I)] = x
    end
    return
end

# c[m×k] = a[m×n] b[n×k], each starting after its offset. BLAS costs more than the smallest products.
function block_product!(c, co, a, ao, b, bo, m, k, n)
    part(x, o, sizes...) = reshape(view(x, (o + 1):(o + prod(sizes))), sizes)
    LinearAlgebra.mul!(part(c, co, m, k), part(a, ao, m, n), part(b, bo, n, k))
    return
end
function block_product!(c::Vector{T}, co, a::Vector{T}, ao, b::Vector{T}, bo, m, k, n) where {T <: LinearAlgebra.BlasFloat}
    if m * k * n > 200
        part(x, o, sizes...) = reshape(view(x, (o + 1):(o + prod(sizes))), sizes)
        LinearAlgebra.BLAS.gemm!('N', 'N', one(T), part(a, ao, m, n), part(b, bo, n, k), zero(T), part(c, co, m, k))
        return
    end
    @inbounds for j in 0:(k - 1)
        for i in 1:m
            c[co + j * m + i] = zero(T)
        end
        for l in 0:(n - 1)
            x = b[bo + j * n + l + 1]
            @simd for i in 1:m
                c[co + j * m + i] += a[ao + l * m + i] * x
            end
        end
    end
    return
end

in_type(::Type{T}, A::AbstractArray{T}) where {T} = A
in_type(::Type{T}, A::AbstractArray) where {T} = convert.(T, A)

# The product of an m×n and an n×k matrix, each stored transposed if its contracted side comes first
# (for the left operand) or last (for the right).
function multiply(A::AbstractVector{T}, a_first::Bool, B::AbstractVector{T}, b_first::Bool, m, n, k) where {T}
    data = result_vector(A, T, m * k)
    C = reshape(data, m, k)
    MA = a_first ? reshape(A, n, m) : reshape(A, m, n)
    MB = b_first ? reshape(B, n, k) : reshape(B, k, n)
    matmul!(C, a_first, MA, !b_first, MB)
    return data
end

# Divide the longer output axis. Each task writes a separate slab and
# reduces over the entire shared dimension, so no partial sums are needed.
function matmul!(C::Matrix{T}, ta::Bool, A::Matrix{T}, tb::Bool, B::Matrix{T}) where {T <: LinearAlgebra.BlasFloat}
    m, k = size(C)
    n = size(A, ta ? 1 : 2)
    # Require enough work and at least 64 rows or columns per task.
    grain = T <: Complex ? 2^21 : 2^23
    workers = min(Threads.nthreads(), max(m, k) ÷ 64, length(C) * n ÷ grain)
    if workers < 2 || LinearAlgebra.BLAS.get_num_threads() != 1
        return LinearAlgebra.BLAS.gemm!(ta ? 'T' : 'N', tb ? 'T' : 'N', one(T), A, B, zero(T), C)
    end
    TI.threaded_slices(workers) do j
        width = max(m, k)
        r = ((j-1)*width ÷ workers + 1):(j*width ÷ workers)
        if m > k
            x = ta ? view(A, :, r) : view(A, r, :)
            LinearAlgebra.BLAS.gemm!(ta ? 'T' : 'N', tb ? 'T' : 'N', one(T), x, B, zero(T), view(C, r, :))
        else
            y = tb ? view(B, r, :) : view(B, :, r)
            LinearAlgebra.BLAS.gemm!(ta ? 'T' : 'N', tb ? 'T' : 'N', one(T), A, y, zero(T), view(C, :, r))
        end
    end
    return C
end
function matmul!(C, ta::Bool, A, tb::Bool, B)
    ta && tb && return LinearAlgebra.mul!(C, transpose(A), transpose(B))
    ta && return LinearAlgebra.mul!(C, transpose(A), B)
    tb && return LinearAlgebra.mul!(C, A, transpose(B))
    return LinearAlgebra.mul!(C, A, B)
end

# Contract a list, in the order of `sequence` (nested positions) or else from left to right.
function TI.contract(ts::AbstractVector; sequence = nothing, product = *)
    isempty(ts) && throw(ArgumentError("Nothing to contract."))
    isnothing(sequence) && return first(contract_nested(product, ts, eachindex(ts)))
    seen = falses(length(ts))
    mark_leaves!(seen, sequence) && all(seen) ||
        throw(ArgumentError("The sequence $sequence does not contain each of the $(length(ts)) tensors once."))
    return first(contract_nested(product, ts, sequence))
end
mark_leaves!(seen, k::Integer) = checkbounds(Bool, seen, k) && !seen[k] && (seen[k] = true)
mark_leaves!(seen, seq) = !isempty(seq) && all(s -> mark_leaves!(seen, s), seq)

# The contraction of `seq`, and whether its storage was made here, so that nothing else refers to it.
# Such an intermediate result is used once. Its storage then serves the next one of the same size.
contract_nested(product, ts, k::Integer) = (ts[k], false)
function contract_nested(product, ts, seq)
    acc, own_acc = contract_nested(product, ts, first(seq))
    for s in Iterators.drop(seq, 1)
        x, own_x = contract_nested(product, ts, s)
        result = product(acc, x)
        owned = owns_product(product, acc, x)
        if owned
            own_acc && recycle!(acc)
            own_x && x !== acc && recycle!(x)
        end
        acc, own_acc = result, owned
    end
    return acc, own_acc
end

# Only native multiplication of plain CPU vectors guarantees a fresh result
# without retaining its operands. A callback can keep an intermediate even
# when its return value does not alias either input.
owns_product(::typeof(*), a::Tensor, b::Tensor) = is_blas_vector(a.data) && is_blas_vector(b.data)
owns_product(product, a, b) = false

# Vectors to be used again, in the kernel workspace of the task. Small ones are cheaper to allocate, and
# there is a limit on how much memory may wait here.
struct FreeVectors{T}
    vectors::Vector{Vector{T}}
end
const RECYCLED_BYTES = (4096, 2^27)     # the smallest and the largest vector
const RECYCLED_COUNT = 64
const RECYCLED_TOTAL = 2^28
is_recycled(n, ::Type{T}) where {T} = first(RECYCLED_BYTES) <= n * sizeof(T) <= last(RECYCLED_BYTES)

recycle!(t::Tensor) = (is_blas_vector(t.data) && on_data(recycle!, t.data); nothing)
recycle!(x) = nothing
function recycle!(x::Vector{T}) where {T}
    is_recycled(length(x), T) || return
    pool = TI.reusable_workspace()
    free = get!(() -> FreeVectors{T}([]), pool, FreeVectors{T})::FreeVectors{T}
    push!(free.vectors, x)
    while length(free.vectors) > RECYCLED_COUNT || sum(sizeof, free.vectors) > RECYCLED_TOTAL
        popfirst!(free.vectors)
    end
    return
end

# A vector of n entries for a result, with arbitrary contents
result_vector(ref::AbstractVector, ::Type{T}, n) where {T} = similar(ref, T, n)
function result_vector(ref::Vector, ::Type{T}, n) where {T <: LinearAlgebra.BlasFloat}
    if is_recycled(n, T)
        free = get(TI.reusable_workspace(), FreeVectors{T}, nothing)
        if free isa FreeVectors{T}
            k = findlast(x -> length(x) == n, free.vectors)
            isnothing(k) || return popat!(free.vectors, k)
        end
    end
    return Vector{T}(undef, n)
end

# Apply an operator with legs (s′, s): contract its input legs s and relabel its outputs. On another
# operator, the input legs meet the outputs s′ of `t`.
function TI.apply(o::Tensor, t::Tensor; product = *)
    sites = Index[i for i in o.legs if TI.prime(i) in o.legs && i in t.legs]
    outs = TI.prime(sites)
    if any(in(t.legs), outs)
        inner_legs = TI.sim(sites)
        return product(TI.replaceinds(o, sites, inner_legs), TI.replaceinds(t, outs, inner_legs))
    end
    return TI.replaceinds(product(o, t), outs, sites)
end
