# Transpose a batch of rectangular panels directly. GPUArrays' generic
# permutation makes vec aliases of both operands, keeping their storage
# alive until GC even after an explicit release of the original arrays.
function N.device_swap!(dst::CuArray{T}, src::CuArray{T}, run, nx, ny) where {T <: BlasFloat}
    if run != 1 || min(nx, ny) <= 4
        return N.linear_swap!(dst, src, run, nx, ny)
    end
    isempty(src) && return dst
    tiles_x, tiles_y = cld(nx, 16), cld(ny, 16)
    blocks = tiles_x * tiles_y * (length(src) ÷ (nx * ny))
    CUDA.@cuda threads = (16, 16) blocks = blocks transpose_tile!(dst, src, nx, ny, tiles_x, tiles_y)
    return dst
end

function transpose_tile!(dst, src, nx, ny, tiles_x, tiles_y)
    # Pad the leading dimension to avoid shared-memory bank conflicts.
    tile = CUDA.CuStaticSharedArray(eltype(src), (17, 16))
    i, j = CUDA.threadIdx().x, CUDA.threadIdx().y
    q, tx = divrem(Int(CUDA.blockIdx().x) - 1, tiles_x)
    b, ty = divrem(q, tiles_y)
    offset = b * nx * ny
    x, y = 16 * tx, 16 * ty
    if x + i <= nx && y + j <= ny
        @inbounds tile[i, j] = src[offset + x + i + (y + j - 1) * nx]
    end
    CUDA.sync_threads()
    if y + i <= ny && x + j <= nx
        @inbounds dst[offset + y + i + (x + j - 1) * ny] = tile[j, i]
    end
    return
end

function TI.permute_axes(A::CuArray{T}, p) where {T <: BlasFloat}
    length(p) == ndims(A) && isperm(p) || throw(ArgumentError("Invalid permutation"))
    swap = N.adjacent_swap(size(A), p)
    isnothing(swap) && return permutedims(A, p)
    run, nx, ny, _ = swap
    dst = similar(A, ntuple(i -> size(A, p[i]), ndims(A)))
    return N.device_swap!(dst, A, run, nx, ny)
end
