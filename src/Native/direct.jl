# Direct evaluation avoids two packing kernels and temporary device arrays.
# Describe a flattened group of legs by (dimension, original stride) pairs.
# Fixed storage keeps all shapes on the same compiled device kernel.
const DIRECT_AXES = 6

# One thread computes each output entry. For long reductions or larger
# products packing followed by BLAS amortizes its launch cost. Check axis
# lengths before multiplying, keeping all device offsets within Int32.
function use_direct(m, n, k, ca, fa, cb, fb)
    return !isempty(ca) && max(length(ca), length(fa), length(fb)) <= DIRECT_AXES &&
        n <= 128 && max(m, k) <= 32768 && m*k <= 32768 && m*n*k <= 2^20 &&
        (needs_copy(ca, fa) || needs_copy(cb, fb))
end

function axis_map(legs, positions)
    ntuple(Val(DIRECT_AXES)) do j
        j > length(positions) && return (Int32(1), Int32(0))
        p = positions[j]
        stride = prod(i -> legs[i].dim, 1:p-1; init = 1)
        (Int32(legs[p].dim), Int32(stride))
    end
end

# The last physical coordinate is the remaining quotient. Unit axes and
# unused slots contribute nothing. All offsets here start at zero.
@inline function axis_offset(linear::Int32, axes, first_axis)
    offset = Int32(0)
    @inbounds for j in first_axis:DIRECT_AXES
        dim, stride = axes[j]
        if linear < dim
            return offset + linear * stride
        end
        linear, digit = divrem(linear, dim)
        offset += digit * stride
    end
    return offset
end

@inline function direct_entry!(idx, dst, a, b, left, right, shared_a, shared_b, rows, outer)
    col, row = divrem(Int32(idx) - Int32(1), rows)
    i = axis_offset(row, left, 1) + Int32(1)
    j = axis_offset(col, right, 1) + Int32(1)
    width, sa = shared_a[1]
    sb = shared_b[1][2]
    value = zero(eltype(dst))
    @inbounds for q in Int32(0):outer-Int32(1)
        x = i + axis_offset(q, shared_a, 2)
        y = j + axis_offset(q, shared_b, 2)
        for t in Int32(0):width-Int32(1)
            value += a[x + t * sa] * b[y + t * sb]
        end
    end
    @inbounds dst[idx] = value
    return
end

function direct_product(a, as, ca, fa, b, bs, cb, fb, m, n, k)
    dst = similar(a, m * k)
    TI.parallel_for(direct_entry!, a, length(dst), dst, a, b, axis_map(as, fa),
        axis_map(bs, fb), axis_map(as, ca), axis_map(bs, cb), Int32(m), Int32(n ÷ as[ca[1]].dim))
    return dst
end
