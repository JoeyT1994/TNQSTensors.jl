module LabelledTensorsITensorsExt

import ITensors as IT
import LabelledTensors as LT
using LabelledTensors: TensorInterface as TI

# Reuse the ID so neighbours converted in separate calls still share a bond.
tag_symbols(tags) = Symbol.(split(IT.TagSets.tagstring(tags), ','; keepempty = false))

function IT.Index(i::LT.Index)
    TI.isgraded(i) && throw(ArgumentError("Only ungraded indices can be converted to ITensors."))
    tags = IT.TagSet(join(TI.tags(i), ','))
    issetequal(tag_symbols(tags), TI.tags(i)) ||
        throw(ArgumentError("ITensors cannot represent the tags $(TI.tags(i)) without loss."))
    return IT.Index(i.id, TI.dim(i), IT.Neither, tags, TI.plev(i))
end

function LT.Index(i::IT.Index)
    IT.hasqns(i) && throw(ArgumentError("Cannot convert an ITensors QN index to a dense index."))
    return LT.Index(IT.id(i), IT.plev(i), IT.dim(i), tag_symbols(IT.tags(i)))
end

function IT.ITensor(t::LT.Tensor)
    is = IT.Index.(TI.inds(t))
    return IT.ITensor(eltype(t), TI.array(t), is)
end

function LT.Tensor(t::IT.ITensor)
    is = LT.Index.(IT.inds(t))
    return TI.wrap_array(copy(IT.array(t)), is)
end

const Backend = Val{:itensors}
# Match by the same ID and prime level as LT. Tags are display metadata
# here and need not fit ITensors' tag constraints.
label(i) = IT.Index(i.id, TI.dim(i), IT.Neither, IT.TagSet(), TI.plev(i))
function TI.backend_contract(::Backend, a, b, ca, fa, cb, fb)
    ia, ib = label.(a.legs), label.(b.legs)
    c = IT.itensor(a.data, ia) * IT.itensor(b.data, ib)
    # The product already owns its storage. Reuse it for identity permutations,
    # including rank-zero results for which a CUDA permutation is invalid.
    return IT.data(IT.permute(c, [ia[fa]; ib[fb]]; allow_alias = true))
end

function TI.backend_matmul(::Backend, A, B)
    i, j, k = IT.Index(size(A,1)), IT.Index(size(A,2)), IT.Index(size(B,2))
    return IT.array(IT.itensor(A, i, j) * IT.itensor(B, j, k), i, k)
end
function TI.backend_svd(::Backend, M)
    i, j = IT.Index.(size(M))
    u, s, v = IT.svd(IT.itensor(M, i, j), (i,))
    l, r = IT.commonind(u,s), IT.commonind(s,v)
    return (; U = IT.array(u, i, l), S = IT.data(s), Vt = IT.array(v, r, j))
end
function TI.backend_qr(::Backend, M)
    i, j = IT.Index.(size(M))
    q, r = IT.qr(IT.itensor(M, i, j), (i,), (j,))
    k = IT.commonind(q,r)
    return IT.array(q, i, k), IT.array(r, k, j)
end

end
