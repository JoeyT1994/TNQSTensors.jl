module TNQSTensorsITensorsExt

import ITensors as IT
import TNQSTensors as LT
using TNQSTensors: TensorInterface as TI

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
    # A combiner has no entries of its own, and an ITensor that was never filled stands for zeros.
    IT.storage(t) isa IT.NDTensors.Combiner &&
        throw(ArgumentError("Cannot convert an ITensors combiner. Contract it first."))
    is = LT.Index.(IT.inds(t))
    if IT.isemptystorage(t)
        T = eltype(t) <: Union{AbstractFloat, Complex} ? eltype(t) : Float64
        return TI.wrap_array(zeros(T, TI.dim(is)), is)
    end
    return TI.wrap_array(copy(IT.array(t)), is)
end

end
