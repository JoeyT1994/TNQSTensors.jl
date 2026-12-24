module FastSimpleTensorsITensorsExt

import ITensors as IT
import FastSimpleTensors as FST
using FastSimpleTensors: TensorInterface as TI

# Reuse the ID so neighbours converted in separate calls still share a bond.
tag_symbols(tags) = Symbol.(split(IT.TagSets.tagstring(tags), ','; keepempty = false))

function IT.Index(i::FST.Index)
    TI.isgraded(i) && throw(ArgumentError("Only ungraded indices can be converted to ITensors."))
    tags = IT.TagSet(join(TI.tags(i), ','))
    issetequal(tag_symbols(tags), TI.tags(i)) ||
        throw(ArgumentError("ITensors cannot represent the tags $(TI.tags(i)) without loss."))
    return IT.Index(i.id, TI.dim(i), IT.Neither, tags, TI.plev(i))
end

function FST.Index(i::IT.Index)
    IT.hasqns(i) && throw(ArgumentError("Cannot convert an ITensors QN index to a dense index."))
    return FST.Index(IT.id(i), IT.plev(i), IT.dim(i), tag_symbols(IT.tags(i)))
end

function IT.ITensor(t::FST.Tensor)
    is = IT.Index.(TI.inds(t))
    return IT.ITensor(eltype(t), TI.array(t), is)
end

function FST.Tensor(t::IT.ITensor)
    is = FST.Index.(IT.inds(t))
    return TI.wrap_array(copy(IT.array(t)), is)
end

end
