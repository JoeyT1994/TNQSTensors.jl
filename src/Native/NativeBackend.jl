# Dense tensors and charge blocks, including fermionic exchange signs.
module NativeBackend

using Adapt: Adapt, adapt
using LinearAlgebra: LinearAlgebra, I, diag
using Random: Random

import ..TensorInterface as TI

export Tensor, Index

include("sectors.jl")
include("index.jl")
include("layout.jl")
include("tensor.jl")
include("contract.jl")
include("factorize.jl")
include("randomized_svd.jl")
include("batch.jl")

# What the fused kernels need to see of a tensor: its flat data and dimensions.
flat_data(t::Tensor) = t.data
flat_dims(t::Tensor) = leg_dims(t.legs)
on_gpu(x) = TI.batched_device(x)
on_gpu(x::LinearAlgebra.AdjOrTrans) = on_gpu(parent(x))
# On an RTX 3070, LAPACK including transfers was faster at 64 and cuSOLVER at 128.
const DEVICE_EIGEN_MINDIM = 128

include("../fused_kernels.jl")
include("cpu_kernels.jl")
include("../gauged_qr.jl")

__init__() = (NEXT_ID[] = rand(Random.RandomDevice(), UInt64); nothing)

end
