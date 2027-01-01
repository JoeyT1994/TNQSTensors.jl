"""
Labelled tensors for dense, charge-conserving and fermionic calculations.
Use `Index` to label tensor legs and `*` to contract common indices.
"""
module TNQSTensors

include("tensor_interface.jl")
include("Native/NativeBackend.jl")

using .NativeBackend: Index, Tensor
using .TensorInterface: inds, dim, tags, plev, commonind, commoninds, uniqueinds,
    new_index, sim, prime, noprime, replaceind, replaceinds, dag, isgraded, charges,
    symmetry, is_fermionic, ungraded, from_array, random_tensor, onehot, delta,
    array, matrix, scalar, contract, inner, factorize_svd, diagonal, to_cpu, clear_caches!

export Index, Tensor, inds, dim, tags, plev, commonind, commoninds, uniqueinds,
    new_index, sim, prime, noprime, replaceind, replaceinds, dag, isgraded, charges,
    symmetry, is_fermionic, ungraded, from_array, random_tensor, onehot, delta,
    array, matrix, scalar, contract, inner, factorize_svd, diagonal, to_cpu, clear_caches!

end
