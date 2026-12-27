# Using TNQSTensors.jl

## Installation

TNQSTensors needs Julia 1.10 or later. It is not in the General registry yet.
With access to the repository, clone it and add the checkout to your Julia
environment.

```sh
git clone https://github.com/JoeyT1994/TNQSTensors.jl.git
julia -e 'using Pkg; Pkg.develop(path="TNQSTensors.jl")'
```

**After registration**, and not before, this is enough.

```julia-repl
pkg> add TNQSTensors
```

## Getting started

### Contract two tensors

A shared index tells `*` which dimensions to sum over. Two calls to
`Index(2)` give distinct indices, even if their dimensions and tags match.

```julia
using TNQSTensors

i, j, k = Index(2), Index(3), Index(2)
A = from_array([1.0 2 3; 4 5 6], (i, j))
B = from_array([1.0 0; 0 1; 1 1], (j, k))
C = A * B
@assert array(C, i, k) == [4.0 5; 10 11]
@assert scalar(dag(A) * A) == 91
```

`from_array` copies entries in the supplied index order, and an array with one
axis per index must have matching dimensions. Use `array(C, k, i)`
to read the result in a different order. `array`, `matrix` and `inds` can
return the tensor's own storage, so copy their results before changing them.
Use `sim(i)` to create a fresh
index with the same space or `prime(i)` to distinguish two copies of a leg.

### Split and truncate

The indices in the second argument of `factorize_svd` become the row indices.
With `ortho = "none"`, the two factors share the singular values, so `L * R`
reconstructs the approximation. The error is the discarded fraction of the
squared norm.

```julia
using TNQSTensors, LinearAlgebra

i, j = Index(2), Index(2)
T = from_array([3.0 0; 0 1], (i, j))
L, R, S, err = factorize_svd(T, [i]; maxdim = 1, ortho = "none")
@assert matrix(L * R, [i], [j]) ≈ [3.0 0; 0 0]
@assert diagonal(S) ≈ [3.0]
@assert err ≈ 0.1
```

For an untruncated split, `factorize(T, [i]; ortho = "left")` uses the
identity on the left when QR would leave the row dimension unchanged.
`ortho = "right"` applies the same rule to the opposite side. On a graded
tensor the decision is made per charge block. Use `qr(T, [i])` when the
second factor must be triangular.

### Optional randomized SVD

For a large dense tensor with a small target rank, pass `randomized = true`
to `svd`, `factorize_svd` or `factorize` with `maxdim`. The full SVD is the
default. The example requests 16 of 256 possible singular directions.

```julia
using TNQSTensors, LinearAlgebra, Random

i, j = Index(256), Index(256)
A = random_tensor(Xoshiro(3), ComplexF64, [i, j])
L, R, S, err = factorize_svd(A, [i]; maxdim = 16, randomized = true)
@assert err ≈ norm(A - L * R)^2 / norm(A)^2
```

Both dimensions must be at least 192 and the rank cap must be at most
one eighth of the smaller dimension. A Gaussian range finder adds 24
columns and performs four reorthogonalized power iterations. Pass
`rng = Xoshiro(seed)` to control the draws. The default uses a local
fixed seed. CPU and CUDA factors stay on the input device.

The reported squared relative residual includes the part outside the
sampled subspace. The rank cap can force a larger error than `cutoff`.
The full solver handles charge sectors, custom matrix solvers, detected
ties or numerical rank loss at the cut, and cases where the cutoff could
lower the requested rank. Use the default when you need the optimal
rank-limited approximation.

### Conserve charge

A graded index has a direction. `dag` reverses it. Each nonzero block has
equal incoming and outgoing charge. This operator stores two entries.

```julia
using TNQSTensors

i = new_index(2; charges = [0, 1], symmetry = "U1")
j = sim(i)
N = from_array([1.0 0; 0 2], (i, dag(j)))
@assert length(N) == 2
@assert array(N) == [1.0 0; 0 2]
```

The supported symmetries are `U1`, `fZ2`, `fU1` and `fU1xfU1`. For the last
one, use a pair of integers per basis state. Fermionic indices carry the
parity used when exchanging legs. Keep the leg order explicit when converting
a fermionic operator to a matrix.

## Optional extensions

- Load CUDA.jl and use `Adapt.adapt(CUDA.CuArray, T)` to move a tensor to
  the GPU without changing precision. Use `to_cpu(T)` to bring it back.
  The [tensor interface](../src/tensor_interface.jl) also provides batched
  contractions and QR factorizations.
- Load ITensors.jl and use `ITensors.ITensor(T)` or
  `TNQSTensors.Tensor(it)` to convert dense tensors. Both conversions
  copy the data and preserve shared index IDs and prime levels. Graded
  indices are unsupported by this conversion. The two packages export many
  of the same names, such as `Index` and `inds`. When you need both, use
  `import ITensors` and qualify its names.

## Tests

Run `julia --project=. -e 'using Pkg; Pkg.test()'` for the core suite.
In an environment containing both packages, run `test/itensors.jl` with
and without the argument `first` to check both import orders.
