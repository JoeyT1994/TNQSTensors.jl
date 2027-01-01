# Using TNQSTensors.jl

## Installation

TNQSTensors needs Julia 1.10 or later.

```julia-repl
pkg> add TNQSTensors
```

To work on the package itself, clone it and add the checkout to your Julia
environment.

```sh
git clone https://github.com/JoeyT1994/TNQSTensors.jl.git
julia -e 'using Pkg; Pkg.develop(path="TNQSTensors.jl")'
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
An index that the tensor does not have throws an `ArgumentError`.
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

Broadcasting acts on the stored entries only. On a graded tensor `T .+ 1`
leaves the entries that break the symmetry at zero, unlike `array(T) .+ 1`.
Tensors are never changed in place, because tensors that differ only in
their indices share storage. Write `T = T .* 2` instead of `T .*= 2`.

## Threads

Start Julia with several threads and give BLAS one thread to let the library
divide charge blocks and large dense products among the Julia threads.

```julia
using LinearAlgebra
BLAS.set_num_threads(1)
```

With more than one BLAS thread these operations run one after another and
only BLAS is threaded, which can be several times slower for many small or
medium charge blocks. The library never changes the BLAS setting itself. For
a few very large blocks, or a single large SVD, compare both settings.

An algorithm with many independent steps on small tensors gains more from
taking the steps at the same time. `TensorInterface.threaded_map(f, xs)` does
so under the same conditions, with scratch buffers for each worker, and
returns the results in order.

## Stored plans

Plans for moving and multiplying charge blocks are kept for later tensors of
the same structure. On a GPU they include index tables with an integer per
tensor entry. These take at most about a quarter of the free device memory
and are then built afresh. `clear_caches!()` forgets all plans, for example
between two simulations. Follow it with `GC.gc()` and `CUDA.reclaim()` to
return the memory to the device.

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

## Writing algorithms on top

`TNQSTensors.TensorInterface` is the supported layer for packages such as
TensorNetworkQuantumSimulator.jl. It holds the exported functions and those
for algorithms: truncation, fermionic signs, batches of tensors and the
combined kernels for messages and gauged QR. Its functions have docstrings
and only change in a breaking release. Everything in
`TNQSTensors.NativeBackend`, including the layout of `T.data`, is internal.

## Tests

Run `julia --project=. -e 'using Pkg; Pkg.test()'` for the core suite.
In an environment containing both packages, run `test/itensors.jl` with
and without the argument `first` to check both import orders.

CI has no GPU, and the coverage badge counts only `src`. Run the CUDA tests
on a GPU before each release and after any change to `ext` or to the batched
kernels.

```sh
julia --project=benchmarks/gpu -e 'using Pkg; Pkg.instantiate()'
for t in factorizations reductions interleaved; do
    julia --project=benchmarks/gpu -t 4 test/$t.jl gpu
done
julia --project=benchmarks/gpu -t 4 test/gpu_memory.jl
```
