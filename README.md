# FastSimpleTensors.jl

FastSimpleTensors is a Julia library for contracting and factorizing labelled
tensors. It handles dense arrays, tensors with conserved charges and fermionic
exchange signs. The core uses Adapt.jl, LinearAlgebra and Random. CUDA.jl,
ITensors.jl and TensorKit.jl are optional.

## Choosing a tensor backend

FST is the default. The optional Julia extensions can run labelled
contractions, SVD and QR with ITensors.jl or TensorKit.jl. Add the desired
library to your project and import it first. Importing alone preserves the
current selection.

```julia
using FastSimpleTensors
using FastSimpleTensors.TensorInterface: tensor_backend, set_tensor_backend!, with_tensor_backend
import ITensors, TensorKit

i, j, k = Index(3), Index(4), Index(5)
a = random_tensor(ComplexF64, [i,j])
b = random_tensor(ComplexF64, [j,k])
c = with_tensor_backend(:tensorkit) do
    a * b
end
@assert tensor_backend() == :fst
set_tensor_backend!(:itensors)
@assert a * b ≈ c
set_tensor_backend!(:fst)
```

The same choice applies to TNQS. FST owns storage, labels, signs and
truncation. For graded tensors each compatible charge block is sent to
the selected library. The default backend provides fused and batched
kernels. A scoped override restores its previous value even after an
exception. Child tasks inherit the override on Julia 1.11 and later.

## Contraction benchmarks

### Small interleaved contractions

For the six small interleaved products below, FST had lower median
times than TensorKit (TK) on both the Xeon and the V100S. The median
of the six TensorKit/FST time ratios was **1.14× on CPU and 1.91× on GPU**.

When shared and free legs are mixed, FST reuses CPU buffers for index
matching and data movement. For small GPU products a single kernel
reads the inputs in their original order and writes the result directly.

Times are **microseconds per product**. Lower is better. Xeon and V100S
results use 15 warmed calls. The M5 Max figures use a [180-call repeat](benchmarks/README.md#what-was-measured).
At MPS bond dimension 64 the Apple result changed order between runs.

| Contraction | Xeon FST | Xeon TK | V100S FST | V100S TK | M5 Max FST | M5 Max TK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPS · 16 | 6.19 | 7.44 | 18.48 | 41.73 | 3.79 | 5.46 |
| MPS · 64 | 146.59 | 155.09 | 31.43 | 52.12 | 195.33 | 198.50 |
| Rank 4 · 4 | 3.35 | 4.17 | 18.70 | 40.53 | 1.42 | 3.08 |
| Rank 4 · 8 | 47.95 | 56.45 | 31.05 | 51.38 | 45.92 | 48.46 |
| Rank 5 · 4 | 7.79 | 8.49 | 19.55 | 44.87 | 4.17 | 5.75 |
| Rank 5 · 8 | 141.68 | 157.26 | 33.41 | 54.17 | 196.25 | 199.21 |

### Changing shapes and index orders

The [irregular sweep](benchmarks/README.md#irregular-patterns) covers
48 dense patterns with ranks 3–6 and one to three shared legs. We timed
each pattern repeatedly, then ran a [shuffled sweep](benchmarks/README.md#changing-layouts-between-calls)
that changes the layout between calls. Each pattern has 30 samples per
library in each sweep.

A win means FST had the lower median time. Each ratio is the median
of the 48 TensorKit/FST time ratios. The last two columns show the
median total time for one shuffled pass through all 48 products.

| Hardware | Repeated wins | Repeated ratio | Shuffled wins | Shuffled ratio | FST pass (µs) | TK pass (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Xeon 8268 | 44/48 | 1.31× | 46/48 | 1.50× | 571.0 | 865.7 |
| V100S | 48/48 | 2.02× | 48/48 | 1.98× | 1521.2 | 2889.2 |
| M5 Max | 48/48 | 1.52× | 48/48 | 1.72× | 384.6 | 527.1 |

The CPU rows include [buffer reuse across sizes](benchmarks/README.md#reusing-buffers-across-sizes).
The V100S row and the standard suite used the preceding version, which
has the same CUDA code. With synchronization after every product,
the GPU pass took longer than either CPU pass.

### U(1) contractions on CPU

On an **Apple M5 Max** with four Julia threads and one OpenBLAS thread,
FST had the lowest median time in all nine cases in each of three runs.
The median TensorKit/FST ratio was **1.92×**. With one Julia thread,
the median ratio was **1.00×**. The largest gains came from multiplying
independent charge blocks in parallel.

Times are **microseconds per product**. IT denotes ITensors and TK
denotes TensorKit. Each one-thread median uses 60 samples. Each
four-thread median pools 180 samples from three Julia processes.
The last column compares the four-thread times.

| Contraction · size | Sectors | FST (1) | IT (1) | TK (1) | FST (4) | IT (4) | TK (4) | TK/FST (4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 512 | 2 | 5268 | 5346 | 5261 | 2732 | 5299 | 5245 | 1.92× |
| Matrix · 512 | 4 | 1329 | 1353 | 1332 | 455.5 | 1356 | 1330 | 2.92× |
| Matrix · 512 | 8 | 341.9 | 351.6 | 343.1 | 152.8 | 355.4 | 344.6 | 2.26× |
| Matrix · 512 | 16 | 92.67 | 102.5 | 93.88 | 85.92 | 104.5 | 94.92 | 1.10× |
| Matrix · 512 | 32 | 28.00 | 41.67 | 30.48 | 28.04 | 42.02 | 30.42 | 1.08× |
| Rank 4 · 8 | 4 | 3.35 | 42.81 | 3.92 | 3.58 | 44.38 | 4.08 | 1.14× |
| Rank 4 · 16 | 4 | 94.79 | 148.6 | 95.02 | 84.23 | 151.1 | 96.15 | 1.14× |
| Rank 4 · 24 | 4 | 1006 | 1138 | 1009 | 526.4 | 1153 | 1011 | 1.92× |
| Rank 4 · 32 | 4 | 5581 | 5842 | 5573 | 2705 | 5874 | 5588 | 2.07× |

The [benchmark notes and samples](benchmarks/README.md#cpu-charge-blocks)
cover the grouped layouts measured here. Unequal sector sizes and
interleaving can change the balance of work across threads.

### Paired CPU and GPU measurements

We timed 37 pairwise contractions in **FastSimpleTensors** (FST),
**ITensors** (IT) and **TensorKit** (TK) using identical `ComplexF64`
inputs. Both runs used the same Popeye node with an Intel Xeon Platinum
8268 (four Julia threads, one OpenBLAS thread) and an NVIDIA Tesla V100S
PCIe 32 GB.

Each entry is the **median time in microseconds** over 15 calls after
warm-up. Lower is better. Bold marks the lowest displayed time on each
device. Timings include result allocation, any required index permutations
and GPU synchronization. They exclude input construction and transfers.
Size denotes the leg dimension, or the bond dimension for a matrix product
state (MPS). Legs are grouped unless marked interleaved.

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 256 | **1790** | 1800 | 1800 | **66.23** | 69.07 | 66.53 |
| MPS · 256 | **6641** | 6735 | 6716 | **137.5** | 140.2 | 139.2 |
| Rank 4 · 16 | **1437** | 1446 | 1438 | **64.08** | 66.43 | 65.69 |
| Rank 5 · 16 | 5592 | 5633 | **5571** | **137.2** | 140.2 | 139.9 |
| MPS · 256 · interleaved | **6480** | 6618 | 6521 | **150.1** | 155.8 | 150.7 |
| Rank 4 · 16 · interleaved | **1615** | 1823 | 2028 | 83.31 | 85.91 | **83.10** |
| Rank 5 · 16 · interleaved | **6216** | 6582 | 6597 | 155.3 | 157.4 | **154.9** |
| U(1) matrix · 512 · 8 sectors | 248.9 | 337.7 | **245.4** | **37.92** | 203.8 | 190.6 |
| U(1) rank 4 · 16 · 4 sectors | 83.43 | 258.3 | **79.31** | **56.81** | 2126 | 151.0 |

At larger sizes the GPU gap narrowed. FST took 1.698 ms for rank 4 at
dimension 32, compared with 1.763 ms for IT and 1.737 ms for TK. At
dimension 16, TK led by less than 1% for interleaved rank 4 and rank 5.
[Reusing CPU buffers](benchmarks/README.md#large-interleaved-contractions)
cut warm allocations for rank 4 at dimension 32 from 48 to 16 MiB.

This paired run predates the [CPU charge-block changes](#u1-contractions-on-cpu).
On this run TK had the lowest CPU median and FST had the lowest GPU
median in all nine U(1) cases. With 32 sectors, FST took 34.68 µs on the GPU, IT took
525.4 µs and TK took 469.3 µs. Small differences can vary across runs.

<details>
<summary>Dense, grouped legs (16 cases)</summary>

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 16 | **1.84** | 2.86 | 2.50 | **29.10** | 30.68 | 30.15 |
| Matrix · 64 | 35.93 | 33.69 | **32.79** | **39.62** | 41.31 | 40.41 |
| Matrix · 256 | **1790** | 1800 | 1800 | **66.23** | 69.07 | 66.53 |
| Matrix · 1024 | **83512** | 85343 | 85293 | 1737 | 1736 | **1643** |
| MPS · 16 | **4.32** | 5.90 | 5.09 | **29.59** | 31.20 | 30.89 |
| MPS · 64 | **115.0** | 118.4 | 117.8 | **39.65** | 41.92 | 41.40 |
| MPS · 256 | **6641** | 6735 | 6716 | **137.5** | 140.2 | 139.2 |
| MPS · 512 | **42384** | 42445 | 42557 | **896.6** | 900.5 | 898.6 |
| Rank 4 · 4 | **1.83** | 3.31 | 2.72 | **27.92** | 30.73 | 29.61 |
| Rank 4 · 8 | 48.58 | **40.05** | 41.99 | **38.84** | 41.10 | 40.49 |
| Rank 4 · 16 | **1437** | 1446 | 1438 | **64.08** | 66.43 | 65.69 |
| Rank 4 · 32 | **83814** | 83825 | 85475 | **1629** | 1642 | 1638 |
| Rank 5 · 4 | **4.22** | 5.92 | 5.16 | **29.79** | 32.46 | 31.09 |
| Rank 5 · 8 | **115.0** | 119.4 | 117.4 | **39.95** | 42.96 | 41.95 |
| Rank 5 · 16 | 5592 | 5633 | **5571** | **137.2** | 140.2 | 139.9 |
| Rank 5 · 24 | 58637 | **58416** | 58530 | **1138** | 1142 | 1145 |

</details>

<details>
<summary>Dense, interleaved legs (12 cases)</summary>

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPS · 16 · interleaved | **6.19** | 10.04 | 7.44 | **18.48** | 45.00 | 41.73 |
| MPS · 64 · interleaved | **146.6** | 167.0 | 155.1 | **31.43** | 55.48 | 52.12 |
| MPS · 256 · interleaved | **6480** | 6618 | 6521 | **150.1** | 155.8 | 150.7 |
| MPS · 512 · interleaved | **46744** | 47663 | 48204 | **938.6** | 955.5 | 951.5 |
| Rank 4 · 4 · interleaved | **3.35** | 6.72 | 4.17 | **18.70** | 45.63 | 40.53 |
| Rank 4 · 8 · interleaved | **47.95** | 60.33 | 56.45 | **31.05** | 56.75 | 51.38 |
| Rank 4 · 16 · interleaved | **1615** | 1823 | 2028 | 83.31 | 85.91 | **83.10** |
| Rank 4 · 32 · interleaved | **89471** | 99072 | 93809 | **1698** | 1763 | 1737 |
| Rank 5 · 4 · interleaved | **7.79** | 12.91 | 8.49 | **19.55** | 47.88 | 44.87 |
| Rank 5 · 8 · interleaved | **141.7** | 163.4 | 157.3 | **33.41** | 58.10 | 54.17 |
| Rank 5 · 16 · interleaved | **6216** | 6582 | 6597 | 155.3 | 157.4 | **154.9** |
| Rank 5 · 24 · interleaved | 60905 | 68744 | **60316** | **1135** | 1160 | 1162 |

</details>

<details>
<summary>U(1) charge conservation (9 cases)</summary>

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| U(1) matrix · 512 · 2 sectors | 3139 | 3468 | **3119** | **110.7** | 124.9 | 111.4 |
| U(1) matrix · 512 · 4 sectors | 790.8 | 957.9 | **782.6** | **94.07** | 116.0 | 100.3 |
| U(1) matrix · 512 · 8 sectors | 248.9 | 337.7 | **245.4** | **37.92** | 203.8 | 190.6 |
| U(1) matrix · 512 · 16 sectors | 99.93 | 153.8 | **96.94** | **33.59** | 285.1 | 257.7 |
| U(1) matrix · 512 · 32 sectors | 51.81 | 95.74 | **41.55** | **34.68** | 525.4 | 469.3 |
| U(1) rank 4 · 8 · 4 sectors | 8.32 | 113.8 | **6.66** | **46.33** | 2148 | 138.3 |
| U(1) rank 4 · 16 · 4 sectors | 83.43 | 258.3 | **79.31** | **56.81** | 2126 | 151.0 |
| U(1) rank 4 · 24 · 4 sectors | 624.5 | 1019 | **622.2** | **182.1** | 2411 | 209.1 |
| U(1) rank 4 · 32 · 4 sectors | 3183 | 4250 | **3164** | **192.7** | 3012 | 227.4 |

</details>

[Shapes, methodology and reproduction](benchmarks/README.md) ·
[Raw CPU and GPU samples](benchmarks/results/popeye-small.csv) ·
[Before the small-product changes](benchmarks/results/popeye-0.1.1.csv) ·
[v0.1.0 baseline](benchmarks/results/popeye.csv) ·
[Apple M5 Max version comparison](benchmarks/comparison.md)

## Getting started

From a checkout of this repository, run
`julia --project=. -e 'using Pkg; Pkg.instantiate()'` and start
`julia --project=.`. To use the checkout in another Julia environment, run
`pkg> dev /path/to/FastSimpleTensors.jl` there.

### Contract two tensors

A shared index tells `*` which dimensions to sum over. Two calls to
`Index(2)` give distinct indices, even if their dimensions and tags match.

```julia
using FastSimpleTensors

i, j, k = Index(2), Index(3), Index(2)
A = from_array([1.0 2 3; 4 5 6], (i, j))
B = from_array([1.0 0; 0 1; 1 1], (j, k))
C = A * B
@assert array(C, i, k) == [4.0 5; 10 11]
@assert scalar(dag(A) * A) == 91
```

`from_array` copies entries in the supplied index order. Use `array(C, k, i)`
to read the result in a different order. Use `sim(i)` to create a fresh
index with the same space or `prime(i)` to distinguish two copies of a leg.

### Split and truncate

The indices in the second argument of `factorize_svd` become the row indices.
With `ortho = "none"`, the two factors share the singular values, so `L * R`
reconstructs the approximation. The error is the discarded fraction of the
squared norm.

```julia
using FastSimpleTensors

i, j = Index(2), Index(2)
T = from_array([3.0 0; 0 1], (i, j))
L, R, S, err = factorize_svd(T, [i]; maxdim = 1, ortho = "none")
@assert matrix(L * R, [i], [j]) ≈ [3.0 0; 0 0]
@assert diagonal(S) ≈ [3.0]
@assert err ≈ 0.1
```

### Conserve charge

A graded index has a direction. `dag` reverses it. Each nonzero block has
equal incoming and outgoing charge. This operator stores two entries.

```julia
using FastSimpleTensors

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
  The [tensor interface](src/tensor_interface.jl) also provides batched
  contractions and QR factorizations.
- Load ITensors.jl and use `ITensors.ITensor(T)` or
  `FastSimpleTensors.Tensor(it)` to convert dense tensors. Both conversions
  copy the data and preserve shared index IDs and prime levels. Graded
  indices are unsupported by this conversion.

## Tests

Run `julia --project=. -e 'using Pkg; Pkg.test()'` for the core suite.
In an environment containing both packages, run `test/itensors.jl` with
and without the argument `first` to check both import orders. With the
benchmark environment instantiated, run
`julia --project=benchmarks test/backends.jl` to check all three backends.
On a CUDA device, use `julia --project=benchmarks/gpu test/gpu_backends.jl`
to check storage, products including scalar outputs, QR, SVD and U(1)
blocks in single and double precision with scalar indexing disabled.

## Origins

The tensor code and tests were extracted from
[TensorNetworkQuantumSimulator.jl](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/tree/bb8fc49140bfe523c1bff6d93fc4e1ff13095ab6).
The index-based notation follows the conventions of
[ITensors.jl](https://github.com/ITensor/ITensors.jl).
See the [MIT license](LICENSE).
