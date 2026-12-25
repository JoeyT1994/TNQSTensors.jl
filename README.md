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

When shared legs sit between free legs, FST reuses CPU buffers for the
index order and input data. Small GPU products use one kernel that reads
the original strides. Both paths take arbitrary leg orders and sizes.

Here are the median **CPU times in microseconds** for the six smallest
interleaved cases in the standard suite. Lower is better. Each Xeon
median uses 15 calls. The Apple column pair uses a longer 180-call
repeat because the original 15-call run was noisy.

| Contraction | Xeon FST | Xeon TensorKit | M5 Max FST | M5 Max TensorKit |
| --- | ---: | ---: | ---: | ---: |
| MPS · 16 | 6.19 | 7.44 | 3.79 | 5.46 |
| MPS · 64 | 146.59 | 155.09 | 195.33 | 198.50 |
| Rank 4 · 4 | 3.35 | 4.17 | 1.42 | 3.08 |
| Rank 4 · 8 | 47.95 | 56.45 | 45.92 | 48.46 |
| Rank 5 · 4 | 7.79 | 8.49 | 4.17 | 5.75 |
| Rank 5 · 8 | 141.68 | 157.26 | 196.25 | 199.21 |

FST had the lower median in all six Xeon cases. The MPS · 64 result
on Apple changed order between runs, so treat that one as a close call.
In a [separate sweep of 48 irregular patterns](benchmarks/README.md#small-interleaved-contractions)
on the M5 Max, FST had a lower median in all 48. The median ratio of
TensorKit time to FST time was 1.57×. When we [shuffled the layouts
between calls](benchmarks/README.md#changing-layouts-between-calls),
FST took 435 µs per 48 products and TensorKit took 521 µs, measured
as the median of 30 passes.

### Earlier paired CPU and GPU measurements

The following tables use commit `29e24bb`, before the small-product
changes above.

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
| Matrix · 256 | 1899 | **1880** | 1886 | **66.01** | 69.72 | 67.04 |
| MPS · 256 | 6614 | 6618 | **6600** | **138.2** | 140.4 | 139.6 |
| Rank 4 · 16 | 1536 | **1502** | 1536 | **64.56** | 67.52 | 66.08 |
| Rank 5 · 16 | 5873 | 5881 | **5851** | **125.9** | 129.5 | 128.0 |
| MPS · 256 · interleaved | 6869 | 6929 | **6357** | 144.7 | 146.5 | **140.3** |
| Rank 4 · 16 · interleaved | **1616** | 1819 | 1888 | 84.09 | 81.24 | **77.86** |
| Rank 5 · 16 · interleaved | **6604** | 6911 | 6611 | 141.9 | 138.0 | **132.1** |
| U(1) matrix · 512 · 8 sectors | 264.2 | 354.4 | **256.2** | **39.45** | 208.4 | 193.3 |
| U(1) rank 4 · 16 · 4 sectors | 89.05 | 262.0 | **83.92** | **56.89** | 2307 | 157.1 |

The largest interleaved contractions were close on the GPU. For rank 4
at dimension 32, FST took 1.568 ms, IT took 1.586 ms and TK took 1.574 ms.
On the CPU, [reusing the two input buffers](benchmarks/README.md#large-interleaved-contractions)
cut allocations for this case from 48 to 16 MiB per call with a warm
workspace. TK still led on interleaved MPS products, including 46.38 ms
against FST’s 48.34 ms at bond dimension 512.

The U(1) results depended on the device. TK had the lowest CPU median and
FST had the lowest GPU median in all nine cases. With 32 sectors FST took
35.72 µs on GPU, IT took 567.6 µs and TK took 504.3 µs. Small differences
can vary across runs.

<details>
<summary>Dense, grouped legs (16 cases)</summary>

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 16 | **1.99** | 3.16 | 2.52 | **29.83** | 32.40 | 31.20 |
| Matrix · 64 | **34.92** | 35.84 | 35.48 | **40.72** | 42.90 | 42.14 |
| Matrix · 256 | 1899 | **1880** | 1886 | **66.01** | 69.72 | 67.04 |
| Matrix · 1024 | 90073 | 89998 | **87973** | 1751 | 1755 | **1653** |
| MPS · 16 | **4.41** | 5.92 | 5.35 | **29.81** | 32.72 | 32.03 |
| MPS · 64 | **117.3** | 123.0 | 121.5 | **40.64** | 42.99 | 42.34 |
| MPS · 256 | 6614 | 6618 | **6600** | **138.2** | 140.4 | 139.6 |
| MPS · 512 | **42756** | 42947 | 44625 | **898.7** | 902.1 | 898.9 |
| Rank 4 · 4 | **2.04** | 3.65 | 2.85 | **28.74** | 31.11 | 29.95 |
| Rank 4 · 8 | **34.00** | 38.17 | 36.68 | **39.49** | 41.92 | 40.78 |
| Rank 4 · 16 | 1536 | **1502** | 1536 | **64.56** | 67.52 | 66.08 |
| Rank 4 · 32 | 90289 | 90252 | **90218** | 1633 | **1630** | 1634 |
| Rank 5 · 4 | **4.47** | 6.30 | 5.33 | **28.86** | 31.66 | 31.04 |
| Rank 5 · 8 | **120.0** | 123.4 | 128.4 | **38.81** | 42.16 | 40.65 |
| Rank 5 · 16 | 5873 | 5881 | **5851** | **125.9** | 129.5 | 128.0 |
| Rank 5 · 24 | 61575 | **61560** | 61606 | **984.1** | 994.2 | 1029 |

</details>

<details>
<summary>Dense, interleaved legs (12 cases)</summary>

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPS · 16 · interleaved | 9.82 | 10.62 | **7.81** | 48.06 | 47.12 | **43.44** |
| MPS · 64 · interleaved | 171.4 | 166.7 | **159.7** | 56.22 | 55.97 | **51.82** |
| MPS · 256 · interleaved | 6869 | 6929 | **6357** | 144.7 | 146.5 | **140.3** |
| MPS · 512 · interleaved | 48341 | 49879 | **46382** | 858.4 | 860.7 | **856.2** |
| Rank 4 · 4 · interleaved | 6.50 | 7.04 | **3.94** | 46.84 | 46.55 | **42.02** |
| Rank 4 · 8 · interleaved | 64.72 | 62.99 | **55.18** | 56.26 | 56.73 | **51.35** |
| Rank 4 · 16 · interleaved | **1616** | 1819 | 1888 | 84.09 | 81.24 | **77.86** |
| Rank 4 · 32 · interleaved | **92760** | 102621 | 93261 | **1568** | 1586 | 1574 |
| Rank 5 · 4 · interleaved | 11.24 | 12.20 | **8.57** | 52.10 | 50.89 | **46.97** |
| Rank 5 · 8 · interleaved | 167.6 | 173.9 | **162.2** | 61.86 | 58.65 | **54.62** |
| Rank 5 · 16 · interleaved | **6604** | 6911 | 6611 | 141.9 | 138.0 | **132.1** |
| Rank 5 · 24 · interleaved | 65666 | 68393 | **64892** | 961.6 | **958.6** | 977.5 |

</details>

<details>
<summary>U(1) charge conservation (9 cases)</summary>

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| U(1) matrix · 512 · 2 sectors | 3122 | 3441 | **3070** | **112.3** | 129.4 | 113.3 |
| U(1) matrix · 512 · 4 sectors | 832.7 | 1006 | **829.0** | **97.56** | 120.7 | 103.0 |
| U(1) matrix · 512 · 8 sectors | 264.2 | 354.4 | **256.2** | **39.45** | 208.4 | 193.3 |
| U(1) matrix · 512 · 16 sectors | 100.2 | 165.1 | **96.33** | **33.69** | 303.4 | 271.8 |
| U(1) matrix · 512 · 32 sectors | 50.34 | 104.9 | **44.79** | **35.72** | 567.6 | 504.3 |
| U(1) rank 4 · 8 · 4 sectors | 8.39 | 119.8 | **7.07** | **47.77** | 2276 | 143.9 |
| U(1) rank 4 · 16 · 4 sectors | 89.05 | 262.0 | **83.92** | **56.89** | 2307 | 157.1 |
| U(1) rank 4 · 24 · 4 sectors | 656.8 | 1063 | **646.5** | **179.4** | 2421 | 210.3 |
| U(1) rank 4 · 32 · 4 sectors | 3385 | 4479 | **3355** | **196.8** | 3037 | 228.9 |

</details>

[Shapes, methodology and reproduction](benchmarks/README.md) ·
[Raw CPU and GPU samples](benchmarks/results/popeye-0.1.1.csv) ·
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
