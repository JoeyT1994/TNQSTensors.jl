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

[Compare v0.1.1 with v0.1.0 on Apple M5 Max](benchmarks/comparison.md).
The 16 × 16 dense product fell from 2.58 to 1.12 µs. The rank-4 U(1)
product at dimension 16 fell from 114.75 to 95.42 µs. Interleaved results
were mixed, with the largest gains on small tensors.

### Paired CPU and GPU baseline (v0.1.0)

These measurements predate the v0.1.1 optimizations.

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
| Matrix · 256 | 1929 | 1922 | **1918** | 71.03 | 69.11 | **66.53** |
| MPS · 256 | 6946 | 6949 | **6905** | 143.5 | 141.1 | **140.5** |
| Rank 4 · 16 | 1581 | 1560 | **1557** | 71.41 | 69.30 | **67.64** |
| Rank 5 · 16 | 6818 | **6732** | 6794 | 134.6 | 132.4 | **131.5** |
| MPS · 256 · interleaved | 7436 | 6933 | **6420** | 150.1 | 148.0 | **141.9** |
| Rank 4 · 16 · interleaved | 1890 | 1889 | **1843** | 90.14 | 82.63 | **79.12** |
| Rank 5 · 16 · interleaved | 6795 | 6876 | **6319** | 143.3 | 138.3 | **133.0** |
| U(1) matrix · 512 · 8 sectors | 263.0 | 359.9 | **254.9** | **36.54** | 191.2 | 174.9 |
| U(1) rank 4 · 16 · 4 sectors | 164.0 | 268.6 | **87.78** | **77.60** | 2266 | 156.4 |

For the grouped MPS contraction at bond dimension 256, the three libraries
took 6.91–6.95 ms on CPU and 140.5–143.5 µs on GPU. The U(1) results depended
more on the device. TensorKit had the lowest CPU median in all nine cases
and FastSimpleTensors had the lowest GPU median in all nine. On GPU the
two were within 1% for the 512 × 512 matrix with two sectors. With 32
sectors, FST took 33.54 µs, IT 557.4 µs and TK 500.5 µs. Small differences
can vary across runs.

<details>
<summary>Dense, grouped legs (16 cases)</summary>

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 16 | 4.24 | 2.97 | **2.38** | 35.48 | 33.53 | **31.85** |
| Matrix · 64 | 40.36 | 36.22 | **33.99** | 46.64 | 44.62 | **43.02** |
| Matrix · 256 | 1929 | 1922 | **1918** | 71.03 | 69.11 | **66.53** |
| Matrix · 1024 | 88236 | 87943 | **87056** | 1753 | 1752 | **1645** |
| MPS · 16 | 6.97 | 5.95 | **5.06** | 36.21 | 33.95 | **32.97** |
| MPS · 64 | 127.2 | 124.5 | **122.2** | 45.63 | 45.10 | **42.48** |
| MPS · 256 | 6946 | 6949 | **6905** | 143.5 | 141.1 | **140.5** |
| MPS · 512 | 44431 | **44151** | 44183 | 905.2 | 902.1 | **899.5** |
| Rank 4 · 4 | 4.63 | 3.34 | **3.04** | 34.79 | 32.87 | **31.57** |
| Rank 4 · 8 | 37.83 | 36.38 | **35.49** | 46.38 | 43.99 | **42.72** |
| Rank 4 · 16 | 1581 | 1560 | **1557** | 71.41 | 69.30 | **67.64** |
| Rank 4 · 32 | 86785 | **86479** | 86693 | 1646 | 1644 | **1638** |
| Rank 5 · 4 | 11.99 | 10.81 | **10.60** | 35.31 | 33.63 | **32.71** |
| Rank 5 · 8 | 217.3 | 215.2 | **213.2** | 45.05 | 43.43 | **41.96** |
| Rank 5 · 16 | 6818 | **6732** | 6794 | 134.6 | 132.4 | **131.5** |
| Rank 5 · 24 | **61016** | 61351 | 62647 | 1057 | 1055 | **1047** |

</details>

<details>
<summary>Dense, interleaved legs (12 cases)</summary>

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPS · 16 · interleaved | 10.97 | 10.36 | **7.79** | 53.01 | 48.14 | **43.99** |
| MPS · 64 · interleaved | 192.0 | 169.9 | **159.6** | 61.41 | 57.18 | **52.88** |
| MPS · 256 · interleaved | 7436 | 6933 | **6420** | 150.1 | 148.0 | **141.9** |
| MPS · 512 · interleaved | 51678 | 52473 | **45355** | **865.4** | 877.0 | 871.0 |
| Rank 4 · 4 · interleaved | 7.25 | 7.21 | **4.21** | 52.39 | 48.64 | **42.88** |
| Rank 4 · 8 · interleaved | 65.43 | 57.18 | **53.16** | 60.31 | 57.33 | **52.64** |
| Rank 4 · 16 · interleaved | 1890 | 1889 | **1843** | 90.14 | 82.63 | **79.12** |
| Rank 4 · 32 · interleaved | 95187 | 97140 | **88538** | **1581** | 1621 | 1603 |
| Rank 5 · 4 · interleaved | 11.30 | 12.33 | **8.22** | 55.44 | 51.46 | **46.88** |
| Rank 5 · 8 · interleaved | 171.3 | 170.2 | **160.8** | 62.50 | 58.27 | **53.53** |
| Rank 5 · 16 · interleaved | 6795 | 6876 | **6319** | 143.3 | 138.3 | **133.0** |
| Rank 5 · 24 · interleaved | 68232 | 70029 | **62561** | **947.9** | 965.4 | 971.3 |

</details>

<details>
<summary>U(1) charge conservation (9 cases)</summary>

| Contraction · size | CPU FST | CPU IT | CPU TK | GPU FST | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| U(1) matrix · 512 · 2 sectors | 3054 | 3412 | **2992** | **104.9** | 119.9 | 105.2 |
| U(1) matrix · 512 · 4 sectors | 837.7 | 1008 | **816.9** | **92.95** | 118.8 | 103.3 |
| U(1) matrix · 512 · 8 sectors | 263.0 | 359.9 | **254.9** | **36.54** | 191.2 | 174.9 |
| U(1) matrix · 512 · 16 sectors | 108.2 | 165.6 | **97.32** | **33.09** | 302.8 | 267.0 |
| U(1) matrix · 512 · 32 sectors | 49.88 | 99.88 | **44.15** | **33.54** | 557.4 | 500.5 |
| U(1) rank 4 · 8 · 4 sectors | 18.95 | 116.9 | **7.18** | **67.68** | 2274 | 140.5 |
| U(1) rank 4 · 16 · 4 sectors | 164.0 | 268.6 | **87.78** | **77.60** | 2266 | 156.4 |
| U(1) rank 4 · 24 · 4 sectors | 1110 | 1059 | **642.9** | **198.6** | 2395 | 212.6 |
| U(1) rank 4 · 32 · 4 sectors | 4944 | 4458 | **3355** | **226.4** | 3015 | 232.5 |

</details>

[Shapes, methodology and reproduction](benchmarks/README.md) ·
[Raw CPU and GPU samples](benchmarks/results/popeye.csv) ·
[Apple M5 Max CPU run](benchmarks/README.md#independent-apple-m5-max-run)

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

## Origins

The tensor code and tests were extracted from
[TensorNetworkQuantumSimulator.jl](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/tree/bb8fc49140bfe523c1bff6d93fc4e1ff13095ab6).
The index-based notation follows the conventions of
[ITensors.jl](https://github.com/ITensor/ITensors.jl).
See the [MIT license](LICENSE).
