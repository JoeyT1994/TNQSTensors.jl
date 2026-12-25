# LabelledTensors.jl

LabelledTensors (LT) is a Julia library for contracting and factorizing labelled
tensors. It handles dense arrays, tensors with conserved charges and fermionic
exchange signs. The core uses Adapt.jl, LinearAlgebra and Random.
CUDA.jl adds GPU support. A separate extension converts dense tensors
to and from ITensors.jl.

## Acknowledgments

We used AI coding assistants extensively to develop and optimize this
library. They likely drew heavily on ideas from both
[ITensors.jl](https://github.com/ITensor/ITensors.jl) and
[TensorKit.jl](https://github.com/QuantumKitHub/TensorKit.jl).
We thank the developers and contributors of both projects.

The labelled indices, tags and prime levels follow
[ITensors conventions](https://docs.itensor.org/ITensors/stable/IndexType.html).
The treatment of symmetry sectors and charge blocks shares ideas with
[TensorKit’s tensor maps](https://quantumkithub.github.io/TensorKit.jl/stable/man/tensors/).
The benchmarks below call each library directly on the same input data.

## Installation

This repository is private. With GitHub SSH access, install it in your
Julia environment with the following command.

```julia
using Pkg
Pkg.add(url="git@github.com:JoeyT1994/LabelledTensors.jl.git")
using LabelledTensors
```

The package keeps its original UUID. For a local development checkout,
use `pkg> dev /path/to/LabelledTensors.jl` and restart Julia after the rename.

## Factorization benchmarks

LabelledTensors (LT), ITensors (IT) and TensorKit (TK) each factorized
the same eight `ComplexF64` inputs using their own APIs. LT had the lowest
median QR time on all eight inputs on the Xeon, M5 Max and V100S.
On the V100S, TensorKit took 2.43× as long for 32 × 32 QR and 1.50× as
long for four-sector QR. The other six GPU QR differences between LT and
TensorKit were under 2.5% and may vary between runs.

**When does the GPU help?** With inputs already on the device, the V100S
beat the Xeon in seven of eight LT QR cases. Dense 512 × 512 QR took
3.76 ms on the GPU and 29.36 ms on the CPU (7.8×). At 32 × 32, the CPU
was faster at 58 μs versus 126 μs. For compact SVD the GPU was faster
only on the dense 512 × 512 input, taking 65.08 ms versus 147.29 ms.
With four U(1) sectors the CPU took 8.12 ms and the GPU took 38.75 ms.

| Operation | Xeon IT/LT | Xeon TK/LT | V100S IT/LT | V100S TK/LT | M5 Max IT/LT | M5 Max TK/LT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact QR | 1.446× | 1.414× | 1.086× | 1.014× | 1.173× | 1.200× |
| Compact SVD | 1.080× | 1.030× | 1.006× | 1.000× | 1.034× | 1.009× |
| Half-rank SVD | 1.066× | 1.031× | 1.007× | 1.038× | 1.027× | 1.017× |

Ratios above one favor LT. We divided the median time for ITensors
or TensorKit by LT’s median on each input, then took the median of those
eight ratios. The tables below show **microseconds per call** with the
lowest median in bold for each device.

<details>
<summary>Changes since f74c625 · previous time divided by current time</summary>

In a separate run, we alternated LT revisions `f74c625` and `72b2528`
on identical inputs in one process for 18 pairs. With four Julia threads
and single-threaded BLAS, independent charge blocks can run concurrently.
On the M5 Max this reduced U(1) SVD from 10.50 ms to 3.40 ms. A single
GPU kernel now handles QR up to 32 × 32, reducing that case from 307 μs
to 122 μs. Running four independent QR blocks on separate CUDA streams
reduced the 512 × 512 U(1) case from 4.39 ms to 2.57 ms. Larger dense GPU
SVD times were essentially unchanged.

| Input | Xeon QR | V100S QR | M5 Max QR | Xeon SVD | V100S SVD | M5 Max SVD |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 32 | 1.808× | 2.523× | 2.038× | 1.010× | 1.334× | 0.989× |
| 128 × 128 | 1.009× | 1.029× | 1.015× | 1.000× | 1.001× | 0.990× |
| 512 × 512 | 1.187× | 1.012× | 1.197× | 1.024× | 0.998× | 1.001× |
| MPS | 1.007× | 1.040× | 1.011× | 1.005× | 1.000× | 0.999× |
| Wide | 1.000× | 1.026× | 1.005× | 0.996× | 1.000× | 0.999× |
| Rank 4 grouped | 1.128× | 1.024× | 1.131× | 0.986× | 1.001× | 1.000× |
| Rank 4 interleaved | 1.128× | 1.018× | 1.125× | 0.993× | 1.000× | 1.003× |
| U(1) · 4 sectors | 1.420× | 1.710× | 1.689× | 2.469× | 1.000× | 3.087× |

[Paired Xeon and V100S samples](benchmarks/results/popeye-paired-factors.csv) ·
[Paired M5 Max samples](benchmarks/results/m5-max-paired-factors.csv)

</details>

<details>
<summary>CPU and GPU timings · Xeon Platinum 8268 and Tesla V100S 32 GB</summary>

Julia 1.12.7, four Julia threads, one BLAS thread, IT 0.9.34,
TK 0.17.5 and CUDA.jl 6.6.0. Both devices ran on the same node.
All 144 relative reconstruction errors were below 1.59 × 10⁻¹⁴.

### QR

| Input · matrix shape | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 32 × 32 | **58.07** | 135.8 | 111.2 | **125.6** | 371.2 | 305.6 |
| Matrix · 128 × 128 | **1425** | 1957 | 1758 | **1328** | 1419 | 1346 |
| Matrix · 512 × 512 | **29362** | 42437 | 41746 | **3757** | 3992 | 3771 |
| MPS · 256 × 128 | **2561** | 3706 | 3104 | **742.5** | 859.2 | 759.3 |
| Wide · 128 × 256 | **1686** | 2047 | 2136 | **1124** | 1229 | 1134 |
| Rank 4 · 256 × 256 · grouped | **5798** | 8961 | 8202 | **1505** | 1622 | 1521 |
| Rank 4 · 256 × 256 · interleaved | **5407** | 7330 | 7644 | **1512** | 1614 | 1533 |
| U(1) · 512 × 512 · 4 sectors | **3900** | 6333 | 6047 | **2870** | 4599 | 4304 |

### SVD

| Input · matrix shape | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 32 × 32 | 226.6 | 265.6 | **217.3** | **1731** | 2401 | 2312 |
| Matrix · 128 × 128 | **4273** | 4861 | 4459 | **9946** | 10025 | 9952 |
| Matrix · 512 × 512 | **147290** | 154729 | 149712 | **65082** | 65228 | 65142 |
| MPS · 256 × 128 | **7288** | 7850 | 7531 | 12111 | 12288 | **12037** |
| Wide · 128 × 256 | **7713** | 8172 | 7917 | 11530 | 11601 | **11438** |
| Rank 4 · 256 × 256 · grouped | **20401** | 22091 | 20758 | **24074** | 24217 | 24096 |
| Rank 4 · 256 × 256 · interleaved | **20255** | 21822 | 21108 | **24040** | 24183 | 24042 |
| U(1) · 512 × 512 · 4 sectors | **8117** | 19913 | 15951 | 38753 | 39016 | **38745** |

### Half-rank SVD

| Input · matrix shape | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 32 × 32 | 231.3 | 260.1 | **228.2** | **1761** | 2445 | 2840 |
| Matrix · 128 × 128 | **4409** | 4838 | 4616 | **9699** | 9782 | 10194 |
| Matrix · 512 × 512 | **148982** | 155477 | 151096 | **65198** | 65283 | 65686 |
| MPS · 256 × 128 | **7143** | 7654 | 7473 | **11498** | 11628 | 11991 |
| Wide · 128 × 256 | **7783** | 8154 | 7996 | **11577** | 11644 | 12041 |
| Rank 4 · 256 × 256 · grouped | **20731** | 22002 | 21382 | **24108** | 24249 | 24599 |
| Rank 4 · 256 × 256 · interleaved | **20533** | 21735 | 21161 | **23998** | 24132 | 24496 |
| U(1) · 512 × 512 · 4 sectors | **7255** | 16573 | 15847 | **38873** | 39227 | 40244 |

</details>

<details>
<summary>CPU timings · Apple M5 Max</summary>

Julia 1.12.7, four Julia threads, one OpenBLAS thread, IT 0.9.32
and TK 0.17.2. All 72 relative reconstruction errors were below
7.32 × 10⁻¹⁵.

### QR

| Input · matrix shape | CPU LT | CPU IT | CPU TK |
| :--- | ---: | ---: | ---: |
| Matrix · 32 × 32 | **24.42** | 69.54 | 49.17 |
| Matrix · 128 × 128 | **876.1** | 965.1 | 959.0 |
| Matrix · 512 × 512 | **33778** | 40967 | 41697 |
| MPS · 256 × 128 | **2036** | 2147 | 2180 |
| Wide · 128 × 256 | **1342** | 1375 | 1449 |
| Rank 4 · 256 × 256 · grouped | **5128** | 6063 | 6149 |
| Rank 4 · 256 × 256 · interleaved | **5208** | 6058 | 6251 |
| U(1) · 512 × 512 · 4 sectors | **2053** | 3877 | 3754 |

### SVD

| Input · matrix shape | CPU LT | CPU IT | CPU TK |
| :--- | ---: | ---: | ---: |
| Matrix · 32 × 32 | 94.29 | 112.5 | **90.29** |
| Matrix · 128 × 128 | **2607** | 2722 | 2625 |
| Matrix · 512 × 512 | **127267** | 129328 | 128151 |
| MPS · 256 × 128 | **5779** | 5912 | 5840 |
| Wide · 128 × 256 | 6143 | 6281 | **6125** |
| Rank 4 · 256 × 256 · grouped | **18896** | 19549 | 19091 |
| Rank 4 · 256 × 256 · interleaved | **18901** | 19527 | 19304 |
| U(1) · 512 × 512 · 4 sectors | **3382** | 11101 | 10635 |

### Half-rank SVD

| Input · matrix shape | CPU LT | CPU IT | CPU TK |
| :--- | ---: | ---: | ---: |
| Matrix · 32 × 32 | 95.21 | 113.2 | **92.67** |
| Matrix · 128 × 128 | **2587** | 2641 | 2649 |
| Matrix · 512 × 512 | **127606** | 129467 | 128805 |
| MPS · 256 × 128 | **5780** | 5851 | 5897 |
| Wide · 128 × 256 | **6129** | 6277 | 6183 |
| Rank 4 · 256 × 256 · grouped | **18890** | 19611 | 19178 |
| Rank 4 · 256 × 256 · interleaved | **18995** | 19548 | 19343 |
| U(1) · 512 × 512 · 4 sectors | **3334** | 11016 | 10874 |

</details>

We timed 15 calls per library after two warm-ups, rotating library order.
For half-rank SVD we checked the factors against an independent optimal
rank-limited approximation.

[Xeon and V100S data](benchmarks/results/popeye-compact-factorizations.csv) ·
[M5 Max data](benchmarks/results/m5-max-compact-factorizations.csv) ·
[Method and reproduction instructions](benchmarks/README.md#factorizations)

## Contraction benchmarks

### Small interleaved contractions

For the six small interleaved products below, LT had lower median
times than TensorKit (TK) on both the Xeon and the V100S. The median
of the six TensorKit/LT time ratios was **1.22× on CPU and 2.02× on GPU**.

When shared and free legs are mixed, LT reuses CPU buffers for index
matching and data movement. For small GPU products a single kernel
reads the inputs in their original order and writes the result directly.

Times are **microseconds per product**. Lower is better. Xeon and V100S
results use 15 warmed calls. The M5 Max figures use a [180-call repeat](benchmarks/README.md#what-was-measured).
At MPS bond dimension 64 the Apple result changed order between runs.

| Contraction | Xeon LT | Xeon TK | V100S LT | V100S TK | M5 Max LT | M5 Max TK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPS · 16 | 6.17 | 7.29 | 17.77 | 41.18 | 3.79 | 5.46 |
| MPS · 64 | 144.60 | 157.06 | 28.90 | 49.52 | 195.33 | 198.50 |
| Rank 4 · 4 | 3.07 | 4.30 | 18.15 | 41.44 | 1.42 | 3.08 |
| Rank 4 · 8 | 61.56 | 107.55 | 28.60 | 50.48 | 45.92 | 48.46 |
| Rank 5 · 4 | 6.80 | 8.61 | 18.16 | 44.33 | 4.17 | 5.75 |
| Rank 5 · 8 | 138.06 | 157.18 | 28.82 | 49.01 | 196.25 | 199.21 |

### Changing shapes and index orders

The [irregular sweep](benchmarks/README.md#irregular-patterns) covers
48 dense patterns with ranks 3–6 and one to three shared legs. We timed
each pattern repeatedly, then ran a [shuffled sweep](benchmarks/README.md#changing-layouts-between-calls)
that changes the layout between calls. Each pattern has 30 samples per
library in each sweep.

A win means LT had the lower median time. Each ratio is the median
of the 48 TensorKit/LT time ratios. The last two columns show the
median total time for one shuffled pass through all 48 products.

| Hardware | Repeated wins | Repeated ratio | Shuffled wins | Shuffled ratio | LT pass (µs) | TK pass (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Xeon 8268 | 46/48 | 1.37× | 48/48 | 1.75× | 795.4 | 1357.9 |
| V100S | 48/48 | 2.02× | 48/48 | 1.98× | 1521.2 | 2889.2 |
| M5 Max | 48/48 | 1.52× | 48/48 | 1.72× | 384.6 | 527.1 |

The [Xeon run](benchmarks/README.md#shared-axes-in-different-orders)
includes the latest packing changes. The M5 Max and V100S rows use the
earlier versions documented in the benchmark notes. The GPU pass took
longer than either CPU pass with synchronization after each product.

### U(1) contractions on CPU

On a **Xeon Platinum 8268**, LT had the lowest median time in all nine
grouped cases in each of three four-thread runs. The median TensorKit/LT
time ratio was **1.80×** with four Julia threads and **1.02×** with one.
OpenBLAS used one thread throughout. The largest gains came from running
independent charge blocks in parallel.

These results varied across nodes. In the shorter [37-case suite](#paired-cpu-and-gpu-measurements),
LT led TensorKit in seven of nine U(1) cases on a second Xeon node
and four of nine on the CPU of the V100S host. The [threading comparison](benchmarks/README.md#threading-and-node-variation)
includes a separate run with four BLAS threads. In that comparison
LT with four Julia threads led TensorKit with four BLAS threads in
five of nine U(1) cases, with a median ratio of 1.02×.

Times are **microseconds per product**. IT denotes ITensors and TK
denotes TensorKit. Parentheses give the Julia thread count. Each
one-thread median uses 60 samples. Four-thread medians pool 180
samples from three processes. Ratios use unrounded medians.

| Contraction · size | Sectors | LT (1) | IT (1) | TK (1) | LT (4) | IT (4) | TK (4) | TK/LT (4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 512 | 2 | 2976 | 3343 | 3603 | 1777 | 3491 | 3073 | 1.73× |
| Matrix · 512 | 4 | 1152 | 1461 | 1154 | 541.5 | 1472 | 1161 | 2.14× |
| Matrix · 512 | 8 | 249.7 | 350.9 | 250.0 | 149.3 | 376.0 | 269.2 | 1.80× |
| Matrix · 512 | 16 | 94.93 | 163.1 | 97.98 | 49.80 | 166.7 | 103.8 | 2.08× |
| Matrix · 512 | 32 | 38.47 | 97.94 | 42.96 | 38.89 | 99.54 | 43.27 | 1.11× |
| Rank 4 · 8 | 4 | 5.69 | 115.3 | 6.96 | 6.51 | 127.1 | 7.60 | 1.17× |
| Rank 4 · 16 | 4 | 79.60 | 259.5 | 81.03 | 80.47 | 283.1 | 91.21 | 1.13× |
| Rank 4 · 24 | 4 | 643.6 | 1095 | 639.0 | 471.8 | 1506 | 954.5 | 2.02× |
| Rank 4 · 32 | 4 | 3255 | 4460 | 3266 | 1640 | 4779 | 3363 | 2.05× |

On the [M5 Max](benchmarks/README.md#cpu-charge-blocks), the corresponding
median ratios were **1.93×** with four Julia threads and **1.01×** with
one. The suite uses equal degeneracies within each leg. Uneven sector
sizes can change the balance of work between threads.

### Paired CPU and GPU measurements

We timed 37 pairwise contractions in **LabelledTensors** (LT),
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

| Contraction · size | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 256 | **1531** | 1980 | 1890 | **64.22** | 66.49 | 65.85 |
| MPS · 256 | **3414** | 5750 | 5619 | **138.2** | 140.4 | 140.2 |
| Rank 4 · 16 | **937.1** | 1537 | 1496 | **63.87** | 66.71 | 65.54 |
| Rank 5 · 16 | **3659** | 6347 | 6272 | **122.5** | 125.4 | 123.9 |
| MPS · 256 · interleaved | **4332** | 6669 | 6396 | 138.4 | 142.6 | **137.5** |
| Rank 4 · 16 · interleaved | **1220** | 1896 | 1986 | **74.32** | 76.18 | 75.18 |
| Rank 5 · 16 · interleaved | **3971** | 6551 | 6161 | 133.1 | 135.7 | **130.0** |
| U(1) matrix · 512 · 8 sectors | 407.0 | 355.7 | **259.1** | **33.24** | 193.6 | 179.1 |
| U(1) rank 4 · 16 · 4 sectors | 269.9 | 267.8 | **83.84** | **49.22** | 2139 | 151.6 |

On this node, LT had the lowest median CPU time in 31 of 37 cases.
On the V100S, LT led both other packages on all nine U(1) products.
The dense results were closer. For example, TensorKit took 130.0 µs
for the interleaved rank-5 product at dimension 16 and LT took 133.1 µs.
Small differences can vary across runs.

<details>
<summary>Dense, grouped legs (16 cases)</summary>

| Contraction · size | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 16 | **1.84** | 2.73 | 2.49 | **30.41** | 32.31 | 31.16 |
| Matrix · 64 | **33.06** | 34.00 | 34.01 | **40.62** | 42.81 | 41.76 |
| Matrix · 256 | **1531** | 1980 | 1890 | **64.22** | 66.49 | 65.85 |
| Matrix · 1024 | **24780** | 85703 | 85335 | 1737 | 1733 | **1644** |
| MPS · 16 | **4.18** | 5.63 | 5.21 | **28.96** | 30.98 | 30.78 |
| MPS · 64 | 202.5 | 128.1 | **122.8** | **39.54** | 41.90 | 41.04 |
| MPS · 256 | **3414** | 5750 | 5619 | **138.2** | 140.4 | 140.2 |
| MPS · 512 | **13525** | 42955 | 42752 | **896.6** | 899.9 | 898.2 |
| Rank 4 · 4 | **2.03** | 3.48 | 2.76 | **28.33** | 30.29 | 29.50 |
| Rank 4 · 8 | **36.25** | 38.40 | 37.08 | **39.28** | 41.10 | 40.21 |
| Rank 4 · 16 | **937.1** | 1537 | 1496 | **63.87** | 66.71 | 65.54 |
| Rank 4 · 32 | **25305** | 85822 | 86047 | 1634 | 1634 | **1633** |
| Rank 5 · 4 | **9.47** | 11.39 | 9.93 | **30.11** | 31.49 | 30.35 |
| Rank 5 · 8 | **104.2** | 107.9 | 105.4 | **37.22** | 39.22 | 39.49 |
| Rank 5 · 16 | **3659** | 6347 | 6272 | **122.5** | 125.4 | 123.9 |
| Rank 5 · 24 | **17822** | 58856 | 58820 | 983.1 | **982.7** | 1001 |

</details>

<details>
<summary>Dense, interleaved legs (12 cases)</summary>

| Contraction · size | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MPS · 16 · interleaved | **6.17** | 10.26 | 7.29 | **17.77** | 43.76 | 41.18 |
| MPS · 64 · interleaved | **144.6** | 168.9 | 157.1 | **28.90** | 53.22 | 49.52 |
| MPS · 256 · interleaved | **4332** | 6669 | 6396 | 138.4 | 142.6 | **137.5** |
| MPS · 512 · interleaved | **27312** | 47862 | 43631 | **833.6** | 850.8 | 844.5 |
| Rank 4 · 4 · interleaved | **3.07** | 7.11 | 4.30 | **18.15** | 45.66 | 41.44 |
| Rank 4 · 8 · interleaved | **61.56** | 105.2 | 107.6 | **28.60** | 53.50 | 50.48 |
| Rank 4 · 16 · interleaved | **1220** | 1896 | 1986 | **74.32** | 76.18 | 75.18 |
| Rank 4 · 32 · interleaved | **38138** | 97262 | 87760 | **1536** | 1564 | 1557 |
| Rank 5 · 4 · interleaved | **6.80** | 11.55 | 8.61 | **18.16** | 47.34 | 44.33 |
| Rank 5 · 8 · interleaved | **138.1** | 162.7 | 157.2 | **28.82** | 53.42 | 49.01 |
| Rank 5 · 16 · interleaved | **3971** | 6551 | 6161 | 133.1 | 135.7 | **130.0** |
| Rank 5 · 24 · interleaved | **30479** | 63141 | 59894 | **949.6** | 971.6 | 978.5 |

</details>

<details>
<summary>U(1) charge conservation (9 cases)</summary>

| Contraction · size | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| U(1) matrix · 512 · 2 sectors | 3091 | 3355 | **2948** | **101.7** | 119.5 | 105.0 |
| U(1) matrix · 512 · 4 sectors | **445.5** | 1042 | 832.5 | **85.34** | 115.5 | 98.87 |
| U(1) matrix · 512 · 8 sectors | 407.0 | 355.7 | **259.1** | **33.24** | 193.6 | 179.1 |
| U(1) matrix · 512 · 16 sectors | 365.2 | 162.7 | **102.2** | **26.56** | 283.3 | 256.4 |
| U(1) matrix · 512 · 32 sectors | **43.55** | 98.61 | 44.32 | **29.29** | 523.4 | 472.5 |
| U(1) rank 4 · 8 · 4 sectors | **5.31** | 114.5 | 6.50 | **38.42** | 2147 | 131.4 |
| U(1) rank 4 · 16 · 4 sectors | 269.9 | 267.8 | **83.84** | **49.22** | 2139 | 151.6 |
| U(1) rank 4 · 24 · 4 sectors | 643.6 | 1082 | **632.6** | **170.0** | 2431 | 208.9 |
| U(1) rank 4 · 32 · 4 sectors | **1617** | 4254 | 3219 | **186.7** | 3003 | 223.1 |

</details>

[Shapes, methodology and reproduction](benchmarks/README.md) ·
[Raw CPU and GPU samples](benchmarks/results/popeye-parallel.csv) ·
[Before CPU parallelism](benchmarks/results/popeye-small.csv) ·
[Before the small-product changes](benchmarks/results/popeye-0.1.1.csv) ·
[v0.1.0 baseline](benchmarks/results/popeye.csv) ·
[Apple M5 Max version comparison](benchmarks/comparison.md)

## Getting started

From a checkout of this repository, run
`julia --project=. -e 'using Pkg; Pkg.instantiate()'` and start
`julia --project=.`. To use the checkout in another Julia environment, run
`pkg> dev /path/to/LabelledTensors.jl` there.

### Contract two tensors

A shared index tells `*` which dimensions to sum over. Two calls to
`Index(2)` give distinct indices, even if their dimensions and tags match.

```julia
using LabelledTensors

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
using LabelledTensors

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
using LabelledTensors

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
  `LabelledTensors.Tensor(it)` to convert dense tensors. Both conversions
  copy the data and preserve shared index IDs and prime levels. Graded
  indices are unsupported by this conversion.

## Tests

Run `julia --project=. -e 'using Pkg; Pkg.test()'` for the core suite.
In an environment containing both packages, run `test/itensors.jl` with
and without the argument `first` to check both import orders.

The [benchmark instructions](benchmarks/README.md) cover validation of
contractions, QR, SVD and truncated SVD on CPU and CUDA.

## Code origins

The tensor code and tests were extracted from
[TensorNetworkQuantumSimulator.jl](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/tree/bb8fc49140bfe523c1bff6d93fc4e1ff13095ab6).
See the [MIT license](LICENSE).
