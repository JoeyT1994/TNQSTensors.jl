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

LabelledTensors (LT), ITensors (IT) and TensorKit (TK) each factorized the
same eight `ComplexF64` inputs with their own APIs. On Popeye, LT had the
lowest median in 21 of 24 comparisons on the Xeon and 11 of 24 on the
V100S. TensorKit led all eight GPU QR cases. LT led all eight GPU
half-rank SVD cases. Compact SVD on the GPU was effectively tied between
LT and TensorKit.

**When does the GPU help?** For LT on a dense 512 × 512 matrix, QR fell
from 34.23 ms to 3.81 ms (8.97×) and compact SVD from 149.48 ms to
64.67 ms (2.31×). With the same matrix dimensions split into four U(1)
sectors, compact SVD took 15.78 ms on the CPU and 38.29 ms on the GPU.
The Xeon was faster for both SVD variants on seven of the eight inputs.

| Operation | Xeon IT/LT | Xeon TK/LT | V100S IT/LT | V100S TK/LT | M5 Max IT/LT | M5 Max TK/LT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Compact QR | 1.222× | 1.221× | 1.057× | 0.985× | 1.039× | 1.060× |
| Compact SVD | 1.078× | 1.023× | 1.007× | 1.000× | 1.029× | 1.008× |
| Half-rank SVD | 1.074× | 1.028× | 1.006× | 1.038× | 1.024× | 1.010× |

Ratios above one favor LT. For each input we divided the other library’s
median time by LT’s, then took the median of the eight ratios. Small gaps
can vary between runs. Tables below show **microseconds per call** with
the lowest median in bold for each device.

<details>
<summary>Paired CPU and GPU timings · Xeon Platinum 8268 and Tesla V100S 32 GB</summary>

Julia 1.12.7, four Julia threads, one BLAS thread, LT 0.1.2, IT 0.9.34,
TK 0.17.5 and CUDA.jl 6.6.0. Both devices ran on the same node.
All 144 relative reconstruction errors were below 1.48 × 10⁻¹⁴.

### QR

| Input · matrix shape | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 32 × 32 | **98.48** | 125.9 | 106.1 | 322.1 | 372.6 | **307.9** |
| Matrix · 128 × 128 | **1512** | 2057 | 1807 | 1303 | 1358 | **1285** |
| Matrix · 512 × 512 | **34231** | 40279 | 41411 | 3815 | 4095 | **3785** |
| MPS · 256 × 128 | **2098** | 2582 | 2646 | 783.9 | 870.0 | **760.9** |
| Wide · 128 × 256 | **1704** | 2048 | 2147 | 1157 | 1230 | **1136** |
| Rank 4 · 256 × 256 · grouped | **6006** | 7526 | 7403 | 1543 | 1623 | **1525** |
| Rank 4 · 256 × 256 · interleaved | **6302** | 7455 | 7912 | 1556 | 1623 | **1535** |
| U(1) · 512 × 512 · 4 sectors | **5317** | 6451 | 6111 | 4325 | 4508 | **4254** |

### SVD

| Input · matrix shape | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 32 × 32 | 231.4 | 263.0 | **223.8** | 2295 | 2368 | **2291** |
| Matrix · 128 × 128 | **4669** | 5293 | 4827 | 9563 | 9635 | **9562** |
| Matrix · 512 × 512 | **149475** | 152307 | 150212 | **64671** | 64768 | 64704 |
| MPS · 256 × 128 | **7137** | 7666 | 7321 | 11337 | 11491 | **11270** |
| Wide · 128 × 256 | **7722** | 8188 | 7953 | 11319 | 11384 | **11317** |
| Rank 4 · 256 × 256 · grouped | **20272** | 21938 | 20702 | 23824 | 23918 | **23790** |
| Rank 4 · 256 × 256 · interleaved | **20283** | 22182 | 21120 | **23772** | 23882 | 23791 |
| U(1) · 512 × 512 · 4 sectors | 15780 | 16771 | **15502** | **38291** | 38597 | 38323 |

### Half-rank SVD

| Input · matrix shape | CPU LT | CPU IT | CPU TK | GPU LT | GPU IT | GPU TK |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 32 × 32 | 247.4 | 273.4 | **242.3** | **2340** | 2408 | 2800 |
| Matrix · 128 × 128 | **4668** | 5200 | 4980 | **9595** | 9680 | 10089 |
| Matrix · 512 × 512 | **147847** | 151912 | 149606 | **64722** | 64879 | 65240 |
| MPS · 256 × 128 | **7166** | 7676 | 7464 | **11286** | 11401 | 11771 |
| Wide · 128 × 256 | **8371** | 8749 | 8621 | **11502** | 11549 | 11980 |
| Rank 4 · 256 × 256 · grouped | **20357** | 21939 | 20872 | **23834** | 23956 | 24318 |
| Rank 4 · 256 × 256 · interleaved | **20363** | 21915 | 21423 | **23818** | 23930 | 24310 |
| U(1) · 512 × 512 · 4 sectors | **16775** | 17749 | 17077 | **38542** | 38837 | 39831 |

</details>

<details>
<summary>CPU timings · Apple M5 Max</summary>

Julia 1.12.7, four Julia threads, one OpenBLAS thread, LT 0.1.2,
IT 0.9.32 and TK 0.17.2. LT led 21 of 24 comparisons. TensorKit led
all three on the 32 × 32 matrix. All relative reconstruction errors
were below 7.32 × 10⁻¹⁵.

### QR

| Input · matrix shape | CPU LT | CPU IT | CPU TK |
| :--- | ---: | ---: | ---: |
| Matrix · 32 × 32 | 52.21 | 73.58 | **49.42** |
| Matrix · 128 × 128 | **915.4** | 999.7 | 1001 |
| Matrix · 512 × 512 | **41754** | 42101 | 42858 |
| MPS · 256 × 128 | **2111** | 2194 | 2241 |
| Wide · 128 × 256 | **1386** | 1435 | 1505 |
| Rank 4 · 256 × 256 · grouped | **5906** | 6089 | 6227 |
| Rank 4 · 256 × 256 · interleaved | **6058** | 6297 | 6413 |
| U(1) · 512 × 512 · 4 sectors | **3668** | 4208 | 3901 |

### SVD

| Input · matrix shape | CPU LT | CPU IT | CPU TK |
| :--- | ---: | ---: | ---: |
| Matrix · 32 × 32 | 105.0 | 128.5 | **99.04** |
| Matrix · 128 × 128 | **2718** | 2818 | 2727 |
| Matrix · 512 × 512 | **130878** | 133090 | 131907 |
| MPS · 256 × 128 | **5947** | 6054 | 6028 |
| Wide · 128 × 256 | **6305** | 6458 | 6322 |
| Rank 4 · 256 × 256 · grouped | **19347** | 19958 | 19506 |
| Rank 4 · 256 × 256 · interleaved | **19462** | 19989 | 19710 |
| U(1) · 512 × 512 · 4 sectors | **10722** | 11215 | 10848 |

### Half-rank SVD

| Input · matrix shape | CPU LT | CPU IT | CPU TK |
| :--- | ---: | ---: | ---: |
| Matrix · 32 × 32 | 100.4 | 116.9 | **93.92** |
| Matrix · 128 × 128 | **2693** | 2762 | 2728 |
| Matrix · 512 × 512 | **131608** | 133035 | 132357 |
| MPS · 256 × 128 | **5968** | 6081 | 6028 |
| Wide · 128 × 256 | **6315** | 6435 | 6339 |
| Rank 4 · 256 × 256 · grouped | **19448** | 19961 | 19656 |
| Rank 4 · 256 × 256 · interleaved | **19473** | 19919 | 19851 |
| U(1) · 512 × 512 · 4 sectors | **10776** | 11148 | 10908 |

</details>

We timed 15 calls after two warm-ups. For half-rank SVD the reference
is the optimal rank-limited approximation. Each CSV includes the samples
and reconstruction errors.

[Xeon and V100S data](benchmarks/results/popeye-factorizations.csv) ·
[M5 Max data](benchmarks/results/m5-max-factorizations.csv) ·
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
