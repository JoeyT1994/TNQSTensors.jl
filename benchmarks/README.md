# Tensor benchmarks

This directory contains the [factorization tables](measurements.md#factorization-benchmarks),
[contraction tables](measurements.md#contraction-benchmarks) and [raw samples](results/).
The timings describe the listed hardware, package revisions and thread
settings. Use the scripts below to repeat the measurements on your own system.

- [Weighted splits and randomized SVD](#weighted-splits-and-randomized-svd)
- [Factorizations](#factorizations)
- [Pairwise contractions](#pairwise-tensor-contractions)
- [Interleaved contractions](#small-interleaved-contractions)
- [CPU charge blocks](#cpu-charge-blocks)

## Weighted splits and randomized SVD

[Apple M5 Max samples](results/m5-max-reductions.csv) ·
[Popeye V100S samples](results/popeye-v100s-reductions.csv)

These measurements compare two paths within TNQSTensors 0.1.3.
Both use Julia 1.12.7, four Julia threads, one BLAS thread and `ComplexF64`.
Popeye job 2557910 used a V100S PCIe 32 GB. The M5 Max CPU run used a
different machine. Each ratio compares times within a single column pair.

| Operation | Matrix | Rank | M5 full (μs) | M5 reduced (μs) | Ratio | V100S full (μs) | V100S reduced (μs) | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted split | 8 × 16 | 8 | 7.75 | 4.33 | 1.79× | 266.34 | 68.14 | 3.91× |
| Weighted split | 16 × 32 | 16 | 13.17 | 5.04 | 2.61× | 313.77 | 71.31 | 4.40× |
| Weighted split | 32 × 64 | 32 | 44.54 | 8.50 | 5.24× | 439.80 | 75.51 | 5.82× |
| Weighted split | 64 × 128 | 64 | 248.00 | 19.71 | 12.58× | 770.42 | 109.87 | 7.01× |
| Weighted split | 128 × 256 | 128 | 1816.04 | 63.79 | 28.47× | 1576.17 | 172.12 | 9.16× |
| SVD | 192 × 192 | 12 | 8014.17 | 4427.71 | 1.81× | 21090.36 | 6638.80 | 3.18× |
| SVD | 256 × 256 | 16 | 18776.25 | 7709.88 | 2.44× | 24341.60 | 6371.73 | 3.82× |
| SVD | 512 × 512 | 32 | 126761.00 | 36639.17 | 3.46× | 61279.74 | 9100.35 | 6.73× |
| SVD | 1024 × 512 | 32 | 254526.96 | 67574.12 | 3.77× | 79791.58 | 9914.71 | 8.05× |
| SVD | 256 × 768 | 24 | 50735.08 | 25222.29 | 2.01× | 29274.84 | 7862.53 | 3.72× |

- **Weighted split.** Each gate side has a single diagonal environment.
  The two columns compare a full QR with the identity isometry and the
  same inverse weighting. Both reconstruct the site to relative error
  below `1e-11`. Explicit `qr` still produces a triangular factor.
- **SVD.** Both calls to `factorize_svd` retain the stated rank. One
  computes the full spectrum and the other uses `randomized = true`.
  The inputs are products of two Gaussian factors of the target rank
  with additive Gaussian noise of scale 1/3. The leading singular values
  are well separated from the noise. On these inputs the relative
  Frobenius residuals agree within 0.1% of the full solver's residual.
  Spectra with a slowly decaying tail can give larger differences.
- Times are medians of 31 weighted splits or nine SVDs per path after
  two warm-ups, alternating order. GPU measurements synchronize the
  device before and after each call. Inputs are already on the device.
  Construction of output tensors and SVD error estimation are timed.

Run [reductions.jl](reductions.jl) from the package root in an instantiated
benchmark environment.

```sh
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks -t 4 benchmarks/reductions.jl cpu cpu.csv
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks/gpu -t 4 benchmarks/reductions.jl gpu gpu.csv
```

## Factorizations

[Xeon and V100S samples](results/popeye-compact-factorizations.csv) ·
[Apple M5 Max samples](results/m5-max-compact-factorizations.csv)

Popeye job `2557583` ran LT commit `72b2528` on an Intel Xeon Platinum
8268 and a Tesla V100S PCIe 32 GB. Both devices used Julia 1.12.7, four
Julia threads, one BLAS thread, ITensors 0.9.34 and TensorKit 0.17.5.
The GPU used CUDA.jl 6.6.0. The M5 Max run used the same Julia and thread
settings with ITensors 0.9.32 and TensorKit 0.17.2. The LT package version
remained 0.1.2 across the implementation changes. The earlier results
at `ca3ed37` are available for [Popeye](results/popeye-factorizations.csv)
and [M5 Max](results/m5-max-factorizations.csv). Use the paired measurements
below to compare revisions under the same conditions.

Run the three libraries side by side with the same input coefficients and
the same split into rows and columns. From the repository root, run

```sh
julia --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks -t 4 benchmarks/factorizations.jl cpu factors.csv
julia --startup-file=no benchmarks/report.jl factors.csv
```

For a paired CPU and CUDA run, instantiate `benchmarks/gpu` and use
`--project=benchmarks/gpu` and `both` in place of `cpu`. On Popeye,
`sbatch --gpus=v100s-pcie-32gb:1 benchmarks/gpu/factorizations.sbatch` writes
`factorizations-<job ID>.csv`. The optional `--u1` flag selects only
the charge-conserving case.

- The inputs are `ComplexF64`. The MPS and wide tensors have shape (128, 2, 128).
  The MPS split follows the second leg and the wide split follows the first.
  Each leg of the rank-four input has dimension 16. The interleaved case
  puts legs 1 and 3 on the left and includes the cost of that permutation.
  The U(1) matrix has four independent 128 × 128 diagonal blocks.
- The calls return compact QR, compact SVD or SVD keeping half the smaller
  matrix dimension. The rank limit applies across all charge sectors.
  The benchmark includes construction of the returned tensor factors.
  It excludes creating inputs and checking results.
- Before timing, the script checks every factor's device and reconstructs
  the input from the factors. For truncated SVD the reference is the
  optimal rank-limited reconstruction from a separate dense CPU SVD.
  Relative Frobenius error must be below `1e-11`. Device checks apply
  to inputs and outputs. Libraries may use host work internally.
- Two warm-ups precede 15 timed calls per library with rotating order.
  GPU calls synchronize before and after the operation. The report uses
  medians in microseconds. All samples and errors are in the CSV.

### Implementation and thread settings

The default CPU QR uses LAPACK reflectors directly on small panels and
large near-square matrices. Other shapes retain Julia’s QR implementation.
For charge blocks, native QR and SVD may use Julia threads when BLAS uses
one thread. Blocks factorized at the same time use the reflectors directly
except for large, strongly rectangular ones. User-supplied factorization callbacks still run in charge order.
The library leaves the BLAS thread count unchanged.

On CUDA, dense QR uses a single Householder kernel when both dimensions
are at most 32. Larger splits use cuSOLVER. QR on medium charge blocks
can use up to four task-local CUDA streams. SVD uses cuSOLVER’s batched
Jacobi routine for eligible small matrices and the default solver for
larger ones. The existing CPU fallback for small graded splits applies
when every block has a smaller dimension below 128. The four 128 × 128
blocks measured here stay on the GPU.

### Comparing two revisions

[Paired Xeon and V100S samples](results/popeye-paired-factors.csv) ·
[Paired M5 Max samples](results/m5-max-paired-factors.csv)

`compare_factors.jl` loads a local archive of `f74c625` in a separate
module alongside the current package. Both versions factorize the same
seeded inputs. Each QR and compact SVD must return factors on the input
device and reconstruct the original matrix to relative error below
`1e-11`. After three warm-ups per version, the script measures 18 pairs
and alternates which version goes first. GPU timings synchronize the
device on both sides of each call. The reported speedup divides the
previous median by the current median. The three-library comparison runs
separately, so its medians can differ.

```sh
old=$(mktemp -d)
git archive f74c625 src ext | tar -xf - -C "$old"
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks -t 4 benchmarks/compare_factors.jl cpu paired.csv "$old"
```

For CPU and GPU on the same machine, use `--project=benchmarks/gpu` and
`both`. Run the numerical CUDA tests separately with
`julia --project=benchmarks/gpu -t 4 test/factorizations.jl gpu` and
`julia --project=benchmarks/gpu -t 4 test/reductions.jl gpu`. These
cover both precisions, real and complex inputs, rank deficiency, extreme
QR scales, rectangular shapes, truncation and unequal charge blocks.

## CUDA memory in batched products

The [CUDA memory tests](../test/gpu_memory.jl) check that calls to
`batched_mul!` can reuse their scratch space immediately. They also check
that the original operands and the destination remain usable. Run them
after setting up the GPU environment.

```sh
julia --project=benchmarks/gpu test/gpu_memory.jl
```

On a V100S, four successive products of the form AᴴB with two
8192 × 64 × 108 ComplexF64 arrays gave the following readings. Each
product closes the long axis in 128-row pieces and sums the results.
The caller keeps both inputs and the 64 × 64 × 108 output throughout.

| Version | Before (MiB) | After four products (MiB) | After collection (MiB) |
| --- | ---: | ---: | ---: |
| 0.1.3 | 1734.75 | 10374.75 | 1734.75 |
| 0.1.4 | 1734.75 | 1734.75 | 1734.75 |

These are synchronized CUDA pool **used** bytes in MiB, excluding free
space reserved by the pool. The two transposes (864 MiB each) and the
partial products (432 MiB) still occupy space during a call. The new
transpose and explicit release of reshaped arrays let the pool reuse
that space as soon as the stream finishes with it. The library does
not force garbage collection or synchronize the device to do this.

Popeye jobs `2558938` and `2558946` used Julia 1.12.7 and CUDA.jl 6.6.0.
Each process warmed up the multiplication, collected garbage, then ran
four calls with no explicit collection between them. The regression
test uses smaller arrays and temporarily disables collection to check
that the result is independent of its timing.

## Pairwise tensor contractions

Each row measures one allocating product of two labelled `ComplexF64`
tensors. The three packages receive the same coefficients, physical leg
order and contracted legs. The suite excludes tensor construction, SVD,
gate application, message passing and other simulation work.

In these tables LT means TNQSTensors. Historical CSV files retain the
original library name `FastSimpleTensors` and column names. The report
script accepts either library name. The package UUID and the measured
values are unchanged.

## Shapes

Write the product as `A[L,K] B[K,R]`, summing over all indices in `K`.
Each letter denotes a group of legs. The size column gives `n`, the
bond dimension for the matrix product state (MPS) example.

| Family | L | K | R | Sizes |
| --- | --- | --- | --- | --- |
| Matrix | n | n | n | 16, 64, 256, 1024 |
| MPS | n × 2 | n | 2 × n | 16, 64, 256, 512 |
| Rank 4 | n × n | n × n | n × n | 4, 8, 16, 32 |
| Rank 5 | n × n × 2 | n × n | 2 × n × n | 4, 8, 16, 24 |
| U(1) matrix | 512 | 512 | 512 | 2, 4, 8, 16 or 32 sectors per leg |
| U(1) rank 4 | n × n | n × n | n × n | 8, 16, 24, 32 with 4 sectors per leg |

The interleaved cases use the same data as the grouped ones, with shared
legs moved into the middle of the inputs. For example, a rank-4 contraction
goes from `A[i,j,x,y] B[x,y,k,l]` to `A[i,x,j,y] B[x,k,y,l]`. Both return
the free indices `i,j,k,l`. Any rearrangement needed by the contraction
itself is timed. [The problem definitions](problems.jl) specify all permutations.

The U(1) cases use equal degeneracies in sectors 0 through q−1 on each
leg. Entries vanish unless the total charge of a row matches that of its
column. All three libraries use their native block-sparse storage. The
matrix sweep keeps the dense shape fixed as the sector count increases.

## Measurement

- Use allocating `A * B` for TNQSTensors and ITensors. TensorKit uses
  `TensorMap` composition for grouped contractions and `@tensor` with explicit
  indices for interleaved ones.
- Generate inputs with a seeded Julia `Xoshiro`. Compute a dense reference
  by reshaping the unpermuted inputs into matrices and multiplying on the CPU.
  Restore the output index order and require relative Frobenius error below
  `1e-11` for each library and device before collecting samples.
- Check input and output storage and precision. Keep CUDA inputs on the
  device and disable scalar indexing. Synchronize before the timer and again
  before stopping it. Host transfers for setup and verification are untimed.
- Warm up each operation and the timer. Take 15 individual wall-clock
  samples per library. Rotate the order each round so each package runs
  first five times. Run a full garbage collection before warm-up, leaving
  automatic collection enabled throughout the timed rounds. The median
  includes output allocation and dispatch.
- All times are in microseconds. The smallest displayed median for each
  device is bold. Differences of a few percent can vary across runs.

## Reproduce

Run from the TNQSTensors checkout using Julia 1.12 or later.
Benchmark dependencies live in separate environments.

```sh
julia --startup-file=no --project=benchmarks -e 'using Pkg; Pkg.instantiate()'
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=benchmarks -t 4 benchmarks/run.jl cpu cpu.csv
julia --startup-file=no benchmarks/report.jl cpu.csv
```

For paired measurements, run both devices on the same GPU node. The GPU
environment selects CUDA 12.9 for Popeye. These runs use CUDA.jl without
the optional cuTENSOR extension. On the V100S, cuTENSOR returned
`CUTENSOR_STATUS_NOT_SUPPORTED` for the first interleaved contraction.
The tables use a complete run with the same backend settings throughout.
Use `gpu` in place of `both` for a GPU-only run.

```sh
julia --startup-file=no --project=benchmarks/gpu -e 'using Pkg; Pkg.instantiate()'
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=benchmarks/gpu -t 4 benchmarks/run.jl both paired.csv
julia --startup-file=no benchmarks/report.jl paired.csv --summary
```

On Popeye, `sbatch --gpus=v100s-pcie-32gb:1 benchmarks/gpu/run.sbatch` requests a
single GPU and four CPU cores. The job writes `contractions-<job ID>.csv`.
For a fresh checkout you can precompile on a CPU node first by running
`sbatch --wait benchmarks/gpu/prepare.sbatch` before submitting the GPU job.
Each CSV contains the relative error and all 15 latency samples for every
library, shape and device.

## Small interleaved contractions

LT commit `44837d6` reuses two input buffers and the vectors that
describe a dense CPU product. This applies when both inputs use the
same BLAS element type and ordinary Julia vectors. Every call matches
the labels again and copies the current entries into the required order.
The buffers belong to the task's kernel workspace. Output data and
labels remain independent across calls.

On CUDA a single thread computes each output entry directly from the
input strides. This path applies to products that need reordering, with
the same BLAS element type on both sides and at most six axes per
group (left, shared, right). For matrix dimensions `(m,n) × (n,k)` the
limits are `n ≤ 128`, `m*k ≤ 32768` and `m*n*k ≤ 2^20`. Other products
keep the existing matrix multiplication path. The implementation has no
branches for a particular network, tensor rank or benchmark family.

### What was measured

The [six-case table](measurements.md#small-interleaved-contractions) covers
the standard interleaved cases with at most 2²⁰ multiply-adds. The Xeon and
V100S times come from the paired run at `963e89e` with four Julia threads
and one OpenBLAS thread. The Apple runs used the same thread counts,
Julia 1.12.7, ITensors 0.9.32 and TensorKit 0.17.2.

The first [Apple run](results/m5-max-small.csv) favored LT in five of
six cases. At MPS bond dimension 64 the medians were 248.38 µs for LT
and 211.96 µs for TensorKit. Individual LT samples ranged from 174 to
660 µs. The [repeat](repeat_small.jl) shuffled the order of all six cases
in six passes, warming up and rotating the three packages for 30 calls
per pass. Pooling [all 180 samples](results/m5-max-repeats.csv) per case
gave 195.33 and 198.50 µs respectively.

### Irregular patterns

The initial CPU and GPU measurements below use the contraction code
from `44837d6`. The [CPU follow-up](#reusing-buffers-across-sizes)
uses `79a325a`.

[The separate pattern sweep](patterns.jl) generates six examples for
each of eight combinations of free and contracted leg counts. It varies
dimensions independently, randomizes both orders, and requires at least
one input with interleaved legs. The inputs have ranks 3 through 6 and
one to three shared axes. Each case uses the same seeded `ComplexF64`
entries and physical order for both libraries. TensorKit gets precomputed
index groups via `TensorOperations.tensorcontract`. LT matches labels
inside the timer.

Each case has four warm-ups and 30 timed products per library, alternating
which library goes first. The reference is the dense CPU matrix product
before moving the axes. All [96 Apple results](results/m5-max-patterns.csv)
had relative error below 6e-16. The median across the 48 ratios of
TensorKit time to LT time was 1.57×, with a range of 1.05× to 3.62×.

The [Popeye sweep](results/popeye-patterns.csv) used those same 48
layouts, with the hardware and package versions in the paired run below.
The V100S had lower LT medians in all 48 cases, with a median ratio of
2.02× and a range of 1.29× to 2.65×. On the Xeon the median ratio was
1.35×. TensorKit led on patterns 2, 3, 5, 8, 45 and 46. The largest
relative gap in its favor was pattern 5 at 0.90 µs for TensorKit and 1.10 µs
for LT. All 192 comparisons with the reference had relative error
below 6e-16. The [interleaved tests](../test/interleaved.jl) also
passed 541 checks on CUDA.

### Changing layouts between calls

The `--shuffle` option uses the same inputs and validation, then visits
each pattern once per pass in a new seeded order. Both libraries see
the same order, and they alternate going first. All inputs are prepared
before timing. Each CSV sample column represents one complete pass, so
summing that column for one library gives its total contraction time.

The [shuffled Popeye results](results/popeye-patterns-shuffled.csv)
use the same package code and GPU node as the repeated sweep. The
V100S had the lower LT median in all 48 cases, with ratios from
1.28× to 2.35× and a median of 1.98×. The Xeon had 36 LT wins
with a median ratio of 1.11×. The median sum of 48 calls on the Xeon
was 813.9 µs for LT and 1022.4 µs for TensorKit. Input preparation
and the shuffle are outside the timer. Each GPU call includes
synchronization.

In the [shuffled M5 Max run](results/m5-max-patterns-shuffled.csv),
the median sum over 30 passes was 435.29 µs for LT and 520.92 µs for
TensorKit. LT had the lower median for 47 of 48 patterns. Pattern 29
was effectively tied at 50.54 µs for LT and 50.50 µs for TensorKit.
The median of the 48 per-pattern ratios was 1.53×. This weights each
pattern equally, while the total time gives larger products more weight.

### Reusing buffers across sizes

On Julia 1.11 and later, LT `79a325a` resizes a task's packing vectors
when both the old and new lengths occupy at most 2 MiB per vector.
Larger size changes and Julia 1.10 use fresh storage. Repeated sizes
still reuse the same vectors. This change only affects CPU packing.

The [comparison table](measurements.md#changing-shapes-and-index-orders)
uses this M5 Max run, the original GPU run and a later Xeon run. The
[repeated Xeon sweep](results/popeye-patterns-reuse.csv) and the
[shuffled Xeon sweep](results/popeye-patterns-reuse-shuffled.csv)
ran on a CPU node with the same Xeon Platinum 8268 model, Julia version,
package dependencies and thread counts as the GPU node. Differences
between nodes can affect absolute timings. In the shuffled run,
TensorKit led on two patterns, number 2 (8.59 vs 8.89 µs) and number 3
(3.25 vs 3.30 µs). The [repeated M5 Max sweep](results/m5-max-patterns-reuse.csv)
and [shuffled M5 Max sweep](results/m5-max-patterns-reuse-shuffled.csv)
used the same Apple setup as before. All 384 CPU results had relative
error below 6e-16.

### Shared axes in different orders

The final Xeon runs used the code from `3d6c592` with four Julia threads
and one OpenBLAS thread. If the shared axes are consecutive in one
input, their positions can determine the packing order directly. LT
also reuses the task's live workspace without allocating a new weak
reference for each call. The [repeated run](results/popeye-patterns-order.csv)
had 46 LT wins. The [shuffled run](results/popeye-patterns-order-shuffled.csv)
had 48. The median ratios were 1.37× and 1.75× respectively. All 192
checks against a dense reference had relative error below 5e-16.
Absolute times for both packages varied between runs.

### Reproducing the sweeps

Run the following after instantiating the relevant environment. The
last three commands require a CUDA device.

```sh
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks -t 4 benchmarks/repeat_small.jl cpu repeats.csv
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks -t 4 benchmarks/patterns.jl cpu patterns.csv
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks -t 4 benchmarks/patterns.jl cpu shuffled.csv --shuffle
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks/gpu -t 4 benchmarks/patterns.jl both paired-patterns.csv
OPENBLAS_NUM_THREADS=1 julia --project=benchmarks/gpu -t 4 benchmarks/patterns.jl both shuffled-paired.csv --shuffle
julia --project=benchmarks/gpu test/interleaved.jl gpu
```

## CPU charge blocks

The [U(1) table](measurements.md#u1-contractions-on-cpu) uses the same nine
grouped problems, inputs, numerical checks and rotating execution order
as the full suite. The `--u1` option takes 60 timed samples per case and
library. Each library goes first 20 times. Every input and output uses
native block-sparse storage. The largest relative error among the 216
checked products was below 5e-16.

On Popeye, the dedicated sweep used the Xeon Platinum 8268 on
`pcn-9-01`, ITensors 0.9.34 and TensorKit 0.17.5. This sweep ran
before the dense multiplication change in `963e89e` and used that
commit’s exact charge contraction code. The Apple M5 Max
measurements used `3d6c592`, ITensors 0.9.32 and TensorKit 0.17.2. Both
machines used Julia 1.12.7. All libraries ran in the same process per
comparison with one OpenBLAS thread. Each four-thread median pools 180
samples collected in three fresh Julia processes. Each one-thread median
uses 60 samples. Ratios use unrounded medians, weighting each case equally.

| Measurements | Raw samples |
| --- | --- |
| Xeon 8268 | [1 thread](results/popeye-u1-1t.csv) · [4 threads, run 1](results/popeye-u1-4t.csv) · [4 threads, run 2](results/popeye-u1-4t-r2.csv) · [4 threads, run 3](results/popeye-u1-4t-r3.csv) |
| M5 Max | [1 thread](results/m5-max-plans-u1-1t.csv) · [4 threads, run 1](results/m5-max-plans-u1-4t.csv) · [4 threads, run 2](results/m5-max-plans-u1-4t-r2.csv) · [4 threads, run 3](results/m5-max-plans-u1-4t-r3.csv) |
| Earlier Xeon run at `2cba611` | [1 thread](results/popeye-before-plans-u1-1t.csv) · [4 threads, run 1](results/popeye-before-plans-u1-4t.csv) · [4 threads, run 2](results/popeye-before-plans-u1-4t-r2.csv) · [4 threads, run 3](results/popeye-before-plans-u1-4t-r3.csv) |
| Earlier Apple run at `2cba611` | [1 thread](results/m5-max-u1-1t.csv) · [4 threads, run 1](results/m5-max-u1-4t.csv) · [4 threads, run 2](results/m5-max-u1-4t-r2.csv) · [4 threads, run 3](results/m5-max-u1-4t-r3.csv) |

On the same Xeon node, the earlier four-thread sweep had eight LT wins
and a median ratio of 1.34×. The smallest rank-4 case took 7.94 µs for
LT and 6.95 µs for TensorKit. After the change the medians were 6.51
and 7.60 µs. The new layout and fusion records use stable identities as
cache keys, so repeated lookups can reuse the existing records.

The [Xeon measurements](measurements.md#u1-contractions-on-cpu) use the same cases. Here are the M5 Max
medians in microseconds, with Julia thread counts in parentheses.

| Contraction · size | Sectors | LT (1) | IT (1) | TK (1) | LT (4) | IT (4) | TK (4) | TK/LT (4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matrix · 512 | 2 | 5227 | 5276 | 5238 | 2707 | 5255 | 5222 | 1.93× |
| Matrix · 512 | 4 | 1331 | 1349 | 1328 | 454.1 | 1346 | 1327 | 2.92× |
| Matrix · 512 | 8 | 342.2 | 352.5 | 344.2 | 155.2 | 353.7 | 344.6 | 2.22× |
| Matrix · 512 | 16 | 91.92 | 102.1 | 93.58 | 84.21 | 104.8 | 94.56 | 1.12× |
| Matrix · 512 | 32 | 27.17 | 41.92 | 30.25 | 27.29 | 42.00 | 30.33 | 1.11× |
| Rank 4 · 8 | 4 | 2.62 | 42.60 | 3.92 | 2.71 | 43.12 | 3.96 | 1.46× |
| Rank 4 · 16 | 4 | 94.10 | 149.0 | 95.21 | 82.52 | 150.1 | 95.77 | 1.16× |
| Rank 4 · 24 | 4 | 999.6 | 1139 | 1001 | 518.1 | 1143 | 1006 | 1.94× |
| Rank 4 · 32 | 4 | 5581 | 5847 | 5578 | 2674 | 5834 | 5556 | 2.08× |

LT matches the current labels on every call. For grouped inputs it
reuses the layout and fusion plans for a given pair of input layouts
and number of shared indices. It computes a new result each time.
After fusion, each matching charge contributes one matrix product.
Missing input charges give zero output blocks. The native CPU path
assigns the largest products first and reverses the assignment on
alternate passes so one worker does not get all the large products.
Small products and calls with multithreaded BLAS stay on the calling
Julia task. LT leaves the process-wide BLAS settings unchanged.

To reproduce the measurements, instantiate the CPU benchmark environment
above and run from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=benchmarks -t 1 benchmarks/run.jl cpu u1-1t.csv --u1
for run in 1 2 3; do
    OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=benchmarks -t 4 benchmarks/run.jl cpu "u1-4t-$run.csv" --u1
done
julia --startup-file=no benchmarks/report.jl u1-4t-1.csv
```

## Paired CPU and GPU run on Popeye (v0.1.1)

[Comparison tables](measurements.md#paired-cpu-and-gpu-measurements) ·
[Raw CPU and GPU samples](results/popeye-parallel.csv) ·
[Before CPU parallelism](results/popeye-small.csv) ·
[Before the small-product changes](results/popeye-0.1.1.csv) ·
[v0.1.0 samples](results/popeye.csv)

- Intel Xeon Platinum 8268 at 2.90 GHz, four Julia threads and one OpenBLAS
  thread. NVIDIA Tesla V100S PCIe 32 GB, driver 580.196.11 and CUDA 12.9.
- Julia 1.12.7, TNQSTensors 0.1.1 (LT, commit `963e89e`),
  ITensors 0.9.34 (IT), TensorKit 0.17.5 (TK), NDTensors 0.4.35,
  TensorOperations 5.8.6 and CUDA.jl 6.6.0.
- The nine examples in the paired summary use dimension 256 for matrix
  and MPS contractions, 16 for higher ranks and eight sectors for the
  512 × 512 U(1) matrix. Expand the tables below them for all 37 cases.
- All 222 results passed the reference check. The largest relative error
  was below `4e-16` on CPU and `1.2e-15` on GPU.
- For each result, divide the gap between the 4th and 12th sorted samples
  by the median. The median of those ratios was 12.87% on CPU and 3.43% on
  GPU. The raw samples show the variation in individual cases.
- Popeye's Julia module is a cluster build. CUDA.jl issued a warning
  about the unofficial Julia build during this run.

## Threading and node variation

The [four Julia threads, one BLAS thread](results/xeon-4j1b.csv) and
[one Julia thread, four BLAS threads](results/xeon-1j4b.csv) runs used the
same four-core allocation on a second Xeon Platinum 8268 node (`pcn-9-10`)
using LT `963e89e`.
All three libraries used the same settings within each process. We
also compare LT in the first process to TensorKit in the second to
give each package four available cores through its respective parallel
path. These are separate runs, with 15 warmed calls per case.

Large dense products here cover the 14 cases with matrix or MPS
dimension at least 256, or rank-4 or rank-5 dimension at least 16,
including interleaved layouts. Each cell gives the number of cases
where LT had the lower median and the median TensorKit/LT ratio.

| Threads (Julia / BLAS) | Large dense | U(1) | All 37 |
| --- | ---: | ---: | ---: |
| Both 4 / 1 | 14/14 · 2.88× | 7/9 · 1.60× | 32/37 · 1.60× |
| LT 4 / 1, TensorKit 1 / 4 | 11/14 · 1.12× | 5/9 · 1.02× | 26/37 · 1.10× |
| Both 1 / 4 | 7/14 · 1.00× | 7/9 · 1.00× | 25/37 · 1.01× |

With single-threaded BLAS, LT can split large dense products along
the longer output axis. Each task writes a disjoint region and sums
over the full shared dimension. Multithreaded BLAS handles the whole
product when enabled. LT never changes the global BLAS thread count.

In the paired run on the V100S host (`pcn-16-03`), the CPU had a median U(1) ratio
of 0.98×. The 16-sector matrix measured 365.2 µs for LT and 102.2 µs
for TensorKit, compared with 49.8 and 103.8 µs in the dedicated CPU
sweep. The results show substantial node and run sensitivity. The
measurements do not isolate its cause.

```sh
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=benchmarks -t 4 benchmarks/run.jl cpu xeon-4j1b.csv
OPENBLAS_NUM_THREADS=4 julia --startup-file=no --project=benchmarks -t 1 benchmarks/run.jl cpu xeon-1j4b.csv
```

## Large interleaved contractions

A diagnostic on Popeye measured
11.16 ms to reorder both rank-4 inputs at dimension 32 with fresh CPU
buffers and 5.76 ms with preallocated buffers. The corresponding V100S
measurements were 85 and 82 µs. These are isolated copy timings.

The earlier implementation borrowed two task-local CPU buffers for
dense BLAS operands of at least 1 MiB. Every call repacks the current values and allocates a
fresh result. A garbage collection can reclaim the buffers between
calls. Large contiguous runs use Julia threads when each worker can
handle at least 2 MiB. The GPU packing path is unchanged.

The [focused comparison](interleaved.jl) alternated the previous
implementation (`ba0069b`) and the new implementation in the same
process on the Xeon above. Timings are medians of 16 complete calls
per implementation with the usual cache lifetime. Allocations are
for one additional call with a warm workspace, including the result.
The [three-library suite](measurements.md#paired-cpu-and-gpu-measurements) uses
a separate timing loop. [Focused results](results/interleaved.csv)

| Interleaved case | Before (ms) | After (ms) | Time saved | Before (MiB) | After (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MPS · 256 | 8.23 | 6.89 | 16.4% | 8.00 | 4.00 |
| MPS · 512 | 51.84 | 49.81 | 3.9% | 32.00 | 16.01 |
| Rank 4 · 16 | 1.81 | 1.60 | 11.2% | 3.00 | 1.00 |
| Rank 4 · 32 | 97.76 | 91.00 | 6.9% | 48.00 | 16.01 |
| Rank 5 · 16 | 6.81 | 6.44 | 5.5% | 8.00 | 4.00 |
| Rank 5 · 24 | 67.45 | 64.70 | 4.1% | 40.50 | 20.26 |

On the Apple M5 Max the changes in the three largest interleaved
cases were below 1% relative to v0.1.0 in the [full suite](comparison.md).
The clearest benefit there was lower allocation volume.

To repeat the focused comparison, instantiate the CPU environment as
above and run from the repository root.

```sh
old=$(mktemp -d)
git archive ba0069b src | tar -xf - -C "$old"
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=benchmarks -t 4 benchmarks/interleaved.jl "$old"
```

## Independent Apple M5 Max run

[Compare all 37 cases before and after the v0.1.1 changes](comparison.md).
The tables below retain the v0.1.0 baseline.

[Raw CPU samples](results/m5-max.csv) · Julia 1.12.7 · four Julia threads ·
one OpenBLAS thread · TNQSTensors 0.1.0 (LT) · ITensors 0.9.32 (IT) ·
TensorKit 0.17.2 (TK) · NDTensors 0.4.32 · TensorOperations 5.8.2.

### Dense, grouped legs

| Contraction · size | CPU LT | CPU IT | CPU TK |
| :--- | ---: | ---: | ---: |
| Matrix · 16 | 2.58 | 1.54 | **1.46** |
| Matrix · 64 | 51.83 | 50.83 | **50.54** |
| Matrix · 256 | 2580 | 2586 | **2579** |
| Matrix · 1024 | **159184** | 159322 | 159191 |
| MPS · 16 | 4.46 | 3.79 | **3.62** |
| MPS · 64 | 167.2 | **166.7** | 168.7 |
| MPS · 256 | 10292 | **10276** | 10311 |
| MPS · 512 | 80418 | 80762 | **80375** |
| Rank 4 · 4 | 2.50 | 1.58 | **1.38** |
| Rank 4 · 8 | 42.25 | 41.08 | **40.83** |
| Rank 4 · 16 | **2571** | 2594 | 2584 |
| Rank 4 · 32 | 160807 | 160448 | **160262** |
| Rank 5 · 4 | 4.71 | 4.00 | **3.71** |
| Rank 5 · 8 | 178.2 | 175.4 | **173.3** |
| Rank 5 · 16 | **10117** | 10155 | 10153 |
| Rank 5 · 24 | **114940** | 115173 | 115282 |

### Dense, interleaved legs

| Contraction · size | CPU LT | CPU IT | CPU TK |
| :--- | ---: | ---: | ---: |
| MPS · 16 · interleaved | 6.08 | **5.00** | 5.67 |
| MPS · 64 · interleaved | 179.8 | **174.2** | 175.1 |
| MPS · 256 · interleaved | 10428 | 10514 | **10378** |
| MPS · 512 · interleaved | 81848 | 81962 | **81108** |
| Rank 4 · 4 · interleaved | 3.62 | **2.92** | 3.17 |
| Rank 4 · 8 · interleaved | 48.83 | 49.21 | **48.54** |
| Rank 4 · 16 · interleaved | **2749** | 2790 | 2770 |
| Rank 4 · 32 · interleaved | 163265 | 164250 | **163051** |
| Rank 5 · 4 · interleaved | 6.12 | 5.83 | **5.75** |
| Rank 5 · 8 · interleaved | **196.0** | 199.6 | 200.0 |
| Rank 5 · 16 · interleaved | 10384 | 10395 | **10362** |
| Rank 5 · 24 · interleaved | **116617** | 117017 | 116678 |

### U(1) charge conservation

| Contraction · size | CPU LT | CPU IT | CPU TK |
| :--- | ---: | ---: | ---: |
| U(1) matrix · 512 · 2 sectors | 5205 | 5327 | **5179** |
| U(1) matrix · 512 · 4 sectors | 1320 | 1339 | **1316** |
| U(1) matrix · 512 · 8 sectors | 344.9 | 353.4 | **343.9** |
| U(1) matrix · 512 · 16 sectors | 93.67 | 102.1 | **93.62** |
| U(1) matrix · 512 · 32 sectors | **28.04** | 39.92 | 29.96 |
| U(1) rank 4 · 8 · 4 sectors | 5.67 | 41.62 | **3.79** |
| U(1) rank 4 · 16 · 4 sectors | 114.8 | 149.5 | **95.00** |
| U(1) rank 4 · 24 · 4 sectors | 1088 | 1148 | **1002** |
| U(1) rank 4 · 32 · 4 sectors | 5930 | 5840 | **5572** |
