# Run with --project=benchmarks for CPU or --project=benchmarks/gpu for CUDA.
using LinearAlgebra, Printf, Random, Statistics
using Adapt: adapt
import LabelledTensors as LT
import ITensors as IT
import TensorKit as TK
using TensorKit: ⊗

include("problems.jl")

const u1_only = "--u1" in ARGS
const suite_args = filter(!=("--u1"), ARGS)
const mode = get(suite_args, 1, "cpu")
mode in ("cpu", "gpu", "both") || error("Choose cpu, gpu or both")
if mode != "cpu"
    import CUDA
    CUDA.functional() || error("CUDA is not available")
    CUDA.allowscalar(false)
end

const libraries = ("LabelledTensors", "ITensors", "TensorKit")
const rounds = u1_only ? 60 : 15

# Bind the concrete callable and operands before starting any timers.
operation(f, a, b) = () -> f(a, b)
storage(t::LT.Tensor) = t.data
storage(t::IT.ITensor) = IT.data(t)
storage(t::TK.TensorMap) = t.data

function check_storage(t, gpu)
    data = storage(t)
    eltype(data) == ComplexF64 || error("Expected ComplexF64, got $(eltype(data))")
    if gpu
        data isa CUDA.CuArray || error("Expected CUDA storage, got $(typeof(data))")
    else
        data isa Array || error("Expected host storage, got $(typeof(data))")
    end
end

function prepare(p, gpu)
    A, B, expected = inputs(p)
    a, b, fi = labelled(p, A, B, ltindex, LT.dag, LT.from_array)
    x, y, ii = labelled(p, A, B, itindex, IT.dag, (v, legs) -> IT.ITensor(v, legs...))
    u, v = tensormaps(p, A, B)
    operands = (a, b, x, y, u, v)
    if gpu
        operands = map(t -> adapt(CUDA.CuArray, t), operands)
    end
    foreach(t -> check_storage(t, gpu), operands)
    a, b, x, y, u, v = operands
    operations = (operation(*, a, b), operation(*, x, y), operation(tkproduct(p), u, v))
    # Restore canonical leg order only for the untimed correctness check.
    unpack = (t -> LT.array(t, fi...), t -> IT.array(t, ii...), t -> convert(Array, t))
    errors = map(operations, unpack) do f, dense
        t = f()
        check_storage(t, gpu)
        result = dense(gpu ? adapt(Array, t) : t)
        size(result) == size(expected) || error("Incorrect output shape")
        norm(result - expected) / norm(expected)
    end
    for (name, err) in zip(libraries, errors)
        err < 1e-11 || error("$name failed validation for $p with relative error $err")
    end
    return operations, errors
end

# One allocating operation. Synchronize before the timer and wait for all
# device work before stopping it. Keep the output live through the end.
Base.@noinline function latency(f::F, sync::S) where {F, S}
    sync()
    start = time_ns()
    result = f()
    sync()
    elapsed = time_ns() - start
    Base.donotdelete(result)
    return elapsed / 1000  # microseconds
end

function sample_operations(fs, gpu)
    sync = gpu ? CUDA.device_synchronize : () -> nothing
    # Collect before warm-up. An explicit collection between rounds
    # systematically slows the first call in each round.
    GC.gc()
    for f in fs
        latency(f, sync)
        latency(f, sync)
    end
    times = Matrix{Float64}(undef, 3, rounds)
    for r in 1:rounds
        # Each package runs first, second and third equally often.
        for j in 1:3
            i = mod1(j + r - 1, 3)
            times[i, r] = latency(fs[i], sync)
        end
    end
    return times
end

function measure(io, p, gpu)
    fs, errors = prepare(p, gpu)
    times = sample_operations(fs, gpu)
    device = gpu ? "GPU" : "CPU"
    layout = p.layout == :grouped ? "grouped" : "interleaved"
    for i in 1:3
        row = (device, p.name, p.size, p.sectors, layout, libraries[i], errors[i], times[i, :]...)
        println(io, join(row, ','))
    end
    flush(io)
    @printf("%s %-9s %4d %2d %-12s %10.2f %10.2f %10.2f us   max error %.2e\n",
        device, p.name, p.size, p.sectors, layout, median.(eachrow(times))..., maximum(errors))
    flush(stdout)
end

function run_suite(path)
    println("Julia $VERSION on $(first(Sys.cpu_info()).model), $(Threads.nthreads()) Julia threads, $(BLAS.get_num_threads()) BLAS threads")
    println(BLAS.get_config())
    for m in (LT, IT, TK, IT.NDTensors, TK.TensorOperations)
        println(nameof(m), " ", pkgversion(m))
    end
    if mode != "cpu"
        println(CUDA.name(CUDA.device()), " CUDA.jl ", pkgversion(CUDA), " runtime ", CUDA.runtime_version())
    end
    println("Times in order: ", join(libraries, ", "))
    flush(stdout)
    cases = u1_only ? filter(p -> p.sectors > 1, problems()) : problems()
    devices = mode == "both" ? (false, true) : (mode == "gpu",)
    open(path, "w") do io
        println(io, "device,family,size,sectors,layout,library,relative_error,", join(("us_$r" for r in 1:rounds), ','))
        for gpu in devices, p in cases
            measure(io, p, gpu)
        end
    end
    println("Validated $(3 * length(cases) * length(devices)) results. Samples in $path")
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_suite(get(suite_args, 2, "contractions.csv"))
end
