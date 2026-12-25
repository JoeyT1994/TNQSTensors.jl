# Run against a trusted local archive of f74c625, using the same BLAS,
# CUDA context, and seeded inputs for the two implementations.
length(ARGS) == 3 || error("Usage: compare_factors.jl cpu|gpu|both output.csv path/to/f74c625")
const baseline_dir = abspath(pop!(ARGS))
include("factorizations.jl")

module Baseline
include(joinpath(Main.baseline_dir, "src", "LabelledTensors.jl"))
if Main.mode != "cpu"
    # A nested module is outside Pkg's extension loader. Bind the old
    # CUDA extension to the nested library instead of the installed one.
    path = joinpath(Main.baseline_dir, "ext", "LabelledTensorsCUDAExt.jl")
    source = replace(read(path, String), "import LabelledTensors." => "import ..LabelledTensors.")
    include_string(@__MODULE__, source, path)
end
end
const Prev = Baseline.LabelledTensors
const paired_rounds = 18

function baseline_tensor(A, p, gpu)
    a = reshape(A, p.left..., p.shared...)
    pa = first(permutations(p))
    make(n) = p.sectors == 1 ? Prev.Index(n) : Prev.new_index(n; charges = charges(n, p.sectors))
    l = map(make, p.left)
    r = map(n -> Prev.dag(make(n)), p.shared)
    legs = (l..., r...)
    x = Prev.from_array(permutedims(a, pa), map(i -> legs[i], pa))
    return (gpu ? adapt(CUDA.CuArray, x) : x), l, r
end

function measure_paired(f::F, g::G, sync) where {F, G}
    times = zeros(2, paired_rounds)
    GC.gc()
    for _ in 1:3
        latency(f, sync)
        latency(g, sync)
    end
    for i in 1:paired_rounds
        if isodd(i)
            times[1, i] = latency(f, sync)
            times[2, i] = latency(g, sync)
        else
            times[2, i] = latency(g, sync)
            times[1, i] = latency(f, sync)
        end
    end
    return times
end

function compare_factors(io, p, gpu)
    (; A, x, xl, xr) = factor_input(p, gpu)
    y, yl, yr = baseline_tensor(A, p, gpu)
    sync = gpu ? CUDA.device_synchronize : () -> nothing
    device = gpu ? "GPU" : "CPU"
    layout = p.layout == :grouped ? "grouped" : "interleaved"
    for (kind, op) in ((:QR, qr), (:SVD, svd))
        f = operation(op, y, yl)
        g = operation(op, x, xl)
        for (call, lib, l, r) in ((f, Prev, yl, yr), (g, LT, xl, xr))
            factors = call()
            @assert all(t -> gpu ? t.data isa CUDA.CuArray : t.data isa Array, factors)
            recovered = lib.array(prod(map(lib.to_cpu, factors)), l..., r...)
            @assert norm(reshape(recovered, size(A)) - A) / norm(A) < 1e-11
        end
        times = measure_paired(f, g, sync)
        a, b = median.(eachrow(times))
        println("$device $kind $(p.name) $(p.size) $layout ", round(a; digits=2),
                " → ", round(b; digits=2), " (", round(a / b; digits=3), "x)")
        for (i, version) in enumerate(("previous", "current"))
            println(io, join((device, kind, p.name, p.size, layout, version, times[i, :]...), ','))
        end
        flush(stdout)
        flush(io)
    end
end

open(suite_args[2], "w") do io
    println(io, "device,operation,family,size,layout,version,", join(("us_$i" for i in 1:paired_rounds), ','))
    for gpu in (mode == "both" ? (false, true) : (mode == "gpu",)), p in factor_cases()
        compare_factors(io, p, gpu)
    end
end
