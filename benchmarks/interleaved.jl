# CPU comparison against a checkout of LT before the packing change.
# Run from the repo root with --project=benchmarks -t 4 and pass the
# other checkout's root as the sole argument. See benchmarks/README.md.
length(ARGS) == 1 || error("Provide the path of the earlier LT checkout.")
const baseline = abspath(popfirst!(ARGS))
include("run.jl")

module Previous
using ..Main: baseline
# The pre-packing revision predates the package rename.
if isfile(joinpath(baseline, "src", "LabelledTensors.jl"))
    include(joinpath(baseline, "src", "LabelledTensors.jl"))
    const Library = LabelledTensors
else
    include(joinpath(baseline, "src", "FastSimpleTensors.jl"))
    const Library = FastSimpleTensors
end
end
const Old = Previous.Library

function compare_interleaved(p)
    A, B, ref = inputs(p)
    a, b, _ = labelled(p, A, B, ltindex, LT.dag, LT.from_array)
    x, y, _ = labelled(p, A, B, (n, q) -> Old.Index(n), Old.dag, Old.from_array)
    ops = (operation(*, x, y), operation(*, a, b))
    for f in ops
        norm(f().data - vec(ref)) / norm(ref) < 1e-11 || error("Incorrect product")
    end
    # Hold the workspace only for the allocation measurement. Timed calls
    # have the same weak cache and GC behavior as standalone products.
    bytes = LT.TensorInterface.with_kernel_workspace() do
        map(ops) do f
            f()
            @allocated f()
        end
    end
    GC.gc()
    for f in ops
        f()
        f()
    end
    times = zeros(2, 16)
    for r in axes(times, 2), j in 1:2
        k = mod1(j + r, 2)
        times[k, r] = latency(ops[k], () -> nothing)
    end
    println(join((p.name, p.size, bytes..., median.(eachrow(times))...), ','))
    flush(stdout)
end

println("family,size,old_bytes,new_bytes,old_us,new_us")
for p in problems()
    p.layout != :grouped && p.size >= (p.name == "MPS" ? 256 : 16) && compare_interleaved(p)
end
