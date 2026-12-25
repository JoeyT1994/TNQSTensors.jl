# Repeat the six smallest interleaved cases from the standard CPU suite.
include("run.jl")

function repeat_small(io)
    println(io, "family,size,round,FST_us,IT_us,TK_us")
    rng = Xoshiro(492)
    cases = [p for p in problems() if p.layout != :grouped &&
        prod(p.left) * prod(p.shared) * prod(p.right) <= 2^20]
    for rep in 1:6, p in shuffle(rng, cases)
        ops, _ = prepare(p, false)
        GC.gc()
        for f in ops, _ in 1:5
            latency(f, () -> nothing)
        end
        for r in 1:30
            timings = zeros(3)
            for c in 1:3
                i = mod1(r+c+rep, 3)
                timings[i] = latency(ops[i], () -> nothing)
            end
            println(io, join((p.name, p.size, 30*(rep-1)+r, timings...), ','))
        end
        flush(io)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    mode == "cpu" || error("This repeat measurement is for CPU only.")
    open(repeat_small, get(ARGS, 2, "repeat-small.csv"), "w")
end
