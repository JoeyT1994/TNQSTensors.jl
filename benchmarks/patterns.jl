# A separate sweep of small, irregular dense products. See README.md.
include("run.jl")

# Randomize both physical layouts, retaining the natural order of free legs.
# Shared legs can appear in different orders on the two sides.
function random_order(rng, free, shared, left)
    count = free + shared
    slots = randperm(rng, count)
    c = slots[1:shared]
    f = sort(slots[shared+1:end])
    p = invperm(left ? [f; c] : [c; f])
    interleaved = minimum(c) < free+1 && maximum(c) > shared
    return p, f, c, interleaved
end

function patterns()
    rng = Xoshiro(20261224)
    dims(n) = Tuple(rand(rng, 2:(n <= 2 ? 8 : n == 3 ? 5 : 3), n))
    cases = []
    for (l, s, r) in ((2,1,2), (1,2,3), (2,2,2), (3,1,2), (3,2,3), (2,3,2), (3,3,3), (4,2,1))
        for _ in 1:6
            while true
                pa, fa, ca, mixa = random_order(rng, l, s, true)
                pb, fb, cb, mixb = random_order(rng, r, s, false)
                mixa || mixb || continue
                push!(cases, (; left = dims(l), shared = dims(s), right = dims(r),
                    pa, pb, fa, ca, fb, cb))
                break
            end
        end
    end
    return cases
end

function pattern_ops(p, id, gpu)
    rng = Xoshiro(991 + id)
    m, n, k = prod(p.left), prod(p.shared), prod(p.right)
    A, B = randn(rng, ComplexF64, m, n), randn(rng, ComplexF64, n, k)
    ref = vec(A * B)
    l, s, r = map(ds -> map(FST.Index, ds), (p.left, p.shared, p.right))
    function operand(data, inds, perm)
        raw = permutedims(reshape(data, map(FST.dim, inds)), perm)
        return FST.from_array(raw, [inds[j] for j in perm])
    end
    a = operand(A, (l..., s...), p.pa)
    b = operand(B, (s..., r...), p.pb)
    L, S, R = map(ds -> reduce(⊗, map(TK.ComplexSpace, ds)), (p.left, p.shared, p.right))
    function reorder(t, perm, nout)
        return TK.permute(t, (Tuple(perm[1:nout]), Tuple(perm[nout+1:end])))
    end
    x = reorder(TK.TensorMap(A, L, S), p.pa, length(l))
    y = reorder(TK.TensorMap(B, S, R), p.pb, length(s))
    if gpu
        a, b, x, y = map(t -> adapt(CUDA.CuArray, t), (a,b,x,y))
    end
    foreach(t -> check_storage(t, gpu), (a,b,x,y))
    # TensorKit's index groups are known before timing, as in @tensor.
    ix, iy = (Tuple(p.fa), Tuple(p.ca)), (Tuple(p.cb), Tuple(p.fb))
    iz = (Tuple(1:length(l)), Tuple(length(l)+1:length(l)+length(r)))
    fst = operation(*, a, b)
    tk = let x=x, y=y, ix=ix, iy=iy, iz=iz
        () -> TK.TensorOperations.tensorcontract(x, ix, false, y, iy, false, iz)
    end
    ops = (fst, tk)
    errors = map(ops) do f
        t = f()
        check_storage(t, gpu)
        norm(Array(storage(t)) - ref) / norm(ref)
    end
    maximum(errors) < 1e-11 || error("Invalid result for pattern $id")
    return ops, errors
end

function measure_pattern(io, p, id, gpu)
    ops, errors = pattern_ops(p, id, gpu)
    sync = gpu ? CUDA.device_synchronize : () -> nothing
    for f in ops, _ in 1:4
        latency(f, sync)
    end
    times = zeros(2, 30)
    for r in axes(times, 2), j in 1:2
        i = mod1(r+j, 2)
        times[i,r] = latency(ops[i], sync)
    end
    write_pattern(io, p, id, gpu, errors, times)
end

# Keep the same operands and clocks as the repeated-shape test. Each pass
# visits every layout once, in the same randomized order for both libraries.
function measure_shuffled(io, cases, gpu)
    prepared = [pattern_ops(p, id, gpu) for (id, p) in enumerate(cases)]
    sync = gpu ? CUDA.device_synchronize : () -> nothing
    for (ops, _) in prepared, f in ops, _ in 1:4
        latency(f, sync)
    end
    rng = Xoshiro(606)
    times = zeros(2, 30, length(cases))
    GC.gc()
    for r in axes(times, 2), id in randperm(rng, length(cases)), j in 1:2
        i = mod1(r+j, 2)
        ops, _ = prepared[id]
        times[i,r,id] = latency(ops[i], sync)
    end
    for (id, p) in enumerate(cases)
        _, errors = prepared[id]
        write_pattern(io, p, id, gpu, errors, view(times, :, :, id))
    end
    totals = dropdims(sum(times; dims = 3); dims = 3)
    @printf("Median sum per pass   FST %.3f  TK %.3f µs\n", median.(eachrow(totals))...)
end

function write_pattern(io, p, id, gpu, errors, times)
    device = gpu ? "GPU" : "CPU"
    desc = map(x -> join(x,'x'), (p.left, p.shared, p.right, p.pa, p.pb))
    for (i, lib) in enumerate(("FastSimpleTensors", "TensorKit"))
        println(io, join((device, id, desc..., lib, errors[i], times[i,:]...), ','))
    end
    flush(io)
    @printf("%s %2d  FST %8.3f  TK %8.3f µs\n", device, id, median.(eachrow(times))...)
    flush(stdout)
end

if abspath(PROGRAM_FILE) == @__FILE__
    shuffled = "--shuffle" in ARGS
    args = filter(!=("--shuffle"), ARGS)
    path = get(args, 2, shuffled ? "patterns-shuffled.csv" : "patterns.csv")
    open(path, "w") do io
        println(io, "device,id,left,shared,right,order_a,order_b,library,relative_error,", join("us_" .* string.(1:30), ','))
        cases = patterns()
        for gpu in (mode == "both" ? (false,true) : (mode == "gpu",))
            if shuffled
                measure_shuffled(io, cases, gpu)
            else
                for (id, p) in enumerate(cases)
                    measure_pattern(io, p, id, gpu)
                end
            end
        end
        println("Validated ", length(cases), " patterns per device")
    end
end
