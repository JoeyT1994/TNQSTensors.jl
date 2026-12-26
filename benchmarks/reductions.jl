# Compare two ways of producing the same gate split or rank-limited product.
using LinearAlgebra, Random, Statistics
import LabelledTensors as LT
const TI = LT.TensorInterface

length(ARGS) == 2 && ARGS[1] in ("cpu", "gpu") ||
    error("Usage: reductions.jl cpu|gpu output.csv")
const gpu = ARGS[1] == "gpu"
if gpu
    import CUDA
    CUDA.functional() || error("CUDA device required")
    CUDA.allowscalar(false)
end
device(x) = gpu ? CUDA.CuArray(x) : x
synchronize_device() = gpu && CUDA.device_synchronize()

function compare(io, f, operation, m, n, k, errors, repeats)
    for opt in (false, true)
        f(opt)
        f(opt)
    end
    times = zeros(2, repeats)
    GC.gc()
    for rep in 1:repeats, offset in 1:2
        i = mod1(rep + offset, 2)
        synchronize_device()
        start = time_ns()
        result = f(i == 2)
        synchronize_device()
        times[i, rep] = (time_ns() - start) / 1e3
        Base.donotdelete(result)
        println(io, join((ARGS[1], operation, m, n, k, i == 2, rep, times[i, rep], errors[i]), ','))
    end
    a, b = median.(eachrow(times))
    println(operation, " ", m, "×", n, " k=", k, " μs ", a, " → ", b, " ratio ", a / b, " errors ", errors)
    flush(stdout)
    flush(io)
end

function weighted_side(io, d)
    rng = Xoshiro(6)
    i, b, s = LT.Index(d), LT.Index(d), LT.Index(2)
    M = randn(rng, ComplexF64, d, d, 2)
    a = LT.from_array(device(M), (i, b, s))
    weight = Matrix(Diagonal(rand(rng, d)))
    env = LT.from_array(device(weight), (i, LT.prime(i)))
    right, envs = [b,s], [env]
    split(opt) = TI.fused_gauged_qr(a, right, envs, 1e-12; reduce_only = opt)
    TI.with_kernel_workspace() do
        errors = map((false, true)) do opt
            q, r = split(opt)
            @assert all(x -> TI.batched_device(x.data) == gpu, (q, r))
            norm(M - LT.array(LT.to_cpu(q * r), i, b, s)) / norm(M)
        end
        @assert maximum(errors) < 1e-11
        compare(io, split, "weighted", d, 2d, d, errors, 31)
    end
end

function truncate_matrix(io, m, n, k)
    rng = Xoshiro(234)
    M = randn(rng, ComplexF64, m, k) * randn(rng, ComplexF64, k, n) + randn(rng, ComplexF64, m, n) / 3
    i, j = LT.Index(m), LT.Index(n)
    A = LT.from_array(device(M), (i, j))
    split(opt) = LT.factorize_svd(A, i; maxdim = k, randomized = opt)
    @assert !isnothing(TI.randomized_svd(device(M), k))
    errors = map((false, true)) do opt
        l, r, s, err = split(opt)
        @assert all(x -> TI.batched_device(x.data) == gpu, (l, r, s))
        relative = norm(M - LT.array(LT.to_cpu(l * r), i, j)) / norm(M)
        @assert relative^2 ≈ err
        relative
    end
    @assert errors[2] <= 1.001 * errors[1]
    compare(io, split, "svd", m, n, k, errors, 9)
end

open(ARGS[2], "w") do io
    println(io, "device,operation,rows,cols,rank,optimized,sample,microseconds,relative_residual")
    for d in (8, 16, 32, 64, 128)
        weighted_side(io, d)
    end
    for (m, n, k) in ((192,192,12), (256,256,16), (512,512,32), (1024,512,32), (256,768,24))
        truncate_matrix(io, m, n, k)
    end
end
