# Also run directly with the benchmarks/gpu environment and argument "gpu".
module InterleavedTests
using LinearAlgebra, Random, Test
using Adapt: adapt
import LabelledTensors as LT
using LabelledTensors: NativeBackend as N, TensorInterface as TI

const gpu = abspath(PROGRAM_FILE) == (@__FILE__) && ARGS == ["gpu"]
if gpu
    import CUDA
    CUDA.functional() || error("A CUDA device is required.")
    CUDA.allowscalar(false)
end

function check(rng, l, s, r, T, U, pa, pb)
    A = randn(rng, T, prod(l), prod(s))
    B = randn(rng, U, prod(s), prod(r))
    i, j, k = map(ds -> LT.Index.(ds), (l, s, r))
    function input(data, legs, p)
        array = permutedims(reshape(data, LT.dim.(legs)...), p)
        t = LT.from_array(array, legs[p])
        return gpu ? adapt(CUDA.CuArray, t) : t
    end
    a, b = input(A, [i; j], pa), input(B, [j; k], pb)
    # Independent matrix reference. The free legs of each input keep their
    # relative order, which may differ from the canonical order of A * B.
    order = [filter(<=(length(i)), pa); filter(>(length(j)), pb) .- length(j) .+ length(i)]
    # A full contraction has no axes to permute. Julia 1.10 errors on permutedims of a 0-D array.
    product = A * B
    expected = isempty(order) ? vec(product) : vec(permutedims(reshape(product, l..., r...), order))
    out = a * b
    @test out.legs == [i; k][order]
    @test eltype(out) == promote_type(T,U)
    @test Array(out.data) ≈ expected
    if gpu
        @test out.data isa CUDA.CuArray
    elseif T == U && !isempty(j) && max(length(i),length(j),length(k)) <= N.DIRECT_AXES
        # Execute the device indexing code on CPU even in CI without CUDA.
        ca, fa, cb, fb = N.match_legs(a.legs, b.legs)
        @test N.direct_product(a.data, a.legs, ca, fa, b.data, b.legs, cb, fb,
            prod(l), prod(s), prod(r)) ≈ expected
    end
end

@testset "Interleaved products" begin
    rng = Xoshiro(61338)
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        TI.with_kernel_workspace() do
            for _ in 1:32
                l, s, r = (rand(rng, 1:4, rand(rng, L)) for L in (0:3, 1:4, 0:3))
                check(rng, l, s, r, T, T, randperm(rng, length(l)+length(s)),
                    randperm(rng, length(r)+length(s)))
            end
        end
    end
    # Fully contract two complex tensors with opposite leg order.
    check(rng, Int[], [2,3], Int[], ComplexF64, ComplexF64, [1,2], [2,1])
    # Both sides of the work cutoffs, the axis limit, and mixed precision.
    for (l, s, r, U) in (
        ([8,16], [8,8], [16,8], ComplexF64),
        ([8,16], [8,9], [16,8], ComplexF64),
        ([2,4], [129], [3,2], ComplexF64),
        ([3,2], [2,1,2,1,2,1], [2,3], ComplexF64),
        ([3,2], [2,1,2,1,2,1,2], [2,3], ComplexF64),
        ([5,2], [3,2], [4,6], ComplexF32))
        pa = [1; 3:length(s)+2; 2]
        pb = [length(s)+1; length(s):-1:1; length(s)+2]
        check(rng, l, s, r, ComplexF64, U, pa, pb)
    end
    # Exceed the device reduction cutoff. Reversing the two shared
    # axes lets B remain in its original storage on either side.
    for pb in ([2,1,3,4], [3,4,2,1])
        check(rng, [2,3], [3,45], [4,5], ComplexF64, ComplexF64, [1,3,2,4], pb)
    end
    @test N.use_direct(128,64,128,[2],[1,3],[1],[2])
    @test !N.use_direct(128,65,128,[2],[1,3],[1],[2])
    @test !N.use_direct(256,2,129,[2],[1,3],[1],[2])
    @test !N.use_direct(2,129,2,[2],[1,3],[1],[2])
    @test !N.use_direct(3,4,2,[2],[1],[1],[2])
end
end
