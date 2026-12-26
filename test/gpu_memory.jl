# julia --project=benchmarks/gpu test/gpu_memory.jl
module GPUMemoryTests
using LinearAlgebra, Random, Test
import CUDA
import LabelledTensors as LT
const TI = LT.TensorInterface

CUDA.functional() || error("GPU tests require a CUDA device")
CUDA.allowscalar(false)

@testset "Device permutations" begin
    rng = Xoshiro(93)
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        for (dims, p) in (((3, 9, 2), (2, 1, 3)), ((33, 50, 5), (2, 1, 3)),
                ((63, 16, 4, 3), (2, 3, 1, 4)), ((5, 7, 9, 3), (1, 3, 2, 4)),
                ((2, 7, 3, 5), (4, 2, 1, 3)), ((0, 17, 9), (2, 1, 3)))
            A = randn(rng, T, dims)
            @test Array(TI.permute_axes(CUDA.CuArray(A), p)) == permutedims(A, p)
        end
    end
end

function check_product(T, ta, tb, m, k; gram = false)
    rng = Xoshiro(271)
    n, count = 2048, 3
    A = randn(rng, T, ta == 'N' ? (m, n, count) : (n, m, count))
    B = gram ? A : randn(rng, T, tb == 'N' ? (n, k, count) : (k, n, count))
    a = CUDA.CuArray(A)
    b = gram ? a : CUDA.CuArray(B)
    c = CUDA.zeros(T, m, k, count)
    expected = TI.batched_mul(ta, tb, A, B)
    for _ in 1:2
        @test TI.batched_mul!(c, ta, tb, a, b) === c
        @test Array(c) ≈ expected rtol = 200 * eps(real(T))
    end
    @test Array(a) == A
    @test Array(b) == B
end

@testset "Split products preserve input and output storage" begin
    for T in (Float32, Float64, ComplexF32, ComplexF64)
        for t in ('T', 'C')
            check_product(T, 'N', t, 7, 1)
            check_product(T, t, 'N', 17, 11)
        end
        check_product(T, 'C', 'N', 15, 15; gram = true)
    end
    x = CUDA.ones(Float64, 128)
    @test_throws ErrorException TI.with_temporary(reshape(x, 16, 8), x) do a
        error("aborted product")
    end
    @test Array(x) == ones(128)
end

# Warm up first. Holding the callers' buffers live, compare used pool bytes
# before and after several multiplies without relying on a Julia collection.
function retained_bytes()
    a = CUDA.ones(ComplexF64, 4096, 32, 8)
    b = copy(a)
    c = CUDA.zeros(ComplexF64, 32, 32, 8)
    run!() = TI.batched_mul!(c, 'C', 'N', a, b)
    run!()
    GC.gc(true)
    CUDA.device_synchronize()
    GC.@preserve a b c begin
        before = CUDA.used_memory()
        ismissing(before) && return missing
        # Bound this interval to four calls. No change to GC in library code.
        previous = GC.enable(false)
        try
            for _ in 1:4
                run!()
            end
            CUDA.device_synchronize()
            return Int(CUDA.used_memory()) - Int(before)
        finally
            GC.enable(previous)
        end
    end
end

@testset "Split product scratch lifetime" begin
    retained = retained_bytes()
    if ismissing(retained)
        @test_skip "CUDA pool statistics unavailable"
    else
        # One retained transpose alone would be 16 MiB.
        @test retained < 2^20
    end
end

end
