# Also runnable as test/reductions.jl gpu in the CUDA benchmark environment.
module ReductionTests
using LinearAlgebra, Random, Test
using Adapt: adapt
import LabelledTensors as LT
using LabelledTensors: TensorInterface as TI

const gpu = abspath(PROGRAM_FILE) == (@__FILE__) && ARGS == ["gpu"]
if gpu
    import CUDA
    CUDA.functional() || error("CUDA device required")
    CUDA.allowscalar(false)
end
device(x) = gpu ? adapt(CUDA.CuArray, x) : x

@testset "Isometric reduction and ordinary QR" begin
    rng = Xoshiro(6)
    for (m, n) in ((1, 12), (5, 6), (6, 6), (6, 5))
        M = randn(rng, ComplexF64, m, n)
        i, j = LT.Index(m), LT.Index(n)
        a = device(LT.from_array(M, [i, j]))
        q, r = qr(a, i; matrix_qr = TI.isometric_split)
        @test LT.to_cpu(q * r) ≈ LT.to_cpu(a)
        Q, R = LT.array.(LT.to_cpu.((q, r)))
        @test Q' * Q ≈ I
        if m <= n
            @test Q == I && R == M
            @test Array(last(TI.isometric_split(device(M), _ -> error("unexpected QR")))) == M
        else
            @test istriu(R)
        end
        @test istriu(LT.array(LT.to_cpu(last(qr(a, i)))))
        for ortho in ("left", "right")
            l, r = factorize(a, [i]; ortho)
            @test LT.to_cpu(l * r) ≈ LT.to_cpu(a)
            if ortho == "left" && m <= n
                @test LT.array(LT.to_cpu(l)) == I
            elseif ortho == "right" && n <= m
                @test LT.array(LT.to_cpu(r)) == I
            end
        end
    end
    # Both sectors pad to 6×6. Only the 5×6 block may bypass QR.
    i = LT.new_index(11; charges = [zeros(Int, 5); ones(Int, 6)])
    j = LT.new_index(11; charges = [zeros(Int, 6); ones(Int, 5)])
    a = LT.random_tensor(rng, ComplexF64, [i, LT.dag(j)])
    q, r = TI.batched_qr(device(TI.batch([a, a])), [[i], [i]]; reduce_only = true)
    for k in 1:2
        @test LT.to_cpu(q[k]) * r[k] ≈ a
        Q = LT.array(LT.to_cpu(q[k]))
        @test Q[1:5, 1:5] == I
        @test Q' * Q ≈ I
    end
end

@testset "Single-weight reduction with complex and singular messages" begin
    rng = Xoshiro(913)
    for m in (3, 4), reverse_message in (true, false), first_axis in (true, false)
        i, b, s = LT.Index(m), LT.Index(2), LT.Index(2)
        M = randn(rng, ComplexF64, m, 2, 2)
        a = first_axis ? LT.from_array(M, (i, b, s)) :
            LT.from_array(permutedims(M, (2, 1, 3)), (b, i, s))
        # A complex orthogonal projector is its own square root and pseudo-inverse.
        u = normalize(randn(rng, ComplexF64, m))
        P = I - u * u'
        env = reverse_message ? LT.from_array(copy(transpose(P)), (LT.prime(i), i)) :
            LT.from_array(P, (i, LT.prime(i)))
        x = device(a)
        q, r = TI.fused_gauged_qr(x, [b, s], [device(env)], 1e-12; reduce_only = true)
        expected = transpose(P) * reshape(M, m, 4)
        @test LT.array(LT.to_cpu(q)) ≈ conj(P)
        @test reshape(LT.array(LT.to_cpu(r)), m, 4) ≈ expected
        @test reshape(LT.array(LT.to_cpu(q * r), i, b, s), m, 4) ≈ expected
        @test LT.array(LT.to_cpu(x)) == LT.array(a)
    end
end

@testset "Opt-in, rank-limited SVD" begin
    @test !TI.sketch_eligible(191, 512, 1)
    @test !TI.sketch_eligible(192, 512, 25)
    @test TI.sketch_eligible(192, 512, 24)
    @test !TI.sketch_eligible(512, 512, nothing)
    rng = Xoshiro(847)
    for T in (Float32, Float64, ComplexF32, ComplexF64), (m, n) in ((192, 224), (224, 192))
        k = 12
        # A separated leading space with a nonzero tail outside the sketch.
        M = randn(rng, T, m, k) * randn(rng, T, k, n) + randn(rng, T, m, n) / 3
        i, j = LT.Index(m), LT.Index(n)
        a = device(LT.from_array(M, [i, j]))
        gen = Xoshiro(13)
        u, s, v = svd(a, i; maxdim = k, randomized = true, rng = gen)
        @test rand(gen) != rand(Xoshiro(13))
        gpu && @test all(t -> t.data isa CUDA.CuArray, (u, s, v))
        U, S, Vt = LT.array.(LT.to_cpu.((u, s, v)))
        @test size(S) == (k, k)
        @test U' * U ≈ I && Vt * Vt' ≈ I
        optimum = norm(svdvals(M)[(k + 1):end]) / norm(M)
        @test norm(M - U * S * Vt) / norm(M) <= 1.001 * optimum
        l, r, _, err = LT.factorize_svd(a, i; maxdim = k, randomized = true, cutoff = 1e-12, ortho = "none")
        actual = norm(M - LT.array(LT.to_cpu(l * r)))^2 / norm(M)^2
        @test err ≈ actual rtol = 1e-4
        @test LT.array(LT.to_cpu(a)) == M
        @test isnothing(TI.randomized_svd(device(M), k; cutoff = 0.8))
    end

    # No sketch for untruncated calls, mild limits, custom solvers or charge sectors.
    i, j = LT.Index(192), LT.Index(192)
    a = LT.random_tensor(rng, Float64, [i, j])
    gen = Xoshiro(43)
    for opts in ((;), (; maxdim = 40, randomized = true), (; maxdim = 12),
                 (; cutoff = 1e-6, randomized = true), (; maxdim = 12, randomized = true, matrix_svd = svd))
        svd(a, i; rng = gen, opts...)
    end
    l = LT.new_index(384; charges = mod.(1:384, 2))
    b = LT.random_tensor(rng, Float64, [l, LT.dag(LT.sim(l))])
    x, s, y = svd(b, l; maxdim = 12, randomized = true, rng = gen)
    @test LT.dim(LT.commonind(x, s)) == 12
    @test rand(gen) == rand(Xoshiro(43))
    @test isnothing(TI.randomized_svd(zeros(192, 192), 12))
    @test isnothing(TI.randomized_svd(Matrix{Float64}(I, 192, 192), 12))
    @test_throws ArgumentError svd(a, i; maxdim = 12, randomized = true, cutoff = -1.0)
end
end
