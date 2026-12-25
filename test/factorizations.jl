# Also runnable in the benchmark CUDA environment with argument "gpu".
module FactorizationTests
using LinearAlgebra, Random, Test
using Adapt: adapt
import LabelledTensors as LT

const gpu = abspath(PROGRAM_FILE) == (@__FILE__) && ARGS == ["gpu"]
if gpu
    import CUDA
    CUDA.functional() || error("A CUDA device is required.")
    CUDA.allowscalar(false)
end

function check_split(M; check_svd = true)
    m, n = size(M)
    k = min(m, n)
    i, j = LT.Index(m), LT.Index(n)
    a = LT.from_array(M, (i, j))
    x = gpu ? adapt(CUDA.CuArray, a) : a
    function host(t)
        gpu && @test t.data isa CUDA.CuArray
        LT.array(LT.to_cpu(t))
    end
    q, r = qr(x, i; tags = "Link,split")
    @test LT.tags(LT.commonind(q, r)) == [:Link, :split]
    Q, R = host(q), host(r)
    @test size(Q) == (m, k) && size(R) == (k, n)
    @test istriu(R)
    @test Q' * Q ≈ I
    @test Q * R ≈ M
    @test host(x) == M
    if check_svd
        u, s, v = svd(x, i)
        U, S, Vt = host(u), host(s), host(v)
        @test size(U) == (m, k) && size(Vt) == (k, n)
        @test U' * U ≈ I && Vt * Vt' ≈ I
        @test U * S * Vt ≈ M
        @test diag(S) ≈ svdvals(M)
        if m == 17 && n == 31
            uk, sk, vk = map(host, svd(x, i; maxdim = 7))
            @test size(sk) == (7, 7)
            @test uk * sk * vk ≈ U[:, 1:7] * S[1:7, 1:7] * Vt[1:7, :]
        end
        @test host(x) == M
    end
end

@testset "Compact factorizations" begin
    rng = Xoshiro(7852)
    @testset "$T" for T in (Float32, Float64, ComplexF32, ComplexF64)
        for (m, n) in ((1, 1), (1, 21), (21, 1), (7, 13), (16, 16), (17, 31), (31, 17),
                      (32, 32), (32, 33), (33, 32), (48, 48), (65, 53), (257, 256), (4096, 8))
            check_split(randn(rng, T, m, n); check_svd = max(m, n) <= 48)
        end
        # Zero and dependent columns, including an exactly zero trailing pivot.
        X = randn(rng, T, 24, 19)
        X[:, 1] .= 0
        X[:, 6] = X[:, 2]
        X[:, end] .= 0
        check_split(X)
        check_split(zeros(T, 17, 23))
        # Squaring a column of this size directly would underflow or overflow.
        for scale in (floatmin(real(T))^0.75, floatmax(real(T))^0.75)
            check_split(randn(rng, T, 29, 26) .* real(T)(scale); check_svd = false)
        end
    end
end

@testset "Unequal charge blocks and global rank" begin
    rng = Xoshiro(938)
    i = LT.new_index(411; charges = mod.(1:411, 4))
    j = LT.new_index(418; charges = mod.(1:418, 4))
    a = LT.random_tensor(rng, ComplexF64, [i, LT.dag(j)])
    x = gpu ? adapt(CUDA.CuArray, a) : a
    for op in (qr, svd)
        factors = op(x, i)
        gpu && @test all(t -> t.data isa CUDA.CuArray, factors)
        @test prod(map(LT.to_cpu, factors)) ≈ a
    end
    u, s, v = map(LT.to_cpu, svd(x, i; maxdim = 113))
    @test LT.dim(LT.commonind(u, s)) == 113
    U, S, V = svd(LT.array(a))
    @test LT.array(u * s * v) ≈ U[:, 1:113] * Diagonal(S[1:113]) * V[:, 1:113]'

    # A callback can depend on sequential execution in charge order.
    caller = current_task()
    seen = Tuple{Int, Int}[]
    function custom_qr(M)
        @test current_task() === caller
        push!(seen, size(M))
        return LT.NativeBackend.matrix_qr_factors(M)
    end
    @test prod(qr(a, i; matrix_qr = custom_qr)) ≈ a
    @test length(seen) == 4
end

if gpu
    @testset "Concurrent CUDA QR on five charge blocks" begin
        rng = Xoshiro(176)
        for (T, m, n) in ((ComplexF32, 641, 715), (ComplexF64, 715, 641))
            i = LT.new_index(m; charges = mod.(1:m, 5))
            j = LT.new_index(n; charges = mod.(1:n, 5))
            a = LT.random_tensor(rng, T, [i, LT.dag(j)])
            x = adapt(CUDA.CuArray, a)
            for _ in 1:3
                q, r = qr(x, i)
                @test q.data isa CUDA.CuArray && r.data isa CUDA.CuArray
                @test LT.to_cpu(q * r) ≈ a
            end
            @test LT.array(LT.to_cpu(x)) == LT.array(a)
        end
    end
end
end
