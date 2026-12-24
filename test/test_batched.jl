@eval module $(gensym())
using LinearAlgebra
using Random
using Test
using FastSimpleTensors: TensorInterface as TI
using FastSimpleTensors.TensorInterface: batched_mul, batched_qr!, batched_thin_qr!

@testset "Batched kernels" begin
    Random.seed!(1)
    for T in (Float64, ComplexF64, ComplexF32)
        A, B = randn(T, 5, 3, 4), randn(T, 5, 2, 4)
        C = batched_mul('C', 'N', A, B)
        @test all(k -> C[:, :, k] ≈ A[:, :, k]' * B[:, :, k], 1:4)
        C = batched_mul('T', 'N', A, B)
        @test all(k -> C[:, :, k] ≈ transpose(A[:, :, k]) * B[:, :, k], 1:4)

        # tall and wide slices: Q = [I; 0] - V K from the factored slice and its reflector scalars
        for (rows, cols) in ((6, 3), (2, 5))
            X = randn(T, rows, cols, 3)
            F = copy(X)
            τ = batched_qr!(F)
            r = min(rows, cols)
            for k in 1:3
                V = tril(F[:, 1:r, k], -1) + Matrix{T}(I, rows, r)
                R, K = TI.qr_factors(F[1:r, :, k], V' * V, τ[:, k])
                Q = Matrix{T}(I, rows, r) - V * K
                @test Q' * Q ≈ I
                @test Q * R ≈ X[:, :, k]
            end
            Q, R = batched_thin_qr!(copy(X))
            @test all(k -> Q[:, :, k]' * Q[:, :, k] ≈ I && Q[:, :, k] * R[:, :, k] ≈ X[:, :, k], 1:3)
        end
    end
end

@testset "Truncation rule of a batched layer" begin
    s = [1.0, 0.5, 1.0e-4, 1.0e-9]
    @test TI.kept_singular_values(s, nothing, nothing) == (4, 0.0)
    @test first(TI.kept_singular_values(s, 2, nothing)) == 2
    @test first(TI.kept_singular_values(s, nothing, 1.0e-12)) == 3
    k, err = TI.kept_singular_values(s, 3, 1.0e-6)
    @test k == 2 && err ≈ (1.0e-8 + 1.0e-18) / sum(abs2, s)
    @test first(TI.kept_singular_values([0.0, 0.0], nothing, 0.0)) == 1
end

end
