@eval module $(gensym())
using LinearAlgebra
using Random
using Test

using FastSimpleTensors: NativeBackend as NB, TensorInterface as TI
using FastSimpleTensors.NativeBackend: Tensor, Index, Sectors, permute, with_arrow

# The contraction of `a` and `b` summed entry by entry.
function reference(a, b, out)
    every = unique([a.legs; b.legs])
    R = zeros(ComplexF64, (i.dim for i in out)...)
    for I in CartesianIndices(Tuple(i.dim for i in every))
        v = Dict(zip(every, Tuple(I)))
        R[(v[i] for i in out)...] += a[(v[i] for i in a.legs)...] * b[(v[i] for i in b.legs)...]
    end
    return R
end

@testset "Native backend" begin
    Random.seed!(1)

    @testset "Permutation" begin
        for _ in 1:500
            n = rand(1:6)
            dims = rand([1, 2, 3, 5, 17, 33], n)
            prod(dims) > 20000 && continue
            p = randperm(n)
            x = randn(prod(dims))
            @test permute(x, dims, p) == vec(permutedims(reshape(x, dims...), p))
        end
    end

    @testset "Adjacent groups and device index mapping" begin
        for dims in ([2,7,3], [5,2,3,4], [2,1,3,4,2], [9,7,5,3,2])
            for lo in 1:length(dims)-1, mid in lo+1:length(dims), hi in mid:length(dims)
                p = [1:lo-1; mid:hi; lo:mid-1; hi+1:length(dims)]
                x = collect(1:prod(dims))
                ref = vec(permutedims(reshape(x, dims...), p))
                @test NB.permute(x, dims, p) == ref
                run, nx, ny, _ = NB.adjacent_swap(dims, p)
                for I in (Int32, Int64)
                    y = similar(x)
                    TI.parallel_for(NB.swap_entry!, x, length(x), y, x, I(run), I(nx), I(ny))
                    @test y == ref
                end
            end
        end
    end

    @testset "Changing both packed operands" begin
        TI.with_kernel_workspace() do
            scratch = NB.dense_scratch(Float64[], Float64[])
            saved = []
            large = NB.RESIZE_PACK_BYTES ÷ (6 * sizeof(Float64)) + 1
            for n in (12, 5, 19, 12, large, 5)
                i, j, k, l, m = Index.((3, 2, n, 4, 2))
                a = TI.random_tensor(Float64, [i, k, j])
                b = TI.random_tensor(Float64, [l, k, m])
                left = reshape(permutedims(TI.array(a), (1, 3, 2)), 6, n)
                right = reshape(permutedims(TI.array(b), (2, 1, 3)), n, 8)
                previous = copy(scratch.buffers)
                changing_large = n == large || length(previous[1]) == 6 * large
                push!(saved, (a * b, vec(left * right)))
                @test map(length, scratch.buffers) == [6n, 8n]
                if changing_large
                    @test all(previous .!== scratch.buffers)
                elseif VERSION >= v"1.11"
                    @test all(previous .=== scratch.buffers)
                end
            end
            @test all(t.data ≈ ref for (t, ref) in saved)
        end
    end

    @testset "Dense products split along either output axis" begin
        # Uneven slabs, with both storage orders on each side. Complex
        # products must transpose the input without conjugating it.
        rng = Xoshiro(145)
        for T in (Float32, ComplexF64), (m, k) in ((263, 181), (181, 263))
            n = T <: Real ? 383 : 133
            A = randn(rng, T, m, n)
            B = randn(rng, T, n, k)
            ref = vec(A * B)
            for ta in (false, true), tb in (false, true)
                x = vec(ta ? permutedims(A) : A)
                y = vec(tb ? permutedims(B) : B)
                @test NB.multiply(x, ta, y, !tb, m, n, k) ≈ ref
            end
        end
    end

    @testset "Shared axes in different orders" begin
        rng = Xoshiro(37)
        # B keeps the shared axes together on either side, or interleaves
        # them. Vary which input is cheaper to pack and reuse the scratch.
        TI.with_kernel_workspace() do
            pool = TI.kernel_workspace()
            for (m, n) in ((2, 7), (8, 3)), T in (ComplexF64, Float64)
                i, j, k, l, r = Index.((m, 2, 3, 4, n))
                A = randn(rng, Float64, m, 2, 3, 4)
                B = randn(rng, T, 2, 3, 4, n)
                ref = reshape(A, m, :) * reshape(B, :, n)
                for pa in ([1,2,3,4], [2,1,3,4]), pb in ([3,1,2,4], [4,3,1,2], [3,4,1,2])
                    a = TI.from_array(permutedims(A, pa), [i,j,k,l][pa])
                    b = TI.from_array(permutedims(B, pb), [j,k,l,r][pb])
                    @test TI.array(a * b, i, r) ≈ ref
                end
            end
            @test TI.reusable_workspace() === pool
        end
    end

    @testset "Large interleaved contractions" begin
        # Uneven run counts force workers to start partway through a block.
        for (dims, p) in (([33, 25, 23, 29], [1, 3, 2, 4]),
                          ([17, 19, 23, 13, 3], [1, 3, 5, 2, 4]))
            src = randn(ComplexF64, prod(dims))
            @test permute(src, dims, p) == vec(permutedims(reshape(src, dims...), p))
        end
        TI.with_kernel_workspace() do
            for (n, T) in ((181, ComplexF64), (259, Float64), (183, ComplexF64))
                i, j, k, l, m = Index.((n, 2, n, 2, n))
                a = TI.random_tensor(T, [i, k, j])
                b = TI.random_tensor(T, [l, k, m])
                left = reshape(permutedims(TI.array(a), (1, 3, 2)), 2n, n)
                right = reshape(permutedims(TI.array(b), (2, 1, 3)), n, 2n)
                expected = left * right
                first_result = a * b
                a.data .*= 2
                b.data .*= -1
                @test (a * b).data ≈ -2 .* vec(expected)
                @test first_result.data ≈ vec(expected)
                jobs = [Threads.@spawn(a * b) for _ in 1:2]
                @test all(t -> fetch(t).data ≈ -2 .* vec(expected), jobs)
            end
        end
    end

    @testset "Contraction" begin
        for _ in 1:100
            pool = [Index(rand(1:4)) for _ in 1:6]
            T1, T2 = rand([Float64, ComplexF64, Float32], 2)
            a = TI.random_tensor(T1, shuffle(pool)[1:rand(1:4)])
            b = TI.random_tensor(T2, shuffle(pool)[1:rand(1:4)])
            c = a * b
            @test eltype(c) == promote_type(T1, T2)
            @test c.legs == [TI.uniqueinds(a, b); TI.uniqueinds(b, a)]
            @test TI.array(c) ≈ reference(a, b, c.legs) rtol = 1.0e-5
        end
    end

    @testset "Factorisations of $T" for T in (Float64, ComplexF64, ComplexF32)
        is = [Index(d) for d in (2, 3, 4, 3)]
        t = TI.random_tensor(T, is)
        for left in (is[1:2], is[3:3], is[[4, 1, 3]])
            Q, R = qr(t, left)
            q = TI.commonind(Q, R)
            @test Q * R ≈ t
            @test TI.matrix(conj(Q) * TI.replaceind(Q, q, q'), [q], [q']) ≈ I

            U, S, V = svd(t, left)
            @test U * S * V ≈ t
            for ortho in ("left", "right", "none")
                L, R, _, err = TI.factorize_svd(t, left; ortho)
                @test L * R ≈ t
                @test err == 0
            end

            L, R, S, err = TI.factorize_svd(t, left; ortho = "none", maxdim = 2)
            @test TI.dim(TI.commonind(L, R)) == 2
            @test norm(L * R - t)^2 / norm(t)^2 ≈ err
            U, S, V = TI.truncated_svd(t, left; trunc = TI.truncation_strategy(; maxdim = 2))
            @test U * S * V ≈ L * R
        end

        i = Index(5)
        X = randn(T, 5, 5)
        M = TI.from_array(X + X', [i', i])
        D, W = eigen(M; ishermitian = true)
        k = TI.commonind(D, W)
        @test TI.replaceinds(W, [i, k], [i', k']) * D * TI.dag(W) ≈ M
        @test issorted(abs.(TI.diagonal(D)); rev = true)
    end

    @testset "Legs, sums and fusion" begin
        i, j, k = Index(2), Index(3), Index(2)
        t = TI.random_tensor(ComplexF64, [i, j, k])
        fuse = TI.combiner([k, i])
        @test (t * fuse).data ≈ vec(TI.array(t, k, i, j))
        @test (t * fuse) * fuse ≈ t

        m = Index(4)
        u = TI.random_tensor(Float64, [m, k, i])
        s, n = TI.directsum(t => j, u => m)
        @test TI.array(s, i, k, n) ≈ cat(TI.array(t, i, k, j), TI.array(u, i, k, m); dims = 3)

        @test TI.replaceinds(t, [i, k], [k, i]) == TI.from_array(permutedims(TI.array(t), (3, 2, 1)), [i, j, k])
        @test TI.array(TI.delta(i, j, k)) == [a == b == c for a in 1:2, b in 1:3, c in 1:2]

        # operators act on states and on other operators
        a, b = [TI.random_tensor(Float64, [i', i]) for _ in 1:2]
        op_matrix(o) = TI.matrix(o, [i'], [i])
        v = TI.random_tensor(Float64, [j, i])
        @test op_matrix(TI.apply(a, b)) ≈ op_matrix(a) * op_matrix(b)
        @test TI.matrix(TI.apply(a, v), [i], [j]) ≈ op_matrix(a) * TI.matrix(v, [i], [j])

        @test_throws ArgumentError TI.array(t, i, i, k)
        @test_throws DimensionMismatch Tensor(zeros(3), [i])
        @test_throws ArgumentError Tensor(zeros(4), [i, i])
    end

    # Every operation on blocks agrees with the same one on all the entries. The charges come in any
    # order and can repeat, and some legs have none.
    random_index() = rand() < 0.15 ? Index(rand(1:3)) :
        with_arrow(TI.new_index(5; charges = rand(-2:2, 5)), rand(Bool))
    twin(x) = TI.ungraded(x)
    same(t, d) = TI.array(t) ≈ TI.array(d, TI.ungraded.(t.legs)...)

    @testset "U(1) contraction and arithmetic" begin
        for _ in 1:150
            pool = [random_index() for _ in 1:6]
            la, lb = shuffle(pool)[1:rand(1:4)], shuffle(pool)[1:rand(1:4)]
            T1, T2 = rand([Float64, ComplexF64, Float32], 2)
            a, b = TI.random_tensor(T1, la), TI.random_tensor(T2, TI.dag(lb))
            c = a * b
            @test same(c, twin(a) * twin(b))
            @test TI.dag(TI.dag(a)) == a
            @test same(TI.dag(a), TI.dag(twin(a)))

            p = shuffle(la)
            a2 = TI.random_tensor(T2, p)
            @test same(a + 2 * a2, twin(a) + 2 * twin(a2))
            @test dot(a, a2) ≈ dot(twin(a), twin(a2))
            @test norm(a) ≈ norm(twin(a))
            @test TI.from_array(TI.array(a, p...), p) ≈ a
        end
        i = TI.new_index(2; charges = [1, -1])
        @test_throws ArgumentError TI.from_array([0.0 1; 1 0], [i'], [i])
        @test_throws ArgumentError TI.from_array(ones(2), [i])
        t = TI.random_tensor(Float64, [i, TI.dag(i')])
        @test_throws ArgumentError t * t
        @test TI.scalar(TI.random_tensor(Float64, [TI.charge_leg(3)])) == 0
    end

    @testset "U(1) products with unequal and missing charge blocks" begin
        # Charge 2 occurs on both output legs but not on the shared leg.
        # The other two products are large enough to run concurrently.
        function leg(n, m, q)
            charges = [fill(-1, n); zeros(Int, m); fill(q, 4)]
            return TI.new_index(length(charges); charges)
        end
        for T in (Float32, Float64, ComplexF32, ComplexF64)
            i, k, j = leg(96, 88, 2), leg(100, 96, 1), leg(104, 84, 2)
            a = TI.random_tensor(T, [i, TI.dag(k)])
            b = TI.random_tensor(T, [k, TI.dag(j)])
            ref = TI.array(a) * TI.array(b)
            c = a * b
            @test TI.array(c) ≈ ref
            @test iszero(TI.array(c)[end-3:end, end-3:end])
            a.data .*= 2
            jobs = [Threads.@spawn(a * b) for _ in 1:2]
            @test all(job -> TI.array(fetch(job)) ≈ 2 .* ref, jobs)
            @test TI.array(c) ≈ ref
        end
    end

    @testset "U(1) fusions across labels, layouts and different splits" begin
        # Identical input spaces can contract over either one or two indices.
        for q in (1, 2, 1), interleaved in (false, true)
            i, j, k, l, m, n, r = (TI.new_index(4; charges = [-1,0,0,1]) for _ in 1:7)
            left = q == 1 ? [i, j, TI.dag(k)] : [i, j]
            shared = q == 1 ? [l] : [k, l]
            right = q == 1 ? [r, TI.dag(m), TI.dag(n)] : [TI.dag(m), TI.dag(n)]
            ia, ib = [left; TI.dag.(shared)], [shared; right]
            a = TI.random_tensor(Float64, interleaved ? ia[[1,4,2,3]] : ia)
            b = TI.random_tensor(ComplexF64, interleaved ? ib[[3,2,1,4]] : ib)
            A = reshape(TI.array(a, ia...), :, 4^q)
            B = reshape(TI.array(b, ib...), 4^q, :)
            c = a * b
            @test eltype(c) == ComplexF64
            @test TI.array(c, left..., right...) ≈ reshape(A * B, fill(4, 8 - 2q)...)
        end
    end

    # What a GPU runs in a contraction, here on arrays of the CPU
    @testset "Kernels for a device, $symmetry" for symmetry in ("U1", "fU1")
        leg() = with_arrow(TI.new_index(6; charges = rand(-1:1, 6), symmetry), rand(Bool))
        move(f, x, y, copies) = invoke(f, Tuple{AbstractVector, AbstractVector, NB.Copies}, x, y, copies)
        for _ in 1:20
            i, j, k, l = (leg() for _ in 1:4)
            a, b = TI.random_tensor(ComplexF64, [k, i, l]), TI.random_tensor(ComplexF64, [TI.dag(l), j, TI.dag(k)])
            A, B = NB.fusion(a.layout, [2, 1, 3], 1), NB.fusion(b.layout, [3, 1, 2], 2; ordered = true)
            C = NB.fusion(NB.layout(Index[i, j], a.layout.symmetry), [1, 2], 1; ordered = true)
            x, y = NB.as_matrices(a.data, A), NB.as_matrices(b.data, B)
            @test move(NB.to_b!, similar(x), a.data, A.copies) == x
            @test move(NB.to_a!, similar(x), x, A.copies) == a.data
            result() = fill(NaN + 0im, C.offsets[end])
            @test NB.multiply_on_device!(result(), C, x, A, y, B) ≈ NB.multiply_blocks!(result(), C, x, A, y, B)
        end
    end

    @testset "U(1) factorisations of $T" for T in (Float64, ComplexF64)
        for _ in 1:40
            is = [with_arrow(TI.new_index(5; charges = rand(-1:1, 5)), rand(Bool)) for _ in 1:4]
            t = TI.random_tensor(T, is)
            left = shuffle(is)[1:2]
            Q, R = qr(t, left)
            q = TI.commonind(Q, R)
            @test Q * R ≈ t
            @test TI.matrix(TI.dag(Q) * TI.replaceind(Q, q, q'), [q], [q']) ≈ I
            U, S, V = svd(t, left)
            @test U * S * V ≈ t
            all_values = svdvals(TI.matrix(t, left, TI.uniqueinds(t, left)))
            s = sort(TI.diagonal(S); rev = true)
            @test s ≈ all_values[eachindex(s)] && norm(all_values[(length(s) + 1):end]) < 1.0e-12

            # the truncation compares singular values of all charges
            for ortho in ("left", "right", "none")
                L, R, S, err = TI.factorize_svd(t, left; ortho, maxdim = 6)
                dL, dR, dS, derr = TI.factorize_svd(twin(t), twin.(left); ortho, maxdim = 6)
                @test same(L * R, dL * dR)
                @test err ≈ derr
                @test TI.dim(TI.commonind(L, R)) == 6
            end
            _, R, _, err = TI.factorize_svd(t, left; cutoff = 0.05)
            @test err <= 0.05

            i = is[1]
            X = TI.random_tensor(T, [i', TI.dag(i)])
            M = X + TI.replaceinds(TI.dag(X), [i', i], [i, i'])
            D, W = eigen(M; ishermitian = true)
            k = TI.commonind(D, W)
            @test TI.replaceinds(W, [i, k], [i', k']) * D * TI.dag(W) ≈ M
            @test same(exp(M), exp(twin(M)))
        end
    end

    @testset "U(1) legs, sums and fusion" begin
        for _ in 1:40
            i, j, k = [with_arrow(TI.new_index(4; charges = rand(-1:1, 4)), rand(Bool)) for _ in 1:3]
            t = TI.random_tensor(ComplexF64, [i, j, k])
            for (x, C) in ((t, TI.combiner([k, i])), (TI.dag(t), TI.combiner([k, i])))
                @test norm(x * C) ≈ norm(x)
                @test (x * C) * C ≈ x
            end
            # a bond of two tensors summed at both its ends
            m = with_arrow(TI.new_index(3; charges = rand(-1:1, 3)), rand(Bool))
            l = TI.new_index(4; charges = rand(-1:1, 4))
            a1, a2 = TI.random_tensor(Float64, [i, j]), TI.random_tensor(Float64, [m, i])
            b1, b2 = TI.random_tensor(Float64, [TI.dag(j), l]), TI.random_tensor(Float64, [l, TI.dag(m)])
            n = TI.directsum(j, m)
            a = TI.directsum((n,), a1 => (j,), a2 => (m,))
            b = TI.directsum((n,), b1 => (j,), b2 => (m,))
            @test a * b ≈ a1 * b1 + a2 * b2

            @test TI.array(TI.delta(i, TI.dag(i'))) == I
            D = TI.delta(ComplexF64, i, TI.dag(i'))
            @test TI.diagonal(TI.map_diag(x -> 3x, D)) == fill(3, 4)
            @test TI.replaceind(t, j, TI.sim(j)) * TI.dag(TI.replaceind(t, j, TI.sim(j))) isa Tensor
        end
        s = TI.new_index(2; charges = [1, -1])
        Sz = TI.from_array([0.5 0; 0 -0.5], [s'], [s])
        t = TI.random_tensor(Float64, [s, TI.dag(TI.new_index(3; charges = [1, -1, 1]))])
        @test same(TI.apply(Sz, t), TI.apply(twin(Sz), twin(t)))
        @test TI.array(TI.apply(Sz, Sz)) ≈ [0.25 0; 0 0.25]
        c = TI.charge_leg(3)
        @test c' == c && TI.is_charge_leg(c)
    end

    # Any order of contraction, any arrows and any order of the legs have to give the same value.
    @testset "Fermions: $symmetry" for symmetry in ("fZ2", "fU1", "fU1xfU1")
        qs = symmetry == "fZ2" ? [0, 1, 1, 0] : symmetry == "fU1" ? [-1, 0, 0, 1] : [(0, 0), (0, 1), (1, 0), (1, 1), (0, 1)]
        leg() = with_arrow(TI.new_index(length(qs); charges = shuffle(qs), symmetry), rand(Bool))
        tensor(is...) = TI.random_tensor(ComplexF64, shuffle(collect(Index, is)))
        same_matrix(A, B) = isapprox(A, B; atol = 1.0e-10 * max(1, norm(B)))
        for _ in 1:5
            # the complete graph on four tensors
            l = Dict((i, j) => leg() for i in 1:4 for j in (i + 1):4)
            t = [tensor((i < j ? l[(i, j)] : TI.dag(l[(j, i)]) for j in 1:4 if j != i)...) for i in 1:4]
            values = [TI.scalar(((t[p[1]] * t[p[2]]) * t[p[3]]) * t[p[4]]) for p in (randperm(4) for _ in 1:8)]
            push!(values, TI.scalar((t[1] * t[3]) * (t[4] * t[2])))
            @test all(≈(values[1]), values)
            @test TI.dag(t[1] * t[2]) ≈ TI.dag(t[1]) * TI.dag(t[2])
            @test TI.dag(TI.dag(t[1])) ≈ t[1]

            a, b, c, d, e, f = (leg() for _ in 1:6)
            A, B = tensor(a, b, c, d), tensor(TI.dag(c), TI.dag(d), e, f)
            AB = TI.matrix(A, [a, b], [c, d]) * TI.matrix(B, [c, d], [e, f])
            @test same_matrix(TI.matrix(A * B, [a, b], [e, f]), AB)
            @test same_matrix(TI.matrix(TI.dag(A, [a, b]), [c, d], [a, b]), TI.matrix(A, [a, b], [c, d])')
            @test TI.from_array(TI.matrix(A, [a, b], [c, d]), [a, b], TI.dag.([c, d])) ≈ A
            @test TI.scalar(TI.dag(A, [a, b, c, d]) * A) ≈ norm(A)^2

            # factorisations, and projectors made of their isometries
            Q, R = qr(A, [d, a])
            q = TI.commonind(Q, R)
            @test Q * R ≈ A
            @test same_matrix(TI.matrix(TI.dag(Q, [d, a]) * TI.replaceind(Q, q, q'), [q], [q']), I(TI.dim(q)))
            @test Q * (TI.dag(Q, [d, a]) * A) ≈ A
            U, S, V = svd(A, [b, c])
            @test U * S * V ≈ A
            X, Y, _, _ = TI.factorize_svd(A, [b, c]; ortho = "none")
            @test X * Y ≈ A

            # an identity relabels a leg whichever side it acts from
            k = TI.sim(a)
            δ = TI.delta(ComplexF64, TI.dag(first(TI.commoninds(A, a))), k)
            @test A * δ ≈ TI.replaceind(A, a, k)
            @test δ * A ≈ TI.replaceind(A, a, k)

            # fused legs contract to the same value, and split again
            C = TI.combiner(TI.commoninds(A, [c, d]))
            @test A * C * C ≈ A
            @test B * C * C ≈ B
            @test (A * C) * (B * C) ≈ A * B
            @test (B * C) * (A * C) ≈ A * B

            # an operator and its functions
            r = [TI.prime(a), TI.prime(b)]
            H = TI.random_tensor(ComplexF64, shuffle([r; TI.dag.([a, b])]))
            M = TI.matrix(H, r, [a, b])
            H = TI.from_array(M + M', r, [a, b])
            @test same_matrix(TI.matrix(exp(H), r, [a, b]), exp(M + M'))
            @test same_matrix(TI.matrix(TI.apply(H, H), r, [a, b]), (M + M')^2)
            D, W = eigen(H, r, [a, b]; ishermitian = true)
            @test sort(real(TI.diagonal(D))) ≈ eigvals(Hermitian(M + M'))

            # what a ket leaves on a bond is positive after `gram`, for either arrow
            ket = tensor(a, with_arrow(b, true), with_arrow(c, true))
            m = TI.dag(TI.prime(ket, a)) * ket
            G = TI.matrix(TI.gram(m), [a'], [a])
            @test G ≈ G' && minimum(eigvals(Hermitian(G))) > -1.0e-10 * norm(G)
            @test tr(G) ≈ norm(ket)^2
        end
    end
end
end
