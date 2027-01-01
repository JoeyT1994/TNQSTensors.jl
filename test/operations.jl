# The rest of the interface that TNQS relies on, against dense arrays or a second way to the same result.
module OperationTests
using Adapt: adapt
using LinearAlgebra, Random, Test
using TNQSTensors
using TNQSTensors: TensorInterface as TI, NativeBackend as NB

const SYMMETRIES = ("U1", "fZ2", "fU1", "fU1xfU1")
charge(rng, symmetry) = symmetry == "fU1xfU1" ? (rand(rng, 0:1), rand(rng, 0:1)) : rand(rng, 0:1)
leg(rng, d; symmetry = "U1") = new_index(d; symmetry, charges = [charge(rng, symmetry) for _ in 1:d])

@testset "Index queries" begin
    i, j, k = Index(2; tags = "a"), Index(3), Index(4)
    s, t = random_tensor(Float64, [i, j]), random_tensor(Float64, [j, k])
    @test TI.hascommoninds(s, t) && !TI.hascommoninds(s, k)
    @test TI.noncommoninds(s, t) == [i, k]
    @test TI.noncommonind(s, [i, j, k]) == k
    @test isnothing(commonind(s, k)) && isnothing(TI.noncommonind(s, s))
    @test TI.unioninds(s, t, ()) == [i, j, k]
    @test inds(prime(s)) == [i', j'] && inds(prime(s, 2)) == [i'', j'']
    @test noprime(prime(s, 3)) == s && noprime([i', j]) == [i, j] && noprime(i') == i
    @test inds(replaceinds(s, [i] => [sim(i)])) != inds(s)
    @test copy(i) === i && isequal.(i, [i, j]) == [true, false]
    @test tags(sim(i)) == [:a] && plev(sim(i')) == 0
    @test isnothing(symmetry(i)) && !is_fermionic(i) && !is_fermionic(s)
    @test_throws ArgumentError new_index(2; charges = [0, 1], symmetry = "Z5")
    @test_throws DimensionMismatch new_index(2; charges = [0])

    @test onehot(i => 2, j => 3) == from_array([0.0 0 0; 0 0 1], (i, j))
    @test eltype(onehot(ComplexF32, i => 1)) == ComplexF32
    @test_throws BoundsError onehot(i => 3)
end

@testset "Arithmetic and broadcasting" begin
    rng = Xoshiro(1)
    g, h = leg(rng, 4), leg(rng, 4)
    for legs in ([Index(3), Index(4)], [g, dag(g'), h])
        a = random_tensor(rng, ComplexF64, legs)
        b = random_tensor(rng, ComplexF64, reverse(legs))
        A, B = array(a), array(b, legs...)
        @test array(-a) == -A && array(a / 2) == A / 2
        @test array(real(a)) == real(A) && array(imag(a)) == imag(A)
        @test sum(a) ≈ sum(A) && !iszero(a) && iszero(0 * a)
        @test array(a .* b .+ 2) != A && array(a .+ 2 .* b) ≈ A + 2B
        @test norm(normalize(a)) ≈ 1
        @test inner(a, b) ≈ dot(A, B)
        @test hash(b) == hash(from_array(B, legs)) && from_array(B, legs) == b
        @test a[1, 1, ntuple(_ -> 1, length(legs) - 2)...] == A[1]
        @test sizeof(a) == 16 * length(a) && TI.scalartype(a) == ComplexF64
        @test eltype(adapt(ComplexF32, a)) == ComplexF32 && adapt(ComplexF64, a) === a
        @test adapt(Array, a) == a && TI.datatype(to_cpu(a, ComplexF32)) == Vector{ComplexF32}
        @test TI.dense(a) === a
    end
    i = Index(3)
    M = randn(rng, 3, 3)
    @test tr(from_array(M, (i', i))) ≈ tr(M)
    @test onehot(Index(1) => 1)[] == 1
end

@testset "Combined and summed legs" begin
    i, j, k = Index(2), Index(3), Index(4)
    t = random_tensor(Float64, [i, k, j])
    C = TI.combiner(i, j)
    c = TI.combinedind(C)
    @test dim(c) == 6 && dag(C) === C && adapt(Array, C) === C
    @test array(C * t, c, k) == reshape(array(t, i, j, k), 6, 4)
end

@testset "Fermionic signs: $symmetry" for symmetry in SYMMETRIES
    rng = Xoshiro(2)
    for _ in 1:20
        a, b = leg(rng, 4; symmetry), leg(rng, 4; symmetry)
        s, v = leg(rng, 2; symmetry), rand(rng, Bool) ? leg(rng, 5; symmetry) : dag(leg(rng, 5; symmetry))
        @test TNQSTensors.symmetry(a) == symmetry && is_fermionic(a) == (symmetry != "U1")
        @test all(q -> TI.reduce_charge(symmetry, q) == q, charges(a))

        # `metric_dag` closes a network to its squared norm, whichever way the bond points.
        x, y = random_tensor(rng, ComplexF64, [a, v]), random_tensor(rng, ComplexF64, [dag(v), b])
        @test is_fermionic(x) == (symmetry != "U1")
        bra(t, open) = prime(TI.metric_dag(t, open), v)
        @test scalar((x * y) * TI.metric_dag(x * y, [a, b])) ≈ norm(x * y)^2 atol = 1.0e-10
        @test scalar(contract([x, y, bra(x, a), bra(y, b)])) ≈ norm(x * y)^2 atol = 1.0e-10
        # and `inverse` undoes it for an isometry, which `metric_dag` turns into its adjoint.
        m = random_tensor(rng, ComplexF64, [a, dag(b)])
        iszero(length(m)) && continue
        _, W, Q = svd(m, [dag(b)])      # the new leg points out of Q
        @test TI.metric_dag(TI.metric_dag(Q, a), a; inverse = true) ≈ Q
        @test Q * (TI.metric_dag(Q, a) * m) ≈ m

        # The states projected out of a tensor add up to all of its norm.
        p = random_tensor(rng, ComplexF64, [s, v])
        @test sum(k -> norm(p * TI.basis_projector(s, k))^2, 1:2) ≈ norm(p)^2
        @test TI.map_diag(z -> 2z, delta(dag(a), a')) ≈ 2 * delta(dag(a), a')
    end
    i = Index(2)
    @test TI.basis_projector(i, 2) == onehot(i => 2)
end

@testset "Links that conserve charge" begin
    rng = Xoshiro(3)
    for symmetry in SYMMETRIES, _ in 1:10
        before, after = [leg(rng, 3; symmetry) for _ in 1:2], [dag(leg(rng, 3; symmetry)) for _ in 1:2]
        t = random_tensor(rng, Float64, [before; after])
        iszero(length(t)) && (@test_throws ArgumentError TI.link_index(before, after, 4); continue)
        # A lossless link has the bond dimensions of an exact split.
        l = TI.link_index(before, after, 10^6; tags = "Link")
        U, _, _ = svd(t, before)
        @test sort(charges(l)) == sort(charges(only(uniqueinds(U, before))))
        @test tags(l) == [:Link]
        small = TI.link_index(before, after, 2)
        @test dim(small) <= 2 + length(unique(charges(l)))
        @test issetequal(charges(small), charges(l))
        @test length(random_tensor(rng, Float64, [before; dag(small)])) > 0
        @test dim(TI.link_index(before, after, 2; oversample = 2)) >= dim(small)
    end
end

# Equal singular values in different sectors: whole degenerate groups are preferred.
@testset "Ties between charge sectors" begin
    i = new_index(5; charges = [0, 0, 0, 1, 1])
    t = from_array(Matrix(Diagonal([1.0, 1, 1, 1, 1])), (i, dag(i')))
    for (maxdim, kept) in ((2, [1, 1]), (3, [0, 0, 0]), (5, [0, 0, 0, 1, 1]))
        L, R, S, err = factorize_svd(t, [i]; maxdim)
        @test sort(abs.(charges(commonind(L, R)))) == kept
        @test err ≈ 1 - maxdim / 5
        @test norm(L * R - t)^2 ≈ 5 - maxdim
    end
    # A cutoff removes the smaller value whatever its sector.
    t = from_array(Matrix(Diagonal([1.0, 1.0e-6, 1, 1, 1])), (i, dag(i')))
    L, R = factorize(t, [i]; cutoff = 1.0e-10)
    @test dim(commonind(L, R)) == 4 && isapprox(L * R, t; atol = 1.0e-5)
end

@testset "Batches: $kind" for kind in ("dense", "U1", "fU1")
    rng = Xoshiro(4)
    make(d) = kind == "dense" ? Index(d) : leg(rng, d; symmetry = kind)
    function tensor()
        t = random_tensor(rng, ComplexF64, [make(4), dag(make(rand(rng, 2:6))), make(3)])
        return length(t) > 0 ? t : tensor()     # the charges can rule out every entry
    end
    ts = [tensor() for _ in 1:5]
    b = TI.batch(ts)
    same(x, ys) = length(x) == length(ys) && all(k -> x[k] ≈ ys[k], eachindex(ys))
    @test eltype(b) == Tensor && TI.scalartype(b) == ComplexF64 && TI.batch(b) === b
    @test same(b, ts) && same(b[[4, 2]], ts[[4, 2]])
    @test TI.shares_data(b, b[1:2]) && !TI.shares_data(b, copy(b))
    @test same(dag(b), dag.(ts))
    chosen = [inds(t)[1:1] for t in ts]
    @test same(prime(b, chosen), [prime(t, c) for (t, c) in zip(ts, chosen)])
    @test same(noprime(prime(b, chosen)), ts)
    @test TI.scalartype(adapt(ComplexF32, b)) == ComplexF32 && same(adapt(Array, b), ts)
    @test TI.scalartype(to_cpu(b, ComplexF32)) == ComplexF32

    us = [t + 2 * random_tensor(rng, ComplexF64, reverse(inds(t))) for t in ts]
    swapped = [NB.permuted(u, reverse(inds(u))) for u in us]
    factors = ComplexF64[1, 2, 3im, 4, 5]
    plans = Dict{Any, Any}()
    for p in (nothing, plans, plans)
        @test TI.batched_inner(b, TI.batch(swapped); plans = p) ≈ [inner(t, u) for (t, u) in zip(ts, us)]
        @test same(TI.batched_scale(b, factors; plans = p), ts .* factors)
    end
    @test_throws DimensionMismatch TI.batched_scale(b, factors[1:2])
    @test_throws DimensionMismatch TI.batched_inner(b, b[[2, 1, 3, 4, 5]])

    c = copy(b)
    c[2:3] = TI.batch(swapped[2:3])
    @test same(c, [ts[1]; us[2:3]; ts[4:5]]) && same(b, ts)

    lefts = [inds(t)[1:2] for t in ts]
    for reduce_only in (false, true)
        Q, R = TI.batched_qr(b, lefts; reduce_only)
        for k in eachindex(ts)
            @test Q[k] * R[k] ≈ ts[k]
            q = commonind(Q[k], R[k])
            M = matrix(Q[k], lefts[k], [q])
            @test M' * M ≈ I
        end
    end
end

# A view is stored like a device array: its type is neither `Array` nor a BLAS vector to the CPU kernels.
as_view(t) = TI.wrap_array(view(copy(t.data), :), inds(t))
@testset "Fused kernels on other storage" begin
    rng = Xoshiro(5)
    message(T, b; low = false) = (A = randn(rng, T, dim(b), low ? 1 : dim(b)); from_array(A * A' + (low ? 0 : 1) * I, rand(rng, Bool) ? (b, b') : (b', b)))
    for (T, store) in ((Float64, as_view), (ComplexF64, as_view), (BigFloat, identity)), nb in 1:4, trial in 1:6
        s = Index(2)
        bonds = [Index(rand(rng, (1, 2, 5, 9))) for _ in 1:nb]
        ψ = random_tensor(rng, T, shuffle(rng, [s; bonds]))
        ms = [message(T, b) for b in bonds]
        op = random_tensor(rng, T, [s', s])
        out = first(bonds)
        m = TI.fused_norm_message(store(ψ), [s], store.(ms[2:end]))
        expected = contract([[ψ]; ms[2:end]; [dag(prime(ψ, bonds))]])
        @test array(m, out, out') ≈ array(expected, out, out')
        n = TI.fused_norm_scalar(store(ψ), [s], store.(ms), [store(op)])
        @test n ≈ scalar(contract([[ψ]; ms; [op, dag(prime(ψ))]])) atol = 1.0e-8 * norm(ψ)^2
    end
    # Site tensors on the CPU with messages stored elsewhere take the generic weighted QR.
    for T in (Float64, ComplexF64, Float32), nb in 1:3, trial in 1:8, reduce_only in (false, true)
        s = Index(2)
        bonds, out = [Index(rand(rng, (2, 3, 4))) for _ in 1:nb], Index(rand(rng, (2, 7, 40)))
        ψ = random_tensor(rng, T, shuffle(rng, [s; out; bonds]))
        envs = [trial == 1 ? from_array(Matrix{T}(Diagonal(rand(rng, real(T), dim(b)) .+ 1)), (b, b')) : message(T, b) for b in bonds]
        before = copy(ψ)
        Q, R = TI.fused_gauged_qr(ψ, [out, s], as_view.(envs), 10 * eps(real(T)); reduce_only)
        @test ψ == before
        @test array(Q * R, inds(ψ)...) ≈ array(ψ) rtol = 100 * sqrt(eps(real(T)))
        reduce_only && continue
        q = commonind(Q, R)
        W = contract([[Q]; envs; [dag(prime(Q))]])
        @test array(W, q, q') ≈ I rtol = 100 * sqrt(eps(real(T)))
    end
    # A singular message projects onto its range. A negative one is left to the caller.
    b, c = Index(4), Index(6)
    ψ = random_tensor(rng, Float64, [b, c])
    low = message(Float64, b; low = true)
    for store in (identity, as_view)
        Q, R = TI.fused_gauged_qr(ψ, [c], [store(low)], 1.0e-12)
        P = matrix(low, [b], [b']) / tr(low)
        @test matrix(Q * R, [b], [c]) ≈ P * matrix(ψ, [b], [c])
        @test isnothing(TI.fused_gauged_qr(ψ, [c], [store(-1 * low)], 1.0e-12))
    end
end

@testset "Large weights" begin
    rng = Xoshiro(6)
    b, c = Index(40), Index(50)
    A = randn(rng, 40, 40)
    env = from_array(A * A' + I, (b, b'))
    ψ = random_tensor(rng, Float64, [b, c])
    Q, R = TI.fused_gauged_qr(ψ, [c], [env], 1.0e-14)
    @test Q * R ≈ ψ
end

# Threaded charge blocks and dense products give the results of a single thread.
@testset "Work shared between threads" begin
    rng = Xoshiro(7)
    blas = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        q = repeat(0:3; inner = 60)
        i, j, k = [new_index(240; charges = q) for _ in 1:3]
        a, b = random_tensor(rng, ComplexF64, [i, dag(j)]), random_tensor(rng, ComplexF64, [j, dag(k)])
        @test array(a * b) ≈ array(a) * array(b)
        for f in (t -> svd(t, [i]), t -> qr(t, [i]), t -> factorize(t, [i]))
            @test reduce(*, f(a)) ≈ a
        end
        for (m, n) in ((600, 300), (300, 600))
            x, y, z = Index(m), Index(300), Index(n)
            c, d = random_tensor(rng, Float64, [y, x]), random_tensor(rng, Float64, [z, y])
            @test array(c * d, x, z) ≈ array(c, x, y) * array(d, y, z)
        end
    finally
        BLAS.set_num_threads(blas)
    end
end

@testset "Independent calls on several threads" begin
    rng = Xoshiro(8)
    blas = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        @test TI.map_workers() == Threads.nthreads()
        @test TI.threaded_map(x -> x^2, 1:50) == (1:50) .^ 2
        @test TI.threaded_map(x -> x^2, 1:50) isa Vector{Int}
        @test TI.threaded_map(sum, ((1, 2), (3, 4))) == [3, 7]
        @test isempty(TI.threaded_map(sqrt, Float64[])) && TI.threaded_map(sqrt, [4.0]) == [2.0]
        # The error is that of a loop, and later calls work.
        attempt = try
            TI.threaded_map(x -> x < 5 ? x : throw(DomainError(x)), 1:40)
        catch err
            err
        end
        @test attempt isa DomainError && attempt.val == 5

        # Calls at the same time share plans, but neither scratch space nor results.
        for symmetry in (nothing, "U1", "fU1")
            space(d) = isnothing(symmetry) ? Index(d) : leg(rng, d; symmetry)
            i, j, k, s = space(12), space(12), space(12), space(4)
            ts = [random_tensor(rng, ComplexF64, [i, s, dag(j), k]) for _ in 1:12]
            m = random_tensor(rng, ComplexF64, [j, dag(j')])
            function f(t)
                q, r = qr(t * m, [i, s])
                u, v, _, err = factorize_svd(t, [i, s]; maxdim = 5)
                return array(q * r, i, s, j', k), array(u * v, i, s, j, k), err
            end
            clear_caches!()
            together = TI.threaded_map(f, ts)
            @test all(isapprox(x, y; rtol = 1.0e-12) for (a, b) in zip(together, map(f, ts)) for (x, y) in zip(a, b))
        end

        # The workers keep their buffers for as long as the scope is open.
        TI.with_kernel_workspace() do
            own = TI.kernel_workspace()
            seen() = (sleep(0.002); objectid(TI.kernel_workspace()))
            first_run = unique(TI.threaded_map(_ -> seen(), 1:40))
            @test unique(TI.threaded_map(_ -> seen(), 1:40)) ⊆ [objectid(own); objectid.(get(own, :workers, []))]
            @test length(first_run) <= Threads.nthreads()
            @test TI.kernel_workspace() === own
        end
        # A call can use threads itself.
        @test TI.threaded_map(n -> sum(TI.threaded_map(abs2, 1:n)), 1:6) == cumsum((1:6) .^ 2)
        # No two calls use the same scratch space at the same time, at either level.
        in_use, clashes, guard = Set{UInt}(), Threads.Atomic{Int}(0), ReentrantLock()
        function use_workspace(_)
            id = objectid(TI.kernel_workspace())
            @lock guard (id in in_use && Threads.atomic_add!(clashes, 1); push!(in_use, id))
            sleep(0.002)
            @lock guard delete!(in_use, id)
        end
        for _ in 1:2
            TI.threaded_map(_ -> TI.threaded_map(use_workspace, 1:8), 1:8)
        end
        @test clashes[] == 0

        # With threads in BLAS the calls stay on this task.
        BLAS.set_num_threads(2)
        if BLAS.get_num_threads() == 2
            here = current_task()
            @test TI.map_workers() == 1
            @test all(TI.threaded_map(_ -> current_task() === here, 1:20))
        end
    finally
        BLAS.set_num_threads(blas)
    end
end

@testset "QR of several charge blocks at once: $T" for T in (Float64, ComplexF32)
    blas = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        rng = Xoshiro(9)
        blocks = [randn(rng, T, m, n) for (m, n) in ((70, 70), (40, 90), (150, 30), (300, 100), (8, 8), (90, 60))]
        for f in (NB.matrix_qr_factors, TI.isometric_split)
            for (M, (Q, R)) in zip(blocks, NB.factor_blocks(f, blocks))
                @test Q * R ≈ M && Q' * Q ≈ I && size(Q, 2) == min(size(M)...)
                @test f === TI.isometric_split || istriu(R)
            end
        end
    finally
        BLAS.set_num_threads(blas)
    end
end

@testset "Other number types" begin
    i, j = new_index(3; charges = [0, 1, 1]), new_index(4; charges = [0, 0, 1, 2])
    a = from_array(big.(array(random_tensor(Xoshiro(8), Float64, [i, dag(j)]))), (i, dag(j)))
    b = from_array(big.(array(random_tensor(Xoshiro(9), Float64, [j, dag(i')]))), (j, dag(i')))
    @test eltype(a * b) == BigFloat
    @test array(a * b) ≈ array(a) * array(b) rtol = 1.0e-60
end

@testset "Rejected input: $kind" for kind in ("dense", "U1", "fU1")
    leg() = kind == "dense" ? Index(4) : new_index(4; charges = [0, 1, 1, 0], symmetry = kind)
    i, j, k, z = (leg() for _ in 1:4)
    t = random_tensor(Xoshiro(10), Float64, [i, dag(j), k])
    splits = (svd, qr, factorize, factorize_svd, (t, l) -> TI.truncated_svd(t, l; trunc = TI.truncation_strategy(; maxdim = 2)))
    for f in splits
        @test_throws ArgumentError f(t, [z])
        @test_throws ArgumentError f(t, [i, z])
        @test_throws ArgumentError f(t, [i'])
        @test commoninds(first(f(t, [k, i])), t) == [k, i]
    end
    @test_throws ArgumentError factorize(t, [z]; ortho = "right")
    @test_throws ArgumentError TI.batched_qr(TI.batch([t, t]), [[i], [z]])
    # Another tensor stands for the legs it shares.
    s = random_tensor(Xoshiro(11), Float64, [dag(i), z])
    @test commoninds(first(qr(t, s)), t) == [i]
    @test reduce(*, qr(t, s)) ≈ t

    # An assignment would also change the tensors that share this storage.
    before = copy(t)
    @test_throws ArgumentError t .*= 2
    @test_throws ArgumentError t .= 0
    @test t == before && 2 .* t == t * 2
end

@testset "Arrays of another rank" begin
    i, j = Index(2), Index(3)
    @test_throws DimensionMismatch from_array(ones(3, 2, 1), (i, j))
    @test_throws DimensionMismatch from_array(ones(2, 3, 1), (i, j))
    @test_throws DimensionMismatch from_array(ones(2, 1, 3), [i], [j])
    @test array(from_array(1.0:6.0, (i, j))) == reshape(1:6, 2, 3)
end

@testset "Stored plans" begin
    rng = Xoshiro(12)
    i, j, k = (leg(rng, 6; symmetry = "fU1") for _ in 1:3)
    a, b = random_tensor(rng, Float64, [i, dag(j), k]), random_tensor(rng, Float64, [j, dag(k), dag(i')])
    clear_caches!()
    @test NB.DEVICE_TABLE_BYTES[] == 0 && isempty(NB.LAYOUTS)
    c = a * b
    @test !isempty(NB.LAYOUTS)
    # The path of a device, on arrays of the CPU
    move(t, p) = invoke(NB.to_b!, Tuple{AbstractVector, AbstractVector, NB.Copies}, similar(t.data), t.data, p)
    p = NB.permutation(a.layout, [3, 1, 2])
    moved = move(a, p)
    bytes = NB.DEVICE_TABLE_BYTES[]
    @test bytes >= 4 * length(a) && length(p.on_device) == 1
    @test move(a, p) == moved && NB.DEVICE_TABLE_BYTES[] == bytes
    # A table over the limit replaces all others.
    other = Dict{Any, Tuple{AbstractVector, Union{Nothing, AbstractVector}}}()
    @lock NB.LAYOUT_LOCK NB.count_device_table!(other, 100, 99)
    @test NB.DEVICE_TABLE_BYTES[] == 100 && isempty(p.on_device)
    @test move(a, p) == moved && length(p.on_device) == 1
    # Tensors from before a clearing work with those from after it.
    clear_caches!()
    @test NB.DEVICE_TABLE_BYTES[] == 0 && isempty(p.on_device) && isempty(NB.GROUPED_BLOCKS)
    @test a * b ≈ c && a * copy(b) ≈ c && a + from_array(array(a), inds(a)) ≈ 2a
    @test array(a, k, i, j) == array(from_array(array(a), inds(a)), k, i, j)
end

@testset "Algorithm tokens" begin
    alg = TI.Algorithm("bp"; maxiter = 5)
    @test alg isa TI.Algorithm"bp" && alg.kwargs.maxiter == 5 && TI.Algorithm(alg) === alg
    @test startswith(sprint(show, alg), "Algorithm\"bp\"")
end
end
