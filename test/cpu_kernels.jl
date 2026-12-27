# The fused kernels, factorizations and storage reuse on the CPU against plain contractions.
module CPUKernelTests
using LinearAlgebra, Random, Test
using TNQSTensors
using TNQSTensors: TensorInterface as TI, NativeBackend as NB

const TYPES = (Float32, Float64, ComplexF32, ComplexF64)
tolerance(T) = 200 * sqrt(eps(real(T)))

# A positive message on the bond b, stored with its legs in either order
function message(rng, T, b; diagonal = false)
    M = diagonal ? Matrix{T}(Diagonal(rand(rng, real(T), b.dim) .+ 1)) : (A = randn(rng, T, b.dim, b.dim); A * A' + I)
    return rand(rng, Bool) ? from_array(M, (b, b')) : from_array(permutedims(M), (b', b))
end

@testset "Fused messages and norms" begin
    rng = Xoshiro(21)
    for T in TYPES, Tm in TYPES, nb in 1:4, ns in 0:2, trial in 1:3
        s = [Index(rand(rng, 1:3)) for _ in 1:ns]
        b = [Index(rand(rng, (1, 2, 3, 5, 9))) for _ in 1:nb]
        ψ = random_tensor(rng, T, shuffle(rng, [s; b]))
        ms = [message(rng, Tm, x; diagonal = trial == 3) for x in b]
        out, rest = b[1], ms[2:end]

        m = TI.with_kernel_workspace(() -> TI.fused_norm_message(ψ, s, shuffle(rng, rest)))
        expected = contract([[ψ]; rest; [dag(prime(ψ, b))]])
        @test eltype(m) == eltype(expected)
        @test array(m, out, out') ≈ array(expected, out, out') rtol = tolerance(Float32)

        ops = [random_tensor(rng, T, [x', x]) for x in s if rand(rng, Bool)]
        acted = [x for x in s if any(o -> x in inds(o), ops)]
        bra = dag(prime(ψ, [b; acted]))
        @test TI.fused_norm_scalar(ψ, s, ms, ops) ≈ scalar(contract([[ψ]; ms; ops; [bra]])) rtol = 1.0e-2 atol = 1.0e-2 * norm(ψ)^2
    end
end

@testset "Gauged QR, reduce_only = $reduce_only" for reduce_only in (false, true)
    rng = Xoshiro(22)
    # `free` legs have no message and stay on Q, like the ancilla of a thermal state.
    for T in TYPES, nb in 2:4, free in 0:1, trial in 1:3
        s, a = Index(rand(rng, 1:3)), [Index(2) for _ in 1:free]
        b = [Index(rand(rng, (1, 2, 3, 5))) for _ in 1:nb]
        ψ = random_tensor(rng, T, shuffle(rng, [s; a; b]))
        envs = [message(rng, T, x; diagonal = trial == 3) for x in b[2:end]]
        before = copy(ψ)
        Q, R = TI.fused_gauged_qr(ψ, [b[1], s], shuffle(rng, envs), 10 * eps(real(T)); reduce_only)
        q = commonind(Q, R)
        @test ψ == before
        @test eltype(Q) == eltype(R) == T
        @test issetequal(inds(R), [q, b[1], s])
        @test array(Q * R, inds(ψ)...) ≈ array(ψ) rtol = tolerance(T)
        reduce_only && continue
        W = contract([[Q]; envs; [dag(prime(Q, [b[2:end]; q]))]])
        @test array(W, q, q') ≈ I rtol = tolerance(T)
    end
end

# `svd` iterates U, S, V: mixing up V and its adjoint keeps the shapes of a square matrix.
@testset "Truncated factorizations of $T" for T in TYPES
    rng = Xoshiro(23)
    for (m, n) in ((1, 4), (4, 1), (4, 4), (6, 9), (9, 6)), ortho in ("left", "right", "none"), maxdim in (nothing, 3)
        i, j, k = Index(m), Index(n), Index(2)
        t = random_tensor(rng, T, shuffle(rng, [i, j, k]))
        before = copy(t)
        left = [i]
        L, R, S, err = factorize_svd(t, left; ortho, maxdim)
        l = commonind(L, R)
        @test t == before && left == [i]
        s = svdvals(TI.matrix(t, [i], [j, k]))
        kept = min(length(s), something(maxdim, length(s)))
        @test diagonal(S) ≈ s[1:kept]
        @test norm(L * R - t)^2 ≈ sum(abs2, s[(kept + 1):end]) atol = tolerance(T)
        @test err ≈ sum(abs2, s[(kept + 1):end]) / sum(abs2, s) atol = tolerance(T)
        gram(x) = array(x * dag(prime(x, l)), l, l')
        weight = Diagonal(s[1:kept])
        @test gram(L) ≈ (ortho == "left" ? I : ortho == "right" ? weight^2 : weight) atol = tolerance(T) * first(s)^2
        @test gram(R) ≈ (ortho == "right" ? I : ortho == "left" ? weight^2 : weight) atol = tolerance(T) * first(s)^2
    end
end

@testset "Storage of intermediate results" begin
    rng = Xoshiro(24)
    # Large enough to be kept for the next product of the same size
    is = [Index(24) for _ in 1:7]
    ts = [random_tensor(rng, ComplexF64, [is[k], is[k + 1]]) for k in 1:6]
    copies = copy.(ts)
    M = reduce(*, [array(t, is[k], is[k + 1]) for (k, t) in enumerate(ts)])
    results = TI.with_kernel_workspace() do
        [contract(ts; sequence) for sequence in (nothing, [[1, 2], [3, 4], [5, 6]], [[[[[6, 5], 4], 3], 2], 1], [1:3, 4:6])]
    end
    # Later contractions must not write into earlier results or into the operands.
    @test all(r -> array(r, is[1], is[7]) ≈ M, results)
    @test allunique(pointer(r.data) for r in results)
    @test ts == copies
    # A single tensor is passed through and never recycled.
    @test contract([ts[1]]) == ts[1]
    @test array(contract([ts[1]]), is[1], is[2]) == array(copies[1])

    # Every task has its own storage.
    tasks = [Threads.@spawn all(_ -> array(contract(ts), is[1], is[7]) ≈ M, 1:20) for _ in 1:8]
    @test all(fetch, tasks)
end

@testset "Custom products can retain contraction storage" begin
    n = 32
    i, j, k = Index(n), Index(n), Index(n)
    A = from_array(Matrix{Float64}(I, n, n), [i, j])
    B = from_array(ones(n, n), [j, k])
    Z = from_array(zeros(n, n), [j, k])
    unit = from_array([1.0], Index[])
    TI.with_kernel_workspace() do
        # A view of an intermediate can itself be the final result.
        as_view(a, b) = b === unit ? TI.wrap_array(view(a.data, :), a.legs) : a * b
        result = contract([A, B, unit]; product = as_view)
        later = A * Z
        @test !Base.mightalias(result.data, later.data)
        @test all(isone, result.data)

        # An observer can keep the result of a nested branch without returning a view.
        saved = Tensor[]
        observe(a, b) = (push!(saved, a * b); last(saved))
        result = contract([unit, A, B]; sequence = [1, [2, 3]], product = observe)
        later = A * Z
        @test !Base.mightalias(first(saved).data, later.data)
        @test all(isone, first(saved).data) && all(isone, result.data)

        # A callback can return borrowed storage unrelated to either operand.
        borrowed = A * B
        cached(a, b) = b === B ? borrowed : a * b
        result = contract([A, B, unit]; product = cached)
        later = A * Z
        @test !Base.mightalias(borrowed.data, later.data)
        @test all(isone, borrowed.data) && all(isone, result.data)

        # The native path still reuses the temporary, never the live result.
        result = contract([A, B, unit])
        pool = TI.kernel_workspace()[NB.FreeVectors{Float64}]
        temporary = last(pool.vectors)
        later = A * Z
        @test later.data === temporary
        @test all(isone, result.data) && all(iszero, later.data)
    end
end

@testset "Contraction sequences" begin
    i = Index(2)
    ts = [random_tensor(Float64, [i, Index(2)]) for _ in 1:2]
    push!(ts, random_tensor(Float64, [Index(2)]))
    for sequence in ([1, 2], [1, 1, 3], [1, 2, 3, 3], [1, 2, 4], [[1, 2], []])
        @test_throws ArgumentError contract(ts; sequence)
    end
    @test contract(ts; sequence = [3, [2, 1]]) ≈ contract(ts)
end

@testset "Indices" begin
    # Seeding the global RNG must not repeat ids, nor may tasks.
    Random.seed!(1); i = Index(2)
    Random.seed!(1); @test Index(2) != i
    ids = reduce(vcat, fetch.([Threads.@spawn [Index(2).id for _ in 1:2000] for _ in 1:8]))
    @test allunique(ids)
    @test !any(NB.is_charge_id, ids)

    @test tags(Index(2; tags = "a,,b,")) == [:a, :b]
    @test tags(Index(2; tags = :Site)) == [:Site]
    @test tags(Index(2; tags = ["a", "b"])) == [:a, :b]
    @test endswith(sprint(show, prime(i, -1)), "'^-1")
    @test endswith(sprint(show, prime(i, 2)), "''")
end

@testset "Construction and comparison" begin
    i, j = Index(2), Index(3)
    # The caller's vector of indices stays the caller's.
    for make in (from_array, TI.wrap_array)
        legs = [i, j]
        t = make(ones(2, 3), legs)
        push!(legs, Index(1))
        @test ndims(t) == 2
    end
    # Entries of the wrong shape would be scrambled silently.
    @test_throws DimensionMismatch from_array(ones(3, 2), (i, j))
    @test size(from_array(ones(6), (i, j))) == (2, 3)

    # Integers cannot hold the results of factorizations.
    for A in ([1 0; 0 1], [1 0; 0 im], [1//2 0; 0 1])
        @test eltype(from_array(A, (i, i'))) == float(eltype(A))
        @test eltype(TI.from_matrix(A, [i], [i'])) == float(eltype(A))
    end

    t = random_tensor(ComplexF64, [i, j])
    @test [t[a, b] for a in 1:2, b in 1:3] == array(t, i, j)
    @test_throws BoundsError t[3, 1]
    @test size(t, 1) == 2 && size(t, 2) == 3

    # Different charges, arrows or dimensions make tensors unequal rather than an error.
    g = new_index(3; charges = [0, 1, 1])
    u = random_tensor(ComplexF64, [g, dag(g')])
    @test u == copy(u)
    @test u != dag(u)
    @test u != TI.ungraded(u)
    @test t != random_tensor(ComplexF64, [NB.Index(i.id, 0, 3, i.tags), j])
end

@testset "Storage outside BLAS types" begin
    i, j = Index(3), Index(4)
    # Array types other than `Array` are kept, as a device array has to be.
    A = randn(Xoshiro(26), 3, 4)
    w = from_array(GenericArray(A), (i, j))
    @test w.data isa GenericArray
    @test parent(TI.matrix(w, [i], [j])) isa GenericArray
    @test diagonal(w) isa GenericArray
    @test array(w * dag(prime(w, i)), i, i') ≈ A * A'
    t = from_array(big.(randn(Xoshiro(25), 3, 4)), (i, j))
    @test eltype(t) == BigFloat
    @test scalar(dag(t) * t) ≈ norm(t)^2 rtol = 1.0e-60
    @test dot(t, t) ≈ norm(t)^2 rtol = 1.0e-60
    @test norm(2t - t - t) == 0
end
end
