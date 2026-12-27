@testset "Labelled contraction" begin
    i, j, k = Index(2), Index(3), Index(2)
    A = [1.0 2 3; 4 5 6]
    B = [1.0 0; 0 1; 1 1]
    a = from_array(A, (i, j))
    b = from_array(B, (j, k))
    c = a * b
    @test array(c, i, k) == A * B
    @test contract([a, b]) == c
    @test commonind(a, b) == j
    @test scalar(dag(a) * a) == sum(abs2, A)
    @test array(c, k, i) == transpose(A * B)
    @test length(inds(a * replaceind(b, j, sim(j)))) == 4
end

@testset "Truncated SVD" begin
    i, j = Index(2), Index(2)
    t = from_array([3.0 0; 0 1], (i, j))
    L, R, S, err = factorize_svd(t, [i]; maxdim = 1, ortho = "none")
    @test diagonal(S) ≈ [3.0]
    @test matrix(L * R, [i], [j]) ≈ [3.0 0; 0 0]
    @test err ≈ 0.1
end

@testset "Charge conservation" begin
    i = new_index(2; charges = [0, 1], symmetry = "U1")
    j = sim(i)
    t = from_array([1.0 0; 0 2], (i, dag(j)))
    @test isgraded(t)
    @test charges(i) == [0, 1]
    @test length(t) == 2
    @test array(t) == [1.0 0; 0 2]
    @test_throws ArgumentError from_array([0.0 1; 0 0], (i, dag(j)))
end

@testset "Grouped U(1) maps with repeated and unequal sectors" begin
    TI = TNQSTensors.TensorInterface
    NB = TNQSTensors.NativeBackend
    leg(q) = new_index(length(q); charges = q)
    i, j, k, l, m, n = map(leg, ([0, 1, 0], [-1, 0, 0, 1], [0, 1, 2], [0, -1, 0], [0, 1, 1], [-1, 0, 1]))
    a = random_tensor(ComplexF64, (i, j, dag(k), dag(l)))
    b = random_tensor(ComplexF64, (k, l, dag(m), dag(n)))
    @test NB.fusion(a.layout, [1,2,3,4], 2).copies.identity
    ax, bx = array(a), array(b)
    @test matrix(a * b, [i,j], [m,n]) ≈ reshape(ax, 12, 9) * reshape(bx, 9, 9)
    @test array(dag(a)) == conj.(ax)
    @test array(a, k,i,j,l) == permutedims(ax, (3,1,2,4))
    @test array(a, l,k,j,i) == permutedims(ax, (4,3,2,1))
    @test from_array(ax, inds(a)) == a
    c = TI.combiner(i,j)
    @test a * c * c == a
    x = sim(l)
    t, _ = TI.directsum(a => l, replaceind(a,l,x) => x)
    @test array(t) == cat(ax, ax; dims=4)
    u, v, _, _ = factorize_svd(a, [i,j]; cutoff=0.0)
    @test array(u * v, i,j,k,l) ≈ ax
    @test array(from_array(permutedims(ax, (1,3,2,4)), (i,dag(k),j,dag(l))) * b, i,j,m,n) ≈ array(a*b)
end

@testset "Matrix shapes" begin
    TI = TNQSTensors.TensorInterface
    i, j, k = Index(2), Index(2), Index(2)
    M = reshape(1.0:8.0, 2, 4)
    for f in (from_array, TI.from_matrix)
        @test matrix(f(M, [i], [j, k]), [i], [j, k]) == M
        @test_throws DimensionMismatch f(permutedims(M), [i], [j, k])
    end
    @test array(from_array(reshape(M, 2, 2, 2), [i], [j, k])) == reshape(M, 2, 2, 2)
    @test array(from_array(vec(M), [i], [j, k])) == reshape(M, 2, 2, 2)
    @test array(from_array([1.0 2; 3 4], [i, j], Index[])) == [1 2; 3 4]
    g, h = new_index(2; charges = [0, 1]), new_index(3; charges = [0, 1, 1])
    G = [1.0 0 0; 0 2 3]
    for f in (from_array, TI.from_matrix)
        @test matrix(f(G, [g], [h]), [g], [h]) == G
        @test_throws DimensionMismatch f(permutedims(G), [g], [h])
    end
end

@testset "Exported names have docstrings" begin
    if isdefined(Base.Docs, :undocumented_names)
        @test isempty(Base.Docs.undocumented_names(TNQSTensors))
    end
end
