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
