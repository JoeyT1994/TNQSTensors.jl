using Test
if "first" in ARGS
    import ITensors as IT
end
import FastSimpleTensors as FST
using FastSimpleTensors: TensorInterface as TI
s = FST.Index(2; tags = "S=1/2")
link = FST.Index(3)
a = FST.random_tensor(ComplexF64, [s, link])
b = FST.random_tensor(ComplexF64, [link, FST.Index(2)])
if !("first" in ARGS)
    @test !isdefined(Main, :IT)
    @test isnothing(Base.get_extension(FST, :FastSimpleTensorsITensorsExt))
    import ITensors as IT
end
@testset "Converting dense tensors" begin
    @test !isnothing(Base.get_extension(FST, :FastSimpleTensorsITensorsExt))
    A, B = IT.ITensor(a), IT.ITensor(b)
    @test A isa IT.ITensor
    @test FST.Tensor(A) == a
    @test FST.Tensor(A * B) ≈ a * b
    @test IT.commonind(A, B) == IT.Index(TI.commonind(a, b))
    @test IT.hastags(IT.Index(s), "S=1/2")
    @test FST.Index(IT.prime(IT.Index(s))) == TI.prime(s)
    @test FST.Tensor(IT.prime(A)) == TI.prime(a)
    @test FST.Tensor(IT.dag(A) * A) ≈ TI.dag(a) * a
    @test FST.Tensor(IT.ITensor(TI.dag(a) * a)) ≈ TI.dag(a) * a
    @test IT.ITensor(FST.Tensor(A)) == A
    @test IT.ITensor(a) * IT.ITensor(b) ≈ IT.ITensor(a * b)
    i = IT.Index(2, "Site,n=1"; plev = 2)
    j = IT.Index(2)
    x = IT.ITensor(ComplexF32[1 im; 2+3im 4], i, j)
    y = FST.Tensor(x)
    @test eltype(y) == ComplexF32
    @test IT.ITensor(y) == x
    @test IT.Index(FST.Index(i)) == i
    @test IT.Index(FST.Index(j)) == j
    x[i => 1, j => 1] = -1
    @test y[1, 1] == 1
    X = IT.ITensor(y)
    X[i => 1, j => 1] = -42
    @test y[1, 1] == 1
    @test IT.ITensor(FST.Tensor(IT.delta(i, j))) == IT.delta(i, j)
    @test_throws ArgumentError IT.Index(TI.new_index(2; charges = [0, 1]))
    @test_throws ArgumentError FST.Index(IT.Index(IT.QN(0) => 1, IT.QN(1) => 1))
    @test_throws ArgumentError IT.Index(TI.new_index(2; tags = "a,b,c,d,e"))
end
