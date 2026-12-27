using Test
if "first" in ARGS
    import ITensors as IT
end
import TNQSTensors as LT
using TNQSTensors: TensorInterface as TI
s = LT.Index(2; tags = "S=1/2")
link = LT.Index(3)
a = LT.random_tensor(ComplexF64, [s, link])
b = LT.random_tensor(ComplexF64, [link, LT.Index(2)])
if !("first" in ARGS)
    @test !isdefined(Main, :IT)
    @test isnothing(Base.get_extension(LT, :TNQSTensorsITensorsExt))
    import ITensors as IT
end
@testset "Converting dense tensors" begin
    @test !isnothing(Base.get_extension(LT, :TNQSTensorsITensorsExt))
    A, B = IT.ITensor(a), IT.ITensor(b)
    @test A isa IT.ITensor
    @test LT.Tensor(A) == a
    @test LT.Tensor(A * B) ≈ a * b
    @test IT.commonind(A, B) == IT.Index(TI.commonind(a, b))
    @test IT.hastags(IT.Index(s), "S=1/2")
    @test LT.Index(IT.prime(IT.Index(s))) == TI.prime(s)
    @test LT.Tensor(IT.prime(A)) == TI.prime(a)
    @test LT.Tensor(IT.dag(A) * A) ≈ TI.dag(a) * a
    @test LT.Tensor(IT.ITensor(TI.dag(a) * a)) ≈ TI.dag(a) * a
    @test IT.ITensor(LT.Tensor(A)) == A
    @test IT.ITensor(a) * IT.ITensor(b) ≈ IT.ITensor(a * b)
    i = IT.Index(2, "Site,n=1"; plev = 2)
    j = IT.Index(2)
    x = IT.ITensor(ComplexF32[1 im; 2+3im 4], i, j)
    y = LT.Tensor(x)
    @test eltype(y) == ComplexF32
    @test IT.ITensor(y) == x
    @test IT.Index(LT.Index(i)) == i
    @test IT.Index(LT.Index(j)) == j
    x[i => 1, j => 1] = -1
    @test y[1, 1] == 1
    X = IT.ITensor(y)
    X[i => 1, j => 1] = -42
    @test y[1, 1] == 1
    @test IT.ITensor(LT.Tensor(IT.delta(i, j))) == IT.delta(i, j)
    @test_throws ArgumentError IT.Index(TI.new_index(2; charges = [0, 1]))
    @test_throws ArgumentError LT.Index(IT.Index(IT.QN(0) => 1, IT.QN(1) => 1))
    @test_throws ArgumentError IT.Index(TI.new_index(2; tags = "a,b,c,d,e"))
    # ITensors without allocated entries stand for zeros
    @test LT.Tensor(IT.ITensor(i, j)) == TI.from_array(zeros(2, 2), LT.Index.((i, j)))
    @test eltype(LT.Tensor(IT.ITensor(Float32, i, j))) == Float32
    @test TI.scalar(LT.Tensor(IT.ITensor())) == 0
    @test_throws ArgumentError LT.Tensor(IT.combiner(i, j))
end
