using Test, LinearAlgebra, Random
import LabelledTensors as LT
using LabelledTensors: TensorInterface as TI
@test TI.tensor_backend() === :labelledtensors
@testset "Native backend names" begin
    for name in (LT, :labelledtensors, "LabelledTensors", :lt, :fst, "FastSimpleTensors")
        @test TI.with_tensor_backend(TI.tensor_backend, name) === :labelledtensors
    end
end
@test_throws ArgumentError TI.set_tensor_backend!(:unknown)
@test_throws ArgumentError TI.set_tensor_backend!(:itensors)
@test_throws ArgumentError TI.set_tensor_backend!(:tensorkit)
import ITensors, TensorKit
@test TI.tensor_backend() === :labelledtensors

function check_backend(name)
    rng = Xoshiro(123)
    @test TI.tensor_backend() == name
    for sym in (nothing, "U1", "fZ2")
        leg() = isnothing(sym) ? LT.Index(3) : LT.new_index(3; charges = [0,1,0], symmetry = sym)
        i,j,k,l,m,n = ntuple(_ -> leg(),6)
        a = LT.random_tensor(rng, ComplexF64, [i,LT.dag(k),j,LT.dag(l)])
        b = LT.random_tensor(rng, Float64, [l,m,k,n])
        x = LT.random_tensor(rng, Float64, [m,n])
        for (left, right) in ((a,b), (a,x), (LT.dag(a),a), (x,LT.dag(x)))
            ref = TI.with_tensor_backend(:labelledtensors) do
                left * right
            end
            result = left * right
            @test LT.inds(result) == LT.inds(ref)
            @test result ≈ ref
        end
        @test TI.tensor_backend() == name
        for rows in ([i],[i,j],[i,j,k])
            q,r = qr(a,rows)
            @test q*r ≈ a
            u,s,v = svd(a,rows)
            @test u*s*v ≈ a
            p,t,_,err = LT.factorize_svd(a,rows;maxdim=2)
            @test norm(a-p*t)^2/norm(a)^2 ≈ err atol=1e-10
        end
    end
end
@testset "Switch tensor operations" begin
    for (mod, name) in ((ITensors,:itensors), (TensorKit,:tensorkit))
        TI.with_tensor_backend(mod) do
            check_backend(name)
        end
        @test TI.tensor_backend() === :labelledtensors
        @test_throws ErrorException TI.with_tensor_backend(() -> error("stop"), name)
        @test TI.tensor_backend() === :labelledtensors
        @test TI.set_tensor_backend!(string(mod)) === name
        @test TI.tensor_backend() === name
        @test TI.set_tensor_backend!(LT) === :labelledtensors
    end
end
