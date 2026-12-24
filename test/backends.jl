using Test, LinearAlgebra, Random
import FastSimpleTensors as FST
using FastSimpleTensors: TensorInterface as TI
@test TI.tensor_backend() === :fst
@test_throws ArgumentError TI.set_tensor_backend!(:unknown)
@test_throws ArgumentError TI.set_tensor_backend!(:itensors)
@test_throws ArgumentError TI.set_tensor_backend!(:tensorkit)
import ITensors, TensorKit
@test TI.tensor_backend() === :fst

function check_backend(name)
    rng = Xoshiro(123)
    @test TI.tensor_backend() == name
    for sym in (nothing, "U1", "fZ2")
        leg() = isnothing(sym) ? FST.Index(3) : FST.new_index(3; charges = [0,1,0], symmetry = sym)
        i,j,k,l,m,n = ntuple(_ -> leg(),6)
        a = FST.random_tensor(rng, ComplexF64, [i,FST.dag(k),j,FST.dag(l)])
        b = FST.random_tensor(rng, Float64, [l,m,k,n])
        x = FST.random_tensor(rng, Float64, [m,n])
        for (left, right) in ((a,b), (a,x), (FST.dag(a),a), (x,FST.dag(x)))
            ref = TI.with_tensor_backend(:fst) do
                left * right
            end
            result = left * right
            @test FST.inds(result) == FST.inds(ref)
            @test result ≈ ref
        end
        @test TI.tensor_backend() == name
        for rows in ([i],[i,j],[i,j,k])
            q,r = qr(a,rows)
            @test q*r ≈ a
            u,s,v = svd(a,rows)
            @test u*s*v ≈ a
            p,t,_,err = FST.factorize_svd(a,rows;maxdim=2)
            @test norm(a-p*t)^2/norm(a)^2 ≈ err atol=1e-10
        end
    end
end
@testset "Switch tensor operations" begin
    for (mod, name) in ((ITensors,:itensors), (TensorKit,:tensorkit))
        TI.with_tensor_backend(mod) do
            check_backend(name)
        end
        @test TI.tensor_backend() === :fst
        @test_throws ErrorException TI.with_tensor_backend(() -> error("stop"), name)
        @test TI.tensor_backend() === :fst
        @test TI.set_tensor_backend!(string(mod)) === name
        @test TI.tensor_backend() === name
        @test TI.set_tensor_backend!(FST) === :fst
    end
end
