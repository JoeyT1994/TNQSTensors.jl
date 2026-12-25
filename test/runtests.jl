using FastSimpleTensors
using Test

@testset "FastSimpleTensors.jl" begin
    include("test_interface.jl")
    include("test_native_backend.jl")
    include("interleaved.jl")
    include("test_batched.jl")
end
