using LabelledTensors
using Test

@testset "LabelledTensors.jl" begin
    include("test_interface.jl")
    include("test_native_backend.jl")
    include("factorizations.jl")
    include("reductions.jl")
    include("interleaved.jl")
    include("test_batched.jl")
    include("cpu_kernels.jl")
end
