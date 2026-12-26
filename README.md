# LabelledTensors.jl

LabelledTensors is designed as the default tensor backend of
[TensorNetworkQuantumSimulator.jl](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl),
supporting U(1) and fermionic symmetries and optimized for pure speed and
stability.

The axes of a tensor carry labels. Multiplication sums over shared labels
and leaves the other axes in the result.

```julia
using LabelledTensors

i, j, k = Index(2), Index(3), Index(2)
A = from_array([1.0 2 3; 4 5 6], (i, j))
B = from_array([1.0 0; 0 1; 1 1], (j, k))

@assert array(A * B, i, k) == [4.0 5; 10 11]
```

The [usage guide](docs/usage.md) covers installation, factorizations,
charge conservation, fermionic signs and CUDA support.

## Acknowledgments

This package grew out of [TensorNetworkQuantumSimulator.jl](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/tree/bb8fc49140bfe523c1bff6d93fc4e1ff13095ab6).
Its index conventions follow [ITensors.jl](https://docs.itensor.org/ITensors/stable/IndexType.html),
and its treatment of symmetry sectors shares ideas with
[TensorKit.jl](https://quantumkithub.github.io/TensorKit.jl/stable/man/tensors/).
AI coding assistants were used extensively in development and likely drew
on both projects. We thank their authors and contributors.

[MIT license](LICENSE)
