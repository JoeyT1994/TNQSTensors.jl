# TNQSTensors.jl

[![Line coverage](https://raw.githubusercontent.com/JoeyT1994/TNQSTensors.jl/coverage/coverage.svg)](https://github.com/JoeyT1994/TNQSTensors.jl/actions/workflows/Coverage.yml)

TNQSTensors is designed to be a possible tensor backend for
[TensorNetworkQuantumSimulator.jl](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl),
supporting U(1) and fermionic symmetries and heavily optimized for speed on both CPU and GPU.

The axes of a tensor carry labels (indices). Multiplication sums over shared labels.

```julia
using TNQSTensors

i, j, k = Index(2), Index(3), Index(2)
A = from_array([1.0 2 3; 4 5 6], (i, j))
B = from_array([1.0 0; 0 1; 1 1], (j, k))

@assert array(A * B, i, k) == [4.0 5; 10 11]
```

The [usage guide](docs/usage.md) covers installation, factorizations,
charge conservation, fermionic signs and CUDA support.

## Acknowledgments

This package was created solely to be a self-contained tensor backend for [TensorNetworkQuantumSimulator.jl](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/tree/bb8fc49140bfe523c1bff6d93fc4e1ff13095ab6).
Its index conventions are inspired by [ITensors.jl](https://docs.itensor.org/ITensors/stable/IndexType.html),
and its treatment of symmetry sectors is inspired by
[TensorKit.jl](https://quantumkithub.github.io/TensorKit.jl/stable/man/tensors/). It is not intended to be a competitor of these libraries.
AI coding assistants were used in its development.

[MIT license](LICENSE)
