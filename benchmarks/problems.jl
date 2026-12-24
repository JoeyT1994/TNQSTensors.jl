# Two tensors A[L,K] and B[K,R], with each group a tuple of leg dimensions.
# Scrambled layouts interleave the same free and shared legs in both inputs.
struct Problem
    name::String
    size::Int
    left::Tuple
    shared::Tuple
    right::Tuple
    layout::Symbol
    sectors::Int
end

function problems()
    cases = Problem[]
    for n in (16, 64, 256, 1024)
        push!(cases, Problem("matrix", n, (n,), (n,), (n,), :grouped, 1))
    end
    for scrambled in (false, true)
        for n in (16, 64, 256, 512)
            push!(cases, Problem("MPS", n, (n, 2), (n,), (2, n), scrambled ? :mps : :grouped, 1))
        end
        for n in (4, 8, 16, 32)
            push!(cases, Problem("rank4", n, (n, n), (n, n), (n, n), scrambled ? :four : :grouped, 1))
        end
        for n in (4, 8, 16, 24)
            push!(cases, Problem("rank5", n, (n, n, 2), (n, n), (2, n, n), scrambled ? :five : :grouped, 1))
        end
    end
    for q in (2, 4, 8, 16, 32)
        push!(cases, Problem("U1matrix", 512, (512,), (512,), (512,), :grouped, q))
    end
    for n in (8, 16, 24, 32)
        push!(cases, Problem("U1rank4", n, (n, n), (n, n), (n, n), :grouped, 4))
    end
    return cases
end

function permutations(p)
    p.layout == :mps && return ((1, 3, 2), (2, 1, 3))
    p.layout == :four && return ((1, 3, 2, 4), (1, 3, 2, 4))
    p.layout == :five && return ((1, 4, 2, 5, 3), (1, 3, 2, 4, 5))
    return (ntuple(identity, length(p.left) + length(p.shared)),
            ntuple(identity, length(p.shared) + length(p.right)))
end

charges(n, q) = repeat(0:(q - 1); inner = div(n, q))
function fused_charges(ds, q)
    legs = map(n -> charges(n, q), ds)
    return vec([sum(legs[j][idx[j]] for j in eachindex(ds)) for idx in CartesianIndices(ds)])
end

function inputs(p)
    # For a fixed family and size both layouts have identical numerical entries.
    rng = Xoshiro(1234 + p.size + 1000 * p.sectors)
    A = randn(rng, ComplexF64, prod(p.left), prod(p.shared))
    B = randn(rng, ComplexF64, prod(p.shared), prod(p.right))
    if p.sectors > 1
        l, k, r = map(ds -> fused_charges(ds, p.sectors), (p.left, p.shared, p.right))
        A[l .!= transpose(k)] .= 0
        B[k .!= transpose(r)] .= 0
    end
    expected = reshape(A * B, p.left..., p.right...)
    return reshape(A, p.left..., p.shared...), reshape(B, p.shared..., p.right...), expected
end

function labelled(p, A, B, index, dag, wrap)
    l, k, r = map(ds -> map(n -> index(n, p.sectors), ds), (p.left, p.shared, p.right))
    pa, pb = permutations(p)
    ai, bi = (l..., dag.(k)...), (k..., dag.(r)...)
    a = wrap(permutedims(A, pa), map(i -> ai[i], pa))
    b = wrap(permutedims(B, pb), map(i -> bi[i], pb))
    return a, b, (l..., dag.(r)...)
end

fstindex(n, q) = q == 1 ? FST.Index(n) : FST.new_index(n; charges = charges(n, q))
itindex(n, q) = q == 1 ? IT.Index(n) : IT.Index([IT.QN(j) => div(n,q) for j in 0:(q-1)])
tkspace(n, q) = q == 1 ? TK.ComplexSpace(n) : TK.U1Space((j => div(n,q) for j in 0:(q-1))...)

function tensormaps(p, A, B)
    l, k, r = map(ds -> reduce(⊗, map(n -> tkspace(n, p.sectors), ds)), (p.left, p.shared, p.right))
    a, b = TK.TensorMap(A, l, k), TK.TensorMap(B, k, r)
    if p.layout != :grouped
        pa, pb = permutations(p)
        na, nb = length(p.left), length(p.shared)
        a = TK.permute(a, (pa[1:na], pa[na+1:end]))
        b = TK.permute(b, (pb[1:nb], pb[nb+1:end]))
    end
    return a, b
end

# TensorKit composition handles consecutive groups. For the other patterns,
# spell out the same contracted legs and output order using its index notation.
function join_mps(a, b)
    TK.@tensor c[i s; t j] := a[i x; s] * b[t; x j]
    return c
end
function join_four(a, b)
    TK.@tensor c[i j; k l] := a[i x; j y] * b[x k; y l]
    return c
end
function join_five(a, b)
    TK.@tensor c[i j s; t k l] := a[i x j; y s] * b[x t; y k l]
    return c
end
function tkproduct(p)
    p.layout == :mps && return join_mps
    p.layout == :four && return join_four
    p.layout == :five && return join_five
    return *
end
