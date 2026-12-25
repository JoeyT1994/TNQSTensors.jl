# Same CLI, storage checks, library order and synchronization as run.jl.
include("run.jl")

function factor_cases()
    # Each input is a single tensor with row legs L and column legs K.
    cases = [
        Problem("matrix", n, (n,), (n,), (), :grouped, 1) for n in (32, 128, 512)
    ]
    return append!(cases, [
        Problem("MPS", 128, (128,2), (128,), (), :grouped, 1),
        Problem("wide", 128, (128,), (2,128), (), :grouped, 1),
        Problem("rank4", 16, (16,16), (16,16), (), :grouped, 1),
        Problem("rank4", 16, (16,16), (16,16), (), :four, 1),
        Problem("U1matrix", 512, (512,), (512,), (), :grouped, 4),
    ])
end

function factor_input(p, gpu)
    m, n = prod(p.left), prod(p.shared)
    A = randn(Xoshiro(1234 + p.size), ComplexF64, m, n)
    if p.sectors > 1
        A[fused_charges(p.left, p.sectors) .!= transpose(fused_charges(p.shared, p.sectors))] .= 0
    end
    a = reshape(A, p.left..., p.shared...)
    pa = first(permutations(p))
    b = permutedims(a, pa)
    function tensor(index, dag, wrap)
        l = map(n -> index(n, p.sectors), p.left)
        r = map(n -> dag(index(n, p.sectors)), p.shared)
        legs = (l..., r...)
        return wrap(b, map(i -> legs[i], pa)), l, r
    end
    x, xl, xr = tensor(ltindex, LT.dag, LT.from_array)
    y, yl, yr = tensor(itindex, IT.dag, (v, legs) -> IT.ITensor(v, legs...))
    l, r = map(ds -> reduce(⊗, map(n -> tkspace(n, p.sectors), ds)), (p.left, p.shared))
    z = TK.TensorMap(a, l, r)
    if p.layout != :grouped
        z = TK.permute(z, (pa[1:length(xl)], pa[length(xl)+1:end]))
    end
    if gpu
        x, y, z = map(t -> adapt(CUDA.CuArray, t), (x, y, z))
    end
    foreach(t -> check_storage(t, gpu), (x, y, z))
    # The half-rank reference uses a separate dense SVD, outside the timer.
    k = min(m, n) ÷ 2
    U, s, V = svd(A)
    truncated = U[:, 1:k] * Diagonal(s[1:k]) * V[:, 1:k]'
    return (; A, truncated, k, x, xl, xr, y, yl, yr, z)
end

# Include the permutation to the requested split for interleaved TensorMaps.
regroup(z, ::Val{:grouped}) = z
regroup(z, ::Val{:four}) = TK.permute(z, ((1, 3),(2, 4)))
function factorizations(input, layout, kind)
    (; k, x, xl, y, yl, yr, z) = input
    if kind == :QR
        return (() -> qr(x, xl), () -> IT.qr(y, yl, yr), () -> TK.qr_compact(regroup(z, layout)))
    elseif kind == :TruncatedSVD
        return (() -> svd(x, xl; maxdim=k), () -> IT.svd(y, yl; maxdim=k),
            () -> TK.svd_trunc(regroup(z, layout); trunc=TK.truncrank(k)))
    end
    return (() -> svd(x, xl), () -> IT.svd(y, yl), () -> TK.svd_compact(regroup(z, layout)))
end

# Validate the factors returned on the requested device, outside the timer.
function check_factors(fs, input, kind, gpu)
    (; A, xl, xr, yl, yr) = input
    unpack = (t -> LT.array(t, xl..., xr...), t -> IT.array(t, yl..., yr...), t -> convert(Array, t))
    return map(fs, unpack, libraries) do f, dense, name
        result = f()
        pieces = if kind == :QR
            q, r = result
            (q, r)
        else
            u, s, v = result
            (u, s, v)
        end
        for t in pieces
            data = t isa IT.ITensor ? IT.data(t) : t.data
            (gpu ? data isa CUDA.CuArray : data isa Array) || error("$name returned $(typeof(data))")
        end
        host = gpu ? map(t -> adapt(Array, t), pieces) : pieces
        recovered = reshape(dense(prod(host)), size(A))
        target = kind == :TruncatedSVD ? input.truncated : A
        err = norm(recovered - target) / norm(target)
        err < 1e-11 || error("$name $kind reconstruction error $err")
        err
    end
end

function run_factors(path)
    println("Julia $VERSION on $(first(Sys.cpu_info()).model), $(Threads.nthreads()) Julia threads, $(BLAS.get_num_threads()) BLAS threads")
    for lib in (LT, IT, TK)
        println(nameof(lib), " ", pkgversion(lib))
    end
    mode == "cpu" || println(CUDA.name(CUDA.device()), " CUDA.jl ", pkgversion(CUDA))
    println("Times in microseconds: ", join(libraries, ", "))
    devices = mode == "both" ? (false,true) : (mode == "gpu",)
    open(path,"w") do io
        println(io, "device,operation,family,size,sectors,layout,library,relative_error,",join(("us_$r" for r in 1:rounds), ','))
        for gpu in devices, p in factor_cases()
            u1_only && p.sectors == 1 && continue
            input = factor_input(p, gpu)
            for kind in (:QR, :SVD, :TruncatedSVD)
                fs = factorizations(input, Val(p.layout), kind)
                errors = check_factors(fs, input, kind, gpu)
                times = sample_operations(fs, gpu)
                device = gpu ? "GPU" : "CPU"
                layout = p.layout == :grouped ? "grouped" : "interleaved"
                for i in 1:3
                    println(io, join((device, kind, p.name, p.size, p.sectors, layout, libraries[i], errors[i], times[i, :]...),','))
                end
                flush(io)
                println("$device $kind $(p.name) $(p.size) $layout ", round.(median.(eachrow(times)); digits=2), " max error ", maximum(errors))
                flush(stdout)
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_factors(get(suite_args, 2, "factorizations.csv"))
end
