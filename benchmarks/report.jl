# Print Markdown using only Julia standard libraries.
using Statistics: median
using Printf: @sprintf

const libs = ("TNQSTensors", "ITensors", "TensorKit")
const codes = ("LT", "IT", "TK")
const names = Dict("matrix" => "Matrix", "MPS" => "MPS", "rank4" => "Rank 4",
    "rank5" => "Rank 5", "U1matrix" => "U(1) matrix", "U1rank4" => "U(1) rank 4")

function parse_results(path; operation = nothing)
    lines = readlines(path)
    header = split(popfirst!(lines), ',')
    if !isnothing(operation)
        popat!(header, 2) == "operation" || error("Expected factorization data")
    end
    header[1:7] == ["device","family","size","sectors","layout","library","relative_error"] ||
        error("Unexpected file format")
    rounds = length(header) - 7
    rounds in (15, 60) && header[8:end] == ["us_$r" for r in 1:rounds] ||
        error("Expected 15 or 60 samples per row")
    cases = Tuple{String, Int, Int, String}[]
    times = Dict{Tuple{eltype(cases), String, String}, Float64}()
    for line in lines
        cols = split(line, ',')
        if !isnothing(operation)
            popat!(cols, 2) == operation || continue
        end
        length(cols) == length(header) || error("Incomplete row")
        device, family, n, q, layout, lib, err = cols
        # Keep measurements taken before the rename readable without rewriting them.
        lib in ("FastSimpleTensors", "LabelledTensors") && (lib = "TNQSTensors")
        device in ("CPU","GPU") && lib in libs || error("Invalid device or library")
        0 <= parse(Float64, err) < 1e-11 || error("Failed correctness check")
        case = (String(family), parse(Int, n), parse(Int, q), String(layout))
        case in cases || push!(cases, case)
        k = (case, device, lib)
        haskey(times, k) && error("Duplicate row for $k")
        samples = parse.(Float64, cols[8:end])
        all(x -> isfinite(x) && x > 0, samples) || error("Invalid timing")
        times[k] = median(samples)
    end
    isempty(cases) && error("No matching results")
    devices = unique(k[2] for k in keys(times))
    sort!(devices)
    for c in cases, device in devices, lib in libs
        haskey(times, (c, device, lib)) || error("Missing $device $lib result for $c")
    end
    return (; cases, times, devices)
end

function label((family, n, q, layout))
    name = names[family]
    q > 1 && return "$name · $n · $q sectors"
    suffix = layout == "interleaved" ? " · interleaved" : ""
    return "$name · $n$suffix"
end

function cells(times)
    # Use the displayed precision to avoid highlighting one of two identical numbers.
    digits = [x < 100 ? (@sprintf "%.2f" x) : x < 1000 ? (@sprintf "%.1f" x) : (@sprintf "%.0f" x) for x in times]
    lo = minimum(parse.(Float64, digits))
    return [parse(Float64, s) == lo ? "**$s**" : s for s in digits]
end

function table(data, rows; title = "Contraction · size", describe = label)
    headings = ["$dev $name" for dev in data.devices for name in codes]
    println("| $title | ", join(headings, " | "), " |")
    println("| :--- |", repeat(" ---: |", length(headings)))
    for c in rows
        times = [cells([data.times[c, dev, lib] for lib in libs]) for dev in data.devices]
        println("| ", describe(c), " | ", join(vcat(times...), " | "), " |")
    end
end

# A fixed size per family, chosen independently of the timings.
function representative((family, n, q, layout))
    family == "U1matrix" && return q == 8
    return n == (family in ("matrix", "MPS") ? 256 : 16)
end

function factor_label((family, n, sectors, layout))
    family == "matrix" && return "Matrix · $n × $n"
    family == "MPS" && return "MPS · $(2n) × $n"
    family == "wide" && return "Wide · $n × $(2n)"
    family == "rank4" && return "Rank 4 · $(n^2) × $(n^2) · $layout"
    family == "U1matrix" && return "U(1) · $n × $n · $sectors sectors"
    error("Unrecognized factorization shape $family")
end

function report(path; summary = false)
    if startswith(readline(path), "device,operation,")
        for op in ("QR", "SVD", "TruncatedSVD")
            data = parse_results(path; operation = op)
            title = op == "TruncatedSVD" ? "Half-rank SVD" : op
            println("\n### $title\n")
            table(data, data.cases; title = "Input · matrix shape", describe = factor_label)
        end
        return
    end
    data = parse_results(path)
    if length(data.cases) == 9 && all(c -> c[3] > 1, data.cases)
        return table(data, data.cases)
    end
    length(data.cases) == 37 || error("Expected 37 contractions or the nine U(1) cases")
    summary && table(data, filter(representative, data.cases))
    for (title, select) in (
        ("Dense, grouped legs", c -> c[3] == 1 && c[4] == "grouped"),
        ("Dense, interleaved legs", c -> c[4] == "interleaved"),
        ("U(1) charge conservation", c -> c[3] > 1),
    )
        rows = filter(select, data.cases)
        if summary
            println("\n<details>\n<summary>$title ($(length(rows)) cases)</summary>\n")
        else
            println("\n### $title\n")
        end
        table(data, rows)
        summary && println("\n</details>")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    report(ARGS[1]; summary = "--summary" in ARGS)
end
