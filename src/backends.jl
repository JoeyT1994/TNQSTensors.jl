# Backend choice is independent of storage. Keep the default branch cheap and
# avoid loading either optional library until it is explicitly imported.
mutable struct BackendSetting
    @atomic name::Symbol
end
const DEFAULT_BACKEND = BackendSetting(:labelledtensors)
@static if VERSION >= v"1.11"
    const LOCAL_BACKEND = Base.ScopedValues.ScopedValue(:default)
    local_backend() = LOCAL_BACKEND[]
    scoped_backend(f, name) = Base.ScopedValues.with(f, LOCAL_BACKEND => name)
else
    const BACKEND_KEY = gensym(:tensor_backend)
    local_backend() = get(task_local_storage(), BACKEND_KEY, :default)
    scoped_backend(f, name) = task_local_storage(f, BACKEND_KEY, name)
end

"""Return the active tensor backend as `:labelledtensors`, `:itensors` or `:tensorkit`."""
function tensor_backend()
    local_name = local_backend()
    local_name === :default || return local_name
    return @atomic :monotonic DEFAULT_BACKEND.name
end

backend_name(m::Module) = backend_name(nameof(m))
function backend_name(name::Union{Symbol,AbstractString})
    key = lowercase(string(name))
    # Accept the old selector in saved simulation configurations.
    key in ("labelledtensors", "lt", "fst", "fastsimpletensors") && return :labelledtensors
    pkg = key == "itensors" ? :ITensors : key == "tensorkit" ? :TensorKit :
        throw(ArgumentError("Unknown backend `$name`. Choose :labelledtensors, :itensors or :tensorkit."))
    ext = Symbol("LabelledTensors", pkg, "Ext")
    isnothing(Base.get_extension(parentmodule(@__MODULE__), ext)) &&
        throw(ArgumentError("Run `import $pkg` before selecting this backend. Add $pkg to your project first if needed."))
    return Symbol(key)
end

"""
    set_tensor_backend!(name)

Select the default backend for labelled products, SVD and QR in this Julia
session. Import the optional package before selecting it. Existing tensors
retain their storage and can be used immediately.
"""
function set_tensor_backend!(name)
    selected = backend_name(name)
    @atomic :monotonic DEFAULT_BACKEND.name = selected
    return selected
end

"""
    with_tensor_backend(f, name)

Run `f()` with a temporary backend, restoring the enclosing selection even on
error. Use `with_tensor_backend(:tensorkit) do ... end`. The choice is scoped
to the current task and, on Julia 1.11 and later, inherited by child tasks.
"""
with_tensor_backend(f::Function, name) = scoped_backend(f, backend_name(name))

# Extension hooks. No fallback to native contractions for a selected backend.
function backend_contract end
function backend_matmul end
function backend_svd end
function backend_qr end
