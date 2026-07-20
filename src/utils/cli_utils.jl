include(joinpath(@__DIR__, "logger.jl"))

function parse_cli()
    pos = String[]
    overrides = Dict{String,String}()
    i = 1
    while i <= length(ARGS)
        arg = ARGS[i]
        if arg == "--quiet"
            set_verbosity!(0); i += 1; continue
        elseif arg == "--verbose"
            set_verbosity!(2); i += 1; continue
        elseif startswith(arg, "--")
            key = arg[3:end]
            if i + 1 <= length(ARGS) && !startswith(ARGS[i+1], "--")
                i += 1
                overrides[key] = ARGS[i]
            else
                overrides[key] = "true"
            end
        else
            push!(pos, arg)
        end
        i += 1
    end
    return (pos, overrides)
end

function _parse_val(val::AbstractString)
    if occursin(",", val) && all(c -> isdigit(c) || c in [',', ' ', '-', '.'], val)
        parts = split(val, ",")
        nums = tryparse.(Float64, strip.(parts))
        if all(!isnothing, nums)
            if all(n -> n == floor(n), nums)
                return Int.(round.(nums))
            end
            return Float64.(nums)
        end
    end
    v = tryparse(Int, val)
    v !== nothing && return v
    v = tryparse(Float64, val)
    v !== nothing && return v
    val == "true" && return true
    val == "false" && return false
    return val
end

function apply_overrides!(config, overrides::Dict{String,String})
    for (key, val_str) in overrides
        parts = split(key, ".")
        d = config
        for p in parts[1:end-1]
            if !haskey(d, p)
                d[p] = Dict{String,Any}()
            end
            d = d[p]
        end
        d[parts[end]] = _parse_val(val_str)
    end
end
