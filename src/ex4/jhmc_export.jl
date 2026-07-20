using HDF5, JLD2

s(i, d) = length(Base.ARGS) >= i ? Base.ARGS[i] : d
h5_file = s(1, "data/jhmc.h5")
jld2_file = s(2, "data/jhmc.jld2")
select_mode = s(3, "last")  # "all" or "last"

h5open(h5_file, "r") do h5
    ks_names = filter(k -> startswith(k, "k"), keys(h5))
    ks = sort(parse.(Int, [k[2:end] for k in ks_names]))

    trace_vec = Vector{Matrix{Float64}}(undef, length(ks))
    accept_vec = zeros(length(ks))
    wall_time_vec = zeros(length(ks))
    for (idx, k) in enumerate(ks)
        grp = h5["/k$k"]
        samples = read(grp["samples"])
        meta = read(grp["metadata"])

        if select_mode == "last" && length(meta) > 0
            last_row = meta[end]
            start_idx = last_row[:cumulative_n] - last_row[:n_main]
            samples = samples[:, start_idx+1:last_row[:cumulative_n]]
        end

        trace_vec[idx] = samples
        if length(meta) > 0
            last = meta[end]
            accept_vec[idx] = last[:accept_mean]
            if haskey(last, :wall_time)
                wall_time_vec[idx] = last[:wall_time]
            else
                wall_time_vec[idx] = NaN
            end
        else
            accept_vec[idx] = NaN
            wall_time_vec[idx] = NaN
        end
    end

    ks_julia = [k + 1 for k in ks]
    niter = size(trace_vec[1], 2)

    jldsave(jld2_file;
        trace_seq=trace_vec, ks=ks_julia, niter=niter,
        accept=accept_vec, wall_time=wall_time_vec)
    println("Exported $(length(ks)) k values, niter=$niter -> $jld2_file")
end
