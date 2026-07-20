function compute_ess_geyer(samples)
    ac = autocor(samples)
    n = length(samples)
    cutoff = findfirst(x -> x < 0, ac[2:end])
    if !isnothing(cutoff)
        ac = ac[1:cutoff+1]
    end
    ess_value = n / (1 + 2 * sum(ac[2:end]))
    return ess_value
end
