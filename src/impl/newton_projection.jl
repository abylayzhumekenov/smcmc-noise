mutable struct ProjectWorkspace{F,G}
    constr!::F
    jacobian!::G
    y::Vector{Float64}
    buf::Vector{Float64}
    out::Vector{Float64}
    a::Vector{Float64}
    da::Vector{Float64}
    J_buf::Matrix{Float64}
    M::Matrix{Float64}
    maxiters::Int
    tol::Float64
end

function ProjectWorkspace(constr!, jacobian!, n, c; maxiters=50, tol=1e-12)
    J_buf = Matrix{Float64}(undef, c, n)
    M = Matrix{Float64}(undef, c, c)
    ProjectWorkspace(constr!, jacobian!, zeros(c), zeros(n), zeros(c), zeros(c), zeros(c), J_buf, M, maxiters, tol)
end

function newton_retract!(pw::ProjectWorkspace, x_buf, v, J_fixed)
    fill!(pw.a, 0.0)
    @inbounds for iter in 1:pw.maxiters
        mul!(pw.buf, J_fixed', pw.a)
        @. pw.buf = x_buf + v + pw.buf
        pw.constr!(pw.out, pw.buf, pw.y)
        if norm(pw.out, Inf) < pw.tol
            return pw.a, true
        end
        pw.jacobian!(pw.J_buf, pw.buf)
        mul!(pw.M, pw.J_buf, J_fixed')
        F = lu!(pw.M)
        copyto!(pw.da, pw.out)
        ldiv!(pw.da, F, pw.da)
        @. pw.a -= pw.da
    end
    return pw.a, false
end

function project_onto_manifold!(x, constr!, jacobian_constr!, y; maxiters=50, tol=1e-12)
    n = length(x)
    c = length(y)
    J = zeros(c, n)
    G = zeros(c, c)
    out = zeros(c)
    da = zeros(c)
    @inbounds for iter in 1:maxiters
        jacobian_constr!(J, x)
        constr!(out, x, y)
        nrm = norm(out, Inf)
        if nrm < tol
            return true
        end
        mul!(G, J, J')
        C = cholesky!(Symmetric(G, :L); check=false)
        if !issuccess(C)
            return false
        end
        copyto!(da, out)
        ldiv!(da, C, da)
        mul!(x, J', da, -1.0, 1.0)
    end
    constr!(out, x, y)
    return norm(out, Inf) < tol
end
