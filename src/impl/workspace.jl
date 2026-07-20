using LinearAlgebra, Random

include("newton_projection.jl")

mutable struct ProposeWorkspace
    n::Int
    c::Int
    jacobian_fn::Function
    J::Matrix{Float64}
    J_prev::Matrix{Float64}
    G::Matrix{Float64}
    L::Cholesky{Float64,Matrix{Float64}}
    z::Vector{Float64}
    v::Vector{Float64}
    v_rev::Vector{Float64}
    tmp_n::Vector{Float64}
    tmp_c::Vector{Float64}
    proj::ProjectWorkspace
    linear::Bool
    linear_checked::Bool
    rev_tol::Float64
end

function ProposeWorkspace(n, c, constr!, jacobian_constr!;
    rev_tol=1e-8, newton_maxiters=50, newton_tol=1e-12)

    J = Matrix{Float64}(undef, c, n)
    J_prev = Matrix{Float64}(undef, c, n)
    G = Matrix{Float64}(I, c, c)
    L = cholesky!(Symmetric(G, :L))
    z = Vector{Float64}(undef, n)
    v = Vector{Float64}(undef, n)
    v_rev = Vector{Float64}(undef, n)
    tmp_n = Vector{Float64}(undef, n)
    tmp_c = Vector{Float64}(undef, c)
    proj = ProjectWorkspace(constr!, jacobian_constr!, n, c; maxiters=newton_maxiters, tol=newton_tol)
    return ProposeWorkspace(
        n, c, jacobian_constr!, J, J_prev, G, L, z, v, v_rev, tmp_n, tmp_c, proj,
        false, false, rev_tol)
end

function _same_jacobian(J1, J2; tol=1e-12)
    size(J1) == size(J2) || return false
    @inbounds for i in eachindex(J1)
        if abs(J1[i] - J2[i]) > tol
            return false
        end
    end
    return true
end

function linear_constraint!(ws::ProposeWorkspace, x)
    ws.linear_checked && return ws.linear

    ws.jacobian_fn(ws.J, x)
    copyto!(ws.J_prev, ws.J)

    randn!(ws.z)
    @. ws.tmp_n = x + 1e-3 * ws.z
    ws.jacobian_fn(ws.J, ws.tmp_n)

    ws.linear = _same_jacobian(ws.J, ws.J_prev)
    if ws.linear
        mul!(ws.G, ws.J, ws.J')
        C = cholesky!(Symmetric(ws.G, :L); check=false)
        if issuccess(C)
            ws.L = C
        else
            ws.linear = false
        end
    end
    ws.linear_checked = true
    return ws.linear
end

function propose_manifold!(y_buf, x_buf, stepsize, ws::ProposeWorkspace)
    randn!(ws.z)
    if ws.linear
        return _propose_linear!(y_buf, x_buf, stepsize, ws)
    else
        return _propose_nonlinear!(y_buf, x_buf, stepsize, ws)
    end
end

function _propose_linear!(y_buf, x_buf, stepsize, ws)
    mul!(ws.tmp_c, ws.J, ws.z)
    ldiv!(ws.tmp_c, ws.L, ws.tmp_c)
    mul!(ws.v, ws.J', ws.tmp_c)
    @. ws.v = stepsize * (ws.z - ws.v)

    mul!(ws.tmp_c, ws.J, ws.v)
    ldiv!(ws.tmp_c, ws.L, ws.tmp_c)
    @. ws.tmp_c = -ws.tmp_c
    mul!(y_buf, ws.J', ws.tmp_c)
    @. y_buf = x_buf + ws.v + y_buf

    @. ws.v_rev = x_buf - y_buf
    mul!(ws.tmp_c, ws.J, ws.v_rev)
    ldiv!(ws.tmp_c, ws.L, ws.tmp_c)
    mul!(ws.tmp_n, ws.J', ws.tmp_c)
    @. ws.v_rev = ws.v_rev - ws.tmp_n

    @. ws.tmp_n = y_buf + ws.v_rev
    err = zero(Float64)
    @inbounds for i in 1:ws.n
        d = ws.tmp_n[i] - x_buf[i]
        err += d * d
    end
    if sqrt(err) > ws.rev_tol
        return (false, 0.0, 0.0)
    end

    logdet_x = logdet(ws.L)
    log_g_ratio = -0.5 * (logdet_x - logdet_x)

    norm_v = zero(Float64)
    norm_v_rev = zero(Float64)
    @inbounds for i in 1:ws.n
        norm_v += ws.v[i] * ws.v[i]
        norm_v_rev += ws.v_rev[i] * ws.v_rev[i]
    end
    log_q_ratio = 0.5 * (norm_v - norm_v_rev) / stepsize^2

    return (true, 0.0, log_q_ratio)
end

function _propose_nonlinear!(y_buf, x_buf, stepsize, ws)
    ws.jacobian_fn(ws.J, x_buf)
    mul!(ws.G, ws.J, ws.J')
    C = cholesky!(Symmetric(ws.G, :L); check=false)
    if !issuccess(C)
        return (false, 0.0, 0.0)
    end
    logdet_x = logdet(C)

    mul!(ws.tmp_c, ws.J, ws.z)
    ldiv!(ws.tmp_c, C, ws.tmp_c)
    mul!(ws.v, ws.J', ws.tmp_c)
    @. ws.v = stepsize * (ws.z - ws.v)

    a, success = newton_retract!(ws.proj, x_buf, ws.v, ws.J)
    if !success
        return (false, 0.0, 0.0)
    end

    mul!(y_buf, ws.J', a)
    @. y_buf = x_buf + ws.v + y_buf

    ws.jacobian_fn(ws.J, y_buf)
    mul!(ws.G, ws.J, ws.J')
    C_y = cholesky!(Symmetric(ws.G, :L); check=false)
    if !issuccess(C_y)
        return (false, 0.0, 0.0)
    end
    logdet_y = logdet(C_y)

    @. ws.v_rev = x_buf - y_buf
    mul!(ws.tmp_c, ws.J, ws.v_rev)
    ldiv!(ws.tmp_c, C_y, ws.tmp_c)
    mul!(ws.tmp_n, ws.J', ws.tmp_c)
    @. ws.v_rev = ws.v_rev - ws.tmp_n

    a_rev, success = newton_retract!(ws.proj, y_buf, ws.v_rev, ws.J)
    if !success
        return (false, 0.0, 0.0)
    end

    mul!(ws.tmp_n, ws.J', a_rev)
    @. ws.tmp_n = y_buf + ws.v_rev + ws.tmp_n
    err = zero(Float64)
    @inbounds for i in 1:ws.n
        d = ws.tmp_n[i] - x_buf[i]
        err += d * d
    end
    if sqrt(err) > ws.rev_tol
        return (false, 0.0, 0.0)
    end

    log_g_ratio = -0.5 * (logdet_y - logdet_x)
    norm_v = zero(Float64)
    norm_v_rev = zero(Float64)
    @inbounds for i in 1:ws.n
        norm_v += ws.v[i] * ws.v[i]
        norm_v_rev += ws.v_rev[i] * ws.v_rev[i]
    end
    log_q_ratio = 0.5 * (norm_v - norm_v_rev) / stepsize^2

    return (true, log_g_ratio, log_q_ratio)
end
