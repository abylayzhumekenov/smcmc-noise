import os, sys, signal, time, gc, argparse
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
signal.alarm(36000)

import mici
import sde.mici_extensions as mici_extensions
import symnum
import symnum.diffops.symbolic as diffops
import symnum.numpy as snp
import numpy as onp
import jax
from jax import lax, config, numpy as jnp
import h5py

config.update('jax_enable_x64', True)
config.update('jax_platform_name', 'cpu')

# ── KS model ──────────────────────────────────────────
# Parameters from Julia model_inplace.jl / original Python script
n = 100
t = 100
Δx = 10 * onp.pi / n
Δt = Δx**2 / 2.0
γ = 0.01

# Build matrices
D0 = jnp.identity(n)
D1 = ( +1 * jnp.diag(jnp.ones(1  ), k=1-n) -1 * jnp.diag(jnp.ones(n-1), k=-1 )
       +1 * jnp.diag(jnp.ones(n-1), k=1  ) -1 * jnp.diag(jnp.ones(1  ), k=n-1))
D2 = ( +1 * jnp.diag(jnp.ones(1  ), k=1-n) +1 * jnp.diag(jnp.ones(n-1), k=-1 )
       -2 * jnp.diag(jnp.ones(n  ), k=0  ) +1 * jnp.diag(jnp.ones(n-1), k=1  )
       +1 * jnp.diag(jnp.ones(1  ), k=n-1))
D4 = ( -4 * jnp.diag(jnp.ones(1  ), k=1-n) +1 * jnp.diag(jnp.ones(2  ), k=2-n)
       +1 * jnp.diag(jnp.ones(n-2), k=-2 ) -4 * jnp.diag(jnp.ones(n-1), k=-1 )
       +6 * jnp.diag(jnp.ones(n  ), k=0  ) -4 * jnp.diag(jnp.ones(n-1), k=1  )
       +1 * jnp.diag(jnp.ones(n-2), k=2  ) +1 * jnp.diag(jnp.ones(2  ), k=n-2)
       -4 * jnp.diag(jnp.ones(1  ), k=n-1))

L = D0
A = (1+γ)*D0 + Δt/Δx**2*D2 + Δt/Δx**4*D4
B_mat = (Δt/(4*Δx)) * D1
Ainv = jnp.linalg.inv(A)

# Matern(1/2) covariance Cholesky (matches Julia model_inplace.jl — Euclidean distance, NOT periodic)
matern_range = 10.0
matern_sigma2 = 4.0
s_grid = jnp.arange(n) * Δx  # spatial positions on [0, S)
i, j = jnp.meshgrid(jnp.arange(n), jnp.arange(n), indexing='ij')
d_mat = jnp.abs(s_grid[i] - s_grid[j])  # Euclidean distance on [0, S), NOT periodic
matern_cov = matern_sigma2 * jnp.exp(-d_mat / matern_range)
L_matern = jnp.linalg.cholesky(matern_cov)  # lower triangular
C = jnp.sqrt(Δt) * L_matern
Cinv = jnp.linalg.inv(C)

dim_z = 0  # no scalar parameters
dim_x = n
dim_v = n

# Forward step: x_{i+1} = A^{-1}(x_i - x_i * (B @ x_i) + C @ w_i)
def forward_func(z, x, v, δ):
    return Ainv @ (x - x * (B_mat @ x) + C @ v)

def generate_z(u):
    return (A, B_mat, C, Ainv, Cinv)  # fixed matrices

def generate_x_0(z, v_0):
    x0 = 1.5 * onp.cos(onp.linspace(2*onp.pi/n, 2*onp.pi, n))
    return jnp.array(x0)

def obs_func(x_seq):
    return x_seq[..., ::10]  # subsample every 10th component

obs_interval = Δt * t
num_steps_per_obs = 1
num_steps = t * num_steps_per_obs
dim_q = dim_z + dim_x + t * num_steps_per_obs * dim_v
δ = obs_interval / num_steps_per_obs

# ── Load data from Julia ───────────────────────────────
data_file = os.path.join(os.path.dirname(__file__), "data/data.jld2")
with h5py.File(data_file, "r") as f:
    x_seq_ref = onp.array(f["x_true"])    # (t, n)
    y_seq_ref = onp.array(f["y_obs"])      # (t, d_y)
    x0 = onp.array(f["x0"])                # (n,)

t = x_seq_ref.shape[0]
δ = obs_interval / num_steps_per_obs

# ── k values (Python 0-indexed, match Julia 1-indexed) ─
KS_DEFAULT = [0, 19, 39, 59, 79, 99]

# ── HDF5 helpers ───────────────────────────────────────
META_DTYPE = onp.dtype([
    ('run_id', 'i8'), ('n_warm_up', 'i8'), ('n_main', 'i8'),
    ('cumulative_n', 'i8'), ('accept_mean', 'f8'), ('n_step_mean', 'f8'),
    ('converged', 'b'), ('seed', 'i8'), ('timestamp', 'f8')])

def archive_init(filename):
    f = h5py.File(filename, 'a')
    if '/model' not in f:
        grp = f.create_group('/model')
        for k, v in [('n', dim_x), ('dim_z', dim_z), ('dim_v', dim_v),
                      ('num_obs', t), ('num_steps_per_obs', num_steps_per_obs)]:
            grp.attrs[str(k)] = v
    return f

def archive_has_k(f, k):
    return f'/k{k}' in f

def archive_create_k(f, k):
    grp = f.create_group(f'/k{k}')
    grp.create_dataset('samples', (0, dim_x), maxshape=(None, dim_x), dtype='f8')
    grp.create_dataset('metadata', (0,), maxshape=(None,), dtype=META_DTYPE)
    return grp

def archive_append_run(f, k, samples, warmup, main, accept_mean, n_step_mean, converged):
    grp = f[f'/k{k}']
    run_id = len(grp['metadata'])
    run_grp = grp.create_group(f'run_{run_id}')
    run_grp.create_dataset('samples', data=samples)
    ds = grp['samples']
    n_prev = ds.shape[0]
    ds.resize(n_prev + samples.shape[0], axis=0)
    ds[n_prev:, :] = samples
    md = grp['metadata']
    md.resize(md.shape[0] + 1, axis=0)
    md[-1] = (run_id, warmup, main, n_prev + samples.shape[0],
              accept_mean, n_step_mean, converged, 20250528, time.time())

def archive_prune_to_last(f, k):
    grp = f[f'/k{k}']
    md = grp['metadata'][:]
    if len(md) == 0:
        return
    last = md[-1]
    start = last['cumulative_n'] - last['n_main']
    samples_full = grp['samples'][:]
    grp['samples'].resize((last['n_main'], dim_x))
    grp['samples'][:] = samples_full[start:last['cumulative_n'], :]
    for i in range(len(md) - 1):
        if f'run_{i}' in grp:
            del grp[f'run_{i}']
    del grp['metadata']
    grp.create_dataset('metadata', (1,), maxshape=(None,), dtype=META_DTYPE)
    grp['metadata'][0] = last

# ── NUTS runner ────────────────────────────────────────
def run_k(k, n_warm_up, n_main, display_progress=True):
    dim_q_k = dim_z + dim_x + (k + 1) * num_steps_per_obs * dim_v

    system = mici_extensions.ConditionedDiffusionConstrainedSystem(
        obs_interval, num_steps_per_obs, k + 1, y_seq_ref[:k+1],
        dim_z, dim_x, dim_v, forward_func, generate_x_0,
        generate_z, obs_func, use_gaussian_splitting=False)

    max_iters = 50
    constraint_tol = 1e-9
    position_tol = 1e-8
    integrator = mici.integrators.ConstrainedLeapfrogIntegrator(
        system,
        projection_solver=mici_extensions.jitted_solve_projection_onto_manifold_newton,
        reverse_check_tol=2 * position_tol,
        projection_solver_kwargs=dict(
            constraint_tol=constraint_tol, position_tol=position_tol, max_iters=max_iters))

    sampler = mici.samplers.MarkovChainMonteCarloMethod(
        onp.random.default_rng(20250528),
        transitions={
            "momentum": mici.transitions.IndependentMomentumTransition(system),
            "integration": mici.transitions.MultinomialDynamicIntegrationTransition(
                system, integrator),
            "switch_partition": mici_extensions.SwitchPartitionTransition(system)})

    def gen_init(rng):
        # Initialize from true trajectory
        x_init = onp.array(x_seq_ref[:k+1])
        return x_init

    init_states = [
        mici_extensions.find_initial_state_by_linear_interpolation(
            system, onp.random.default_rng(20250528), gen_init) for _ in range(1)]

    def trace_func(state):
        q = state.pos
        v_0, v_seq = onp.split(q, [dim_x])
        v_seq = v_seq.reshape((-1, dim_v))
        x_0 = generate_x_0(None, v_0)
        return {"x_0": x_0, "v_seq": v_seq}

    result = sampler.sample_chains(
        n_warm_up, n_main, init_states, trace_funcs=[trace_func],
        adapters={
            "integration": [
                mici.adapters.DualAveragingStepSizeAdapter(
                    log_step_size_reg_coefficient=0.1)]},
        monitor_stats={
            "integration": (
                "accept_stat", "convergence_error", "non_reversible_step", "n_step")},
        display_progress=display_progress)

    if hasattr(result, 'statistics'):
        stats = result.statistics
        traces = result.traces
    else:
        final_states, traces, stats = result

    accept_mean = float(onp.mean(stats['integration']['accept_stat']))
    n_step_mean = float(onp.mean(stats['integration']['n_step']))

    x_0_trace = jnp.array(traces['x_0'][0])    # (n_main, dim_x)
    vv_seq = jnp.array(traces['v_seq'][0])      # (n_main, k+1, dim_v)
    def reconstruct(x_0, v_seq):
        def step(x, v):
            x_new = forward_func(None, x, v, δ)
            return x_new, x_new
        _, x_seq = lax.scan(step, x_0, v_seq)
        return x_seq
    samples_latent = jax.vmap(reconstruct)(x_0_trace, vv_seq)  # (n_main, k+1, dim_x)
    samples = onp.array(samples_latent[:, -1, :])               # last time step

    return samples, accept_mean, n_step_mean

# ── CLI ──────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--mode', default='full',
    choices=['full', 'skip', 'overwrite-ks', 'append-ks', 'last-run', 'prune'])
parser.add_argument('--k', default=','.join(str(k) for k in KS_DEFAULT))
parser.add_argument('--warmup', type=int, default=100)
parser.add_argument('--main', type=int, default=250)
parser.add_argument('--archive', default=os.path.join(SCRIPT_DIR, "data/jhmc.h5"))
parser.add_argument('--no-display', action='store_true')
args = parser.parse_args()

ks = [int(k) for k in args.k.split(',') if k.strip()]
n_warm_up = args.warmup
n_main = args.main
archive_file = args.archive
display = not args.no_display

print(f"mode={args.mode} ks={ks} warmup={n_warm_up} main={n_main} archive={archive_file}")
print(f"n={dim_x} t={t} dim_v={dim_v}")

# ── Archive setup ──
f = archive_init(archive_file)

if args.mode == 'full':
    f.close()
    if os.path.exists(archive_file):
        os.remove(archive_file)
    f = archive_init(archive_file)
elif args.mode == 'prune':
    for k in ks:
        if archive_has_k(f, k):
            archive_prune_to_last(f, k)
            print(f"  k={k}: pruned to last run")
    f.close()
    sys.exit(0)
elif args.mode == 'last-run':
    for k in ks:
        if archive_has_k(f, k):
            archive_prune_to_last(f, k)
            print(f"  k={k}: pruned to last run")

# ── Main loop ──
for k in ks:
    should_run = True
    if args.mode == 'skip' and archive_has_k(f, k):
        print(f"\nk={k}: already exists, skipping")
        should_run = False
    if not should_run:
        continue
    try:
        dim_q_k = dim_z + dim_x + (k + 1) * num_steps_per_obs * dim_v
        print(f"\n--- k={k}, dim_q={dim_q_k}, {n_warm_up}+{n_main} iters ---")
        samples, accept_mean, n_step_mean = run_k(k, n_warm_up, n_main, display_progress=display)
        if not archive_has_k(f, k):
            archive_create_k(f, k)
        if args.mode == 'overwrite-ks' and archive_has_k(f, k):
            del f[f'/k{k}']
            archive_create_k(f, k)
        archive_append_run(f, k, samples, n_warm_up, n_main, accept_mean, n_step_mean, converged=True)
        print(f"  k={k}: accept_mean={accept_mean:.3f} n_step_mean={n_step_mean:.1f}")
    except Exception as e:
        print(f"  k={k}: FAILED — {e}")
        import traceback
        traceback.print_exc()
    gc.collect()

f.close()
print(f"\nArchive saved to {archive_file}")
