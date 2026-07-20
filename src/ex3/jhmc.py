import os, sys, signal, time, gc, argparse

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

# ── FHN model ──────────────────────────────────────────────
dim_x = 2
dim_w = 1
dim_z = 4

def drift_func(x, z):
    σ, ε, γ, β = z
    return snp.array([(x[0] - x[0]**3 - x[1]) / ε, γ * x[0] - x[1] + β])

def diff_coeff(x, z):
    σ, ε, γ, β = z
    return snp.array([[0], [σ]])

use_euler_maruyama = False

if use_euler_maruyama:
    def forward_func_raw(z, x, v, δ):
        return x + δ * drift_func(x, z) + δ**0.5 * diff_coeff(x, z) @ v
    dim_v = dim_w
else:
    def forward_func_raw(z, x, v, δ):
        a = drift_func(x, z)
        da_dx = diffops.jacobian(drift_func)(x, z)
        B = diff_coeff(x, z)
        dim_noise = B.shape[1]
        d2a_dx2_BB = 0.0
        v_1, v_2 = v[:dim_noise], v[dim_noise:]
        return (
            x + δ * a + (δ**2 / 2) * da_dx @ a + (δ**2 / 4) * d2a_dx2_BB +
            δ**0.5 * B @ v_1 + (δ**1.5 / 2) * da_dx @ B @ (v_1 + v_2 / snp.sqrt(3)))
    dim_v = 2 * dim_w

# Compile symbolic forward function to JAX-compatible function
forward_func = symnum.numpify_func(
    forward_func_raw, (dim_z,), (dim_x,), (dim_v,), None, numpy_module=jnp
)

# ── Load data from Julia ───────────────────────────────
data_file = os.path.join(os.path.dirname(__file__), "data/data.jld2")
with h5py.File(data_file, "r") as f:
    x_seq_ref = onp.array(f["x_true"])    # (t, n)
    y_seq_ref = onp.array(f["y_obs"])      # (t, d_y)
    x0 = onp.array(f["x0"])                # (n,)

t = x_seq_ref.shape[0]  # number of observations
n = dim_x

# ── Model parameters ──────────────────────────────────
obs_interval = 0.05
num_steps_per_obs = 1
num_steps = t * num_steps_per_obs
dim_q = dim_z + dim_x + t * num_steps_per_obs * dim_v
δ = obs_interval / num_steps_per_obs

def generate_z(u):
    # Fixed parameters matching Julia's model_inplace.jl
    return jnp.array([0.5, 0.2, 1.5, 0.5])

def generate_x_0(z, v_0):
    return jnp.array([0.0, 0.0])

def obs_func(x_seq):
    # FHN: observe only the first component (x[0])
    return x_seq[num_steps_per_obs - 1 :: num_steps_per_obs, :1]

# ── k values (Python 0-indexed, match Julia 1-indexed) ─
KS_DEFAULT = [0, 1, 2, 3, 4, 9, 19, 29, 39, 49, 59, 69, 79, 89, 99]

# ── HDF5 helpers ───────────────────────────────────────
META_DTYPE = onp.dtype([
    ('run_id', 'i8'), ('n_warm_up', 'i8'), ('n_main', 'i8'),
    ('cumulative_n', 'i8'), ('accept_mean', 'f8'), ('n_step_mean', 'f8'),
    ('wall_time', 'f8'), ('converged', 'b'), ('seed', 'i8'), ('timestamp', 'f8')])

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

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError()

def archive_append_run(f, k, samples, warmup, main, accept_mean, n_step_mean, wall_time, converged):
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
              accept_mean, n_step_mean, wall_time, converged, 20250528, time.time())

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
def run_k(k, n_warm_up, n_main, display_progress=True, init_step_size=None):
    dim_q_k = dim_z + dim_x + (k + 1) * num_steps_per_obs * dim_v

    system = mici_extensions.ConditionedDiffusionConstrainedSystem(
        obs_interval, num_steps_per_obs, k + 1, y_seq_ref[:k+1],
        dim_z, dim_x, dim_v, forward_func, generate_x_0,
        generate_z, obs_func, use_gaussian_splitting=True)

    max_iters = 50
    constraint_tol = 1e-9
    position_tol = 1e-8
    integrator = mici.integrators.ConstrainedLeapfrogIntegrator(
        system,
        projection_solver=mici_extensions.jitted_solve_projection_onto_manifold_newton,
        reverse_check_tol=2 * position_tol,
        projection_solver_kwargs=dict(
            constraint_tol=constraint_tol, position_tol=position_tol, max_iters=max_iters))

    if init_step_size is not None:
        integrator.step_size = init_step_size

    sampler = mici.samplers.MarkovChainMonteCarloMethod(
        onp.random.default_rng(20250528),
        transitions={
            "momentum": mici.transitions.IndependentMomentumTransition(system),
            "integration": mici.transitions.MultinomialDynamicIntegrationTransition(
                system, integrator),
            "switch_partition": mici_extensions.SwitchPartitionTransition(system)})

    def gen_init(rng):
        # Original initialization: random noise + set observed component to data
        x_init = rng.standard_normal((k + 1, dim_x))
        x_init[:, 0] = onp.asarray(y_seq_ref[:k+1, 0])  # constrain x[0] = observation
        return x_init

    init_states = [
        mici_extensions.find_initial_state_by_linear_interpolation(
            system, onp.random.default_rng(20250528), gen_init) for _ in range(1)]

    def trace_func(state):
        q = state.pos
        u, v_0, v_seq = onp.split(q, (dim_z, dim_z + dim_x,))
        v_seq = v_seq.reshape((-1, dim_v))
        z = generate_z(u)
        x_0 = generate_x_0(z, v_0)
        return {"x_0": x_0, "v_seq": v_seq}

    result = sampler.sample_chains(
        n_warm_up, n_main, init_states, trace_funcs=[trace_func],
        adapters={
            "integration": [
                mici.adapters.DualAveragingStepSizeAdapter(
                    log_step_size_reg_coefficient=0.1)]},        monitor_stats={
            "integration": (
                "accept_stat", "convergence_error", "non_reversible_step", "n_step")},
        display_progress=display_progress)

    if hasattr(result, 'statistics'):
        stats = result.statistics
        traces = result.traces
    else:
        final_states, traces, stats = result  # fallback for tuple unpacking

    accept_mean = float(onp.mean(stats['integration']['accept_stat']))
    n_step_mean = float(onp.mean(stats['integration']['n_step']))
    step_size = getattr(integrator, 'step_size', 0.1)

    if n_main == 0:
        return onp.empty((0, dim_x)), accept_mean, n_step_mean, step_size, None

    def compute_x(vv):
        xx, _, _, _ = generate_path(
            jnp.concatenate([onp.ones(dim_z), onp.zeros(dim_x), vv.flatten()]))
        return xx[-1]

    vv_seq = jnp.array(traces['v_seq'][0])
    samples = jax.vmap(compute_x)(vv_seq)

    return onp.asarray(samples), accept_mean, n_step_mean, step_size, result

# Generate full path from noise vector (for trace transformation)
def generate_path(q):
    u, v_0, v_r = jnp.split(q, [dim_z, dim_z + dim_x])
    z = generate_z(u)
    x_0 = generate_x_0(z, v_0)
    v_seq = v_r.reshape((-1, dim_v))
    def step_func(x_cur, v):
        x_n = forward_func(z, x_cur, v, δ)
        return x_n, x_n
    _, x_seq = lax.scan(step_func, x_0, v_seq)
    return x_seq, None, None, None

# ── CLI ──────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--mode', default='full',
    choices=['full', 'skip', 'overwrite-ks', 'append-ks', 'last-run', 'prune'])
parser.add_argument('--k', default=','.join(str(k) for k in KS_DEFAULT))
parser.add_argument('--warmup', type=int, default=200)
parser.add_argument('--main', type=int, default=500)
parser.add_argument('--archive', default='data/jhmc.h5')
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

# ── Two-phase main loop ──
signal.signal(signal.SIGALRM, timeout_handler)
per_k_timeout = 300 if 'timeout' in dir() else 300

for k in ks:
    if args.mode == 'skip' and archive_has_k(f, k):
        print(f"\nk={k}: already exists, skipping")
        continue

    start_t = time.time()
    dim_q_k = dim_z + dim_x + (k + 1) * num_steps_per_obs * dim_v
    print(f"\n--- k={k}, dim_q={dim_q_k}, {n_warm_up}+{n_main} iters ---")

    # ── PHASE 1: warmup only ──
    signal.alarm(per_k_timeout)
    try:
        _, warmup_acc, _, step_size, _ = run_k(k, n_warm_up, 0, display_progress=display)
        signal.alarm(0)
    except TimeoutError:
        print(f"  k={k}: warmup TIMEOUT >{per_k_timeout}s, skipping")
        continue
    except Exception as e:
        print(f"  k={k}: warmup FAILED — {e}")
        continue

    # Check warmup health
    if warmup_acc > 0.95 or warmup_acc < 0.05:
        print(f"  k={k}: warmup accept={warmup_acc:.3f} — pathological, skipping")
        continue

    # ── PHASE 2: main sampling ──
    signal.alarm(per_k_timeout)
    try:
        samples, main_acc, n_step, _, _ = run_k(
            k, 0, n_main, display_progress=display, init_step_size=step_size)
        signal.alarm(0)
    except TimeoutError:
        print(f"  k={k}: main TIMEOUT >{per_k_timeout}s, skipping")
        continue
    except Exception as e:
        print(f"  k={k}: main FAILED — {e}")
        continue

    wall_time = time.time() - start_t

    if not archive_has_k(f, k):
        archive_create_k(f, k)
    if args.mode == 'overwrite-ks' and archive_has_k(f, k):
        del f[f'/k{k}']
        archive_create_k(f, k)

    archive_append_run(f, k, samples, n_warm_up, n_main,
                       main_acc, n_step, wall_time, converged=True)
    print(f"  k={k}: accept={main_acc:.3f} n_step={n_step:.1f} wall={wall_time:.1f}s")

    gc.collect()

f.close()
print(f"\nArchive saved to {archive_file}")
