"""
recompute_ch5_unified.py
==============================================================================
Vectorized, unified, fair 40-trial random-initial-condition evaluation for Chapter 5.
All metrics strictly use Instantaneous Idleness I_c(t) and Overlap Rate [%].
"""

import json
import os
import time
import numpy as np
from scipy import stats

from chua_hierarchical_rotation_sim import (
    chua_deriv,
    build_stages_for_grid,
    assign_robot_polarities,
)


def chua_deriv_nd(S, alpha=15.6, beta=28.0, m0=-1.143, m1=-0.714):
    """Vectorized Chua derivative for arbitrary leading dims (..., 3)."""
    x = S[..., 0]
    y = S[..., 1]
    z = S[..., 2]
    g = m1 * x + 0.5 * (m0 - m1) * (np.abs(x + 1.0) - np.abs(x - 1.0))
    out = np.empty_like(S)
    out[..., 0] = alpha * (y - x - g)
    out[..., 1] = x - y + z
    out[..., 2] = -beta * y
    return out


def rossler_deriv_nd(S, a=0.2, b=0.2, c=5.7):
    x = S[..., 0]
    y = S[..., 1]
    z = S[..., 2]
    out = np.empty_like(S)
    out[..., 0] = -y - z
    out[..., 1] = x + a * y
    out[..., 2] = b + z * (x - c)
    return out


def build_chua_pool(pool_steps=60000, discard=2000, dt=0.008):
    s = np.array([0.7, 0.0, 0.0], dtype=float)
    pts = np.zeros((pool_steps, 3), dtype=float)
    for t in range(pool_steps + discard):
        k1 = chua_deriv(s)
        k2 = chua_deriv(s + 0.5 * dt * k1)
        k3 = chua_deriv(s + 0.5 * dt * k2)
        k4 = chua_deriv(s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if t >= discard:
            pts[t - discard] = s
    return pts


def build_rossler_pool(pool_steps=60000, discard=4000, dt=0.02):
    s = np.array([1.0, 1.0, 1.0], dtype=float)
    pts = np.zeros((pool_steps, 3), dtype=float)
    for t in range(pool_steps + discard):
        def f(v):
            return np.array([-v[1] - v[2], v[0] + 0.2 * v[1], 0.2 + v[2] * (v[0] - 5.7)])
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if t >= discard:
            pts[t - discard] = s
    return pts


def compute_metrics_batch(traj_X, traj_Y, N=4, dt=0.008, discard=400):
    """
    traj_X, traj_Y: shape (n_trials, steps, R)
    Computes exact Instantaneous Idleness I_c(t) and Overlap Rate [%] for every trial.
    """
    X = traj_X[:, discard:, :]
    Y = traj_Y[:, discard:, :]
    n_trials, K_eval, R = X.shape
    num_cells = N * N

    ix = np.clip(np.floor(X).astype(int), 0, N - 1)
    iy = np.clip(np.floor(Y).astype(int), 0, N - 1)
    cells = iy * N + ix  # (n_trials, K_eval, R)

    dX = np.diff(X, axis=1)
    dY = np.diff(Y, axis=1)
    speeds = np.mean(np.sqrt(dX * dX + dY * dY) / dt, axis=(1, 2))

    # Vectorized overlap check: sort cells along R axis and check adjacent equality
    c_sorted = np.sort(cells, axis=2)
    has_overlap = np.any(c_sorted[:, :, 1:] == c_sorted[:, :, :-1], axis=2)  # (n_trials, K_eval)
    overlap_rates = 100.0 * np.mean(has_overlap, axis=1)

    # Vectorized instantaneous idleness across all trials simultaneously
    I_curr = np.zeros((n_trials, num_cells), dtype=float)
    I_sum = np.zeros((n_trials, num_cells), dtype=float)
    I_sq_sum = np.zeros((n_trials, num_cells), dtype=float)
    I_max = np.zeros(n_trials, dtype=float)
    visited = np.zeros((n_trials, num_cells), dtype=bool)
    trial_idx = np.arange(n_trials)[:, None]

    for k in range(K_eval):
        I_curr += dt
        ck = cells[:, k, :]  # (n_trials, R)
        I_curr[trial_idx, ck] = 0.0
        visited[trial_idx, ck] = True
        I_sum += I_curr
        I_sq_sum += I_curr * I_curr
        I_max = np.maximum(I_max, np.max(I_curr, axis=1))

    cell_means = I_sum / K_eval  # (n_trials, num_cells)
    mu_I = np.mean(cell_means, axis=1)
    var_I = np.mean(I_sq_sum / K_eval, axis=1) - mu_I * mu_I
    coverage = 100.0 * np.mean(visited, axis=1)
    full_cov = np.all(visited, axis=1)

    trial_list = []
    for i in range(n_trials):
        trial_list.append({
            "mean_speed": float(speeds[i]),
            "mu_I": float(mu_I[i]),
            "var_I": float(var_I[i]),
            "tau_max": float(I_max[i]),
            "coverage": float(coverage[i]),
            "full_cov": bool(full_cov[i]),
            "overlap_rate": float(overlap_rates[i]),
            "cell_means": cell_means[i].tolist(),
        })
    return trial_list


def sim_hierarchical_chua_batch(chua_pool, seeds, K_sync=3.0, same_phase=False,
                                N=4, R=4, dt=0.008, steps=5000, scale_gain=0.80):
    n_trials = len(seeds)
    stages, vW, vH = build_stages_for_grid(N, N)
    num_stages = len(stages)
    if same_phase:
        polarities = np.ones((num_stages, R), dtype=float)
    else:
        polarities = assign_robot_polarities(stages, R, vW, vH)

    S = np.zeros((n_trials, num_stages, R, 3), dtype=float)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        idx = rng.integers(0, len(chua_pool), size=(num_stages, R))
        S[i] = chua_pool[idx]

    scales = np.array([stg["scale"] for stg in stages])[:, None]         # (L, 1)
    speeds = np.array([stg["speed"] for stg in stages])[None, :, None, None]  # (1, L, 1, 1)
    is_x = np.array([stg["axis"] == "X" for stg in stages])
    v_weights = np.array([1.0 / (1.5 ** L) for L in range(num_stages)])[:, None]
    pol_b = polarities[None, :, :, None]  # (1, L, R, 1)

    traj_X = np.zeros((n_trials, steps, R), dtype=float)
    traj_Y = np.zeros((n_trials, steps, R), dtype=float)

    def deriv(S_c):
        F = chua_deriv_nd(S_c)
        if K_sync > 0.0:
            S_ref = np.mean(pol_b * S_c, axis=2, keepdims=True)  # (T, L, 1, 3)
            Sync = K_sync * (pol_b * S_ref - S_c)
            return speeds * (F + Sync)
        return speeds * F

    x_mask = is_x[:, None]
    for t in range(steps):
        u = (S[:, :, :, 0] / 3.0) * scale_gain           # (T, L, R)
        v = (S[:, :, :, 1] * 0.55) * scale_gain
        dx_L = np.where(x_mask[None, :, :], scales[None, :, :] * u, -scales[None, :, :] * v * v_weights[None, :, :])
        dy_L = np.where(x_mask[None, :, :], scales[None, :, :] * v * v_weights[None, :, :], scales[None, :, :] * u)
        traj_X[:, t, :] = np.clip(vW / 2.0 + np.sum(dx_L, axis=1), 0.01, N - 0.01)
        traj_Y[:, t, :] = np.clip(vH / 2.0 + np.sum(dy_L, axis=1), 0.01, N - 0.01)

        k1 = deriv(S)
        k2 = deriv(S + 0.5 * dt * k1)
        k3 = deriv(S + 0.5 * dt * k2)
        k4 = deriv(S + dt * k3)
        S = S + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return traj_X, traj_Y


def sim_periodic_patrol_batch(seeds, target_speed=1.10, N=4, R=4, dt=0.008, steps=5000):
    n_trials = len(seeds)
    q_origins = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
    traj_X = np.zeros((n_trials, steps, R))
    traj_Y = np.zeros((n_trials, steps, R))
    t_arr = np.arange(steps) * dt

    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        phases = rng.uniform(0.0, 4.0, size=R)
        for r in range(R):
            ox, oy = q_origins[r]
            s = (phases[r] + target_speed * t_arr) % 4.0
            lx = np.where(s < 1.0, 0.5 + s,
                 np.where(s < 2.0, 1.5,
                 np.where(s < 3.0, 1.5 - (s - 2.0), 0.5)))
            ly = np.where(s < 1.0, 0.5,
                 np.where(s < 2.0, 0.5 + (s - 1.0),
                 np.where(s < 3.0, 1.5, 1.5 - (s - 3.0))))
            traj_X[i, :, r] = ox + lx
            traj_Y[i, :, r] = oy + ly

    return traj_X, traj_Y


def sim_single_rossler_batch(rossler_pool, seeds, target_speed=1.10, N=4, R=4, dt=0.008, steps=5000):
    n_trials = len(seeds)
    xmin, xmax = np.percentile(rossler_pool[:, 0], [0.5, 99.5])
    ymin, ymax = np.percentile(rossler_pool[:, 1], [0.5, 99.5])
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    scale = 3.70 / max(xmax - xmin, ymax - ymin)

    dP = rossler_deriv_nd(rossler_pool[::10])
    v_unit = float(np.mean(np.sqrt((dP[:, 0] * scale) ** 2 + (dP[:, 1] * scale) ** 2)))
    speed_mult = target_speed / v_unit

    S = np.zeros((n_trials, R, 3))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        S[i] = rossler_pool[rng.integers(0, len(rossler_pool), size=R)]

    traj_X = np.zeros((n_trials, steps, R))
    traj_Y = np.zeros((n_trials, steps, R))
    for t in range(steps):
        traj_X[:, t, :] = np.clip(2.0 + (S[:, :, 0] - cx) * scale, 0.01, N - 0.01)
        traj_Y[:, t, :] = np.clip(2.0 + (S[:, :, 1] - cy) * scale, 0.01, N - 0.01)
        k1 = speed_mult * rossler_deriv_nd(S)
        k2 = speed_mult * rossler_deriv_nd(S + 0.5 * dt * k1)
        k3 = speed_mult * rossler_deriv_nd(S + 0.5 * dt * k2)
        k4 = speed_mult * rossler_deriv_nd(S + dt * k3)
        S = S + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return traj_X, traj_Y


def sim_single_chua_aniso_batch(chua_pool, seeds, target_speed=1.10, N=4, R=4, dt=0.008, steps=5000):
    n_trials = len(seeds)
    xmax = float(np.percentile(np.abs(chua_pool[:, 0]), 99.5))
    ymax = float(np.percentile(np.abs(chua_pool[:, 1]), 99.5))
    sx = 1.85 / xmax
    sy = 1.85 / ymax

    dP = chua_deriv_nd(chua_pool[::10])
    v_unit = float(np.mean(np.sqrt((dP[:, 0] * sx) ** 2 + (dP[:, 1] * sy) ** 2)))
    speed_mult = target_speed / v_unit

    S = np.zeros((n_trials, R, 3))
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        S[i] = chua_pool[rng.integers(0, len(chua_pool), size=R)]

    traj_X = np.zeros((n_trials, steps, R))
    traj_Y = np.zeros((n_trials, steps, R))
    for t in range(steps):
        traj_X[:, t, :] = np.clip(2.0 + S[:, :, 0] * sx, 0.01, N - 0.01)
        traj_Y[:, t, :] = np.clip(2.0 + S[:, :, 1] * sy, 0.01, N - 0.01)
        k1 = speed_mult * chua_deriv_nd(S)
        k2 = speed_mult * chua_deriv_nd(S + 0.5 * dt * k1)
        k3 = speed_mult * chua_deriv_nd(S + 0.5 * dt * k2)
        k4 = speed_mult * chua_deriv_nd(S + dt * k3)
        S = S + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return traj_X, traj_Y


def sim_random_walk_norm_batch(seeds, target_speed=1.10, sigma_theta=1.5,
                               N=4, R=4, dt=0.008, steps=5000):
    n_trials = len(seeds)
    dtheta_std = sigma_theta * np.sqrt(dt)
    traj_X = np.zeros((n_trials, steps, R))
    traj_Y = np.zeros((n_trials, steps, R))

    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        px = rng.uniform(0.2, N - 0.2, size=R)
        py = rng.uniform(0.2, N - 0.2, size=R)
        th = rng.uniform(-np.pi, np.pi, size=R)
        noise = rng.normal(0.0, dtheta_std, size=(steps, R))
        for t in range(steps):
            traj_X[i, t] = px
            traj_Y[i, t] = py
            th = th + noise[t]
            nx = px + target_speed * np.cos(th) * dt
            ny = py + target_speed * np.sin(th) * dt
            hx = (nx < 0.01) | (nx > N - 0.01)
            nx = np.where(nx < 0.01, 0.02 - nx, np.where(nx > N - 0.01, 2.0 * (N - 0.01) - nx, nx))
            th = np.where(hx, np.pi - th, th)
            hy = (ny < 0.01) | (ny > N - 0.01)
            ny = np.where(ny < 0.01, 0.02 - ny, np.where(ny > N - 0.01, 2.0 * (N - 0.01) - ny, ny))
            th = np.where(hy, -th, th)
            px = np.clip(nx, 0.01, N - 0.01)
            py = np.clip(ny, 0.01, N - 0.01)

    return traj_X, traj_Y


def summarize_trials(trial_list):
    keys = ["mean_speed", "mu_I", "var_I", "tau_max", "overlap_rate", "coverage"]
    out = {}
    n = len(trial_list)
    for k in keys:
        vals = np.array([t[k] for t in trial_list], dtype=float)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        se = std / np.sqrt(n)
        ci95 = float(stats.t.ppf(0.975, df=n - 1) * se)
        out[k] = {
            "mean": mean,
            "std": std,
            "median": float(np.median(vals)),
            "ci95_lo": mean - ci95,
            "ci95_hi": mean + ci95,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "values": vals.tolist(),
        }
    out["full_cov_count"] = int(sum(1 for t in trial_list if t["full_cov"]))
    out["n_trials"] = n
    out["cell_means_avg"] = np.mean([t["cell_means"] for t in trial_list], axis=0).tolist()
    return out


def main():
    t0 = time.time()
    print("Building attractor pools...")
    chua_pool = build_chua_pool()
    rossler_pool = build_rossler_pool()
    seeds = list(range(100, 140))  # 40 random-IC trials

    print("Running vectorized 40-trial simulations...")
    results_trials = {}
    rep_trajs = {}

    tx, ty = sim_hierarchical_chua_batch(chua_pool, seeds, K_sync=3.0, same_phase=False)
    results_trials["proposed_sync"] = compute_metrics_batch(tx, ty)
    rep_trajs["proposed_sync"] = (tx[0], ty[0])

    target_speed = float(np.mean([t["mean_speed"] for t in results_trials["proposed_sync"]]))
    print(f"Calibrated target_speed: {target_speed:.4f} cell/s ({time.time() - t0:.1f}s)")

    configs = [
        ("async_k0", lambda: sim_hierarchical_chua_batch(chua_pool, seeds, K_sync=0.0, same_phase=False)),
        ("same_phase_sync", lambda: sim_hierarchical_chua_batch(chua_pool, seeds, K_sync=3.0, same_phase=True)),
        ("periodic_patrol", lambda: sim_periodic_patrol_batch(seeds, target_speed=target_speed)),
        ("single_rossler", lambda: sim_single_rossler_batch(rossler_pool, seeds, target_speed=target_speed)),
        ("single_chua_aniso", lambda: sim_single_chua_aniso_batch(chua_pool, seeds, target_speed=target_speed)),
        ("random_walk_norm", lambda: sim_random_walk_norm_batch(seeds, target_speed=target_speed, sigma_theta=1.5)),
    ]
    for name, fn in configs:
        tx, ty = fn()
        results_trials[name] = compute_metrics_batch(tx, ty)
        rep_trajs[name] = (tx[0], ty[0])
        print(f"  Done {name} ({time.time() - t0:.1f}s)")

    methods = ["proposed_sync"] + [c[0] for c in configs]
    summary = {m: summarize_trials(results_trials[m]) for m in methods}

    tests = {}
    for other in methods:
        if other == "proposed_sync":
            continue
        tests[other] = {}
        for metric in ["mu_I", "var_I", "tau_max", "overlap_rate"]:
            a = np.array(summary["proposed_sync"][metric]["values"])
            b = np.array(summary[other][metric]["values"])
            t_stat, p_t = stats.ttest_ind(a, b, equal_var=False)
            u_stat, p_u = stats.mannwhitneyu(a, b, alternative="two-sided")
            tests[other][metric] = {"t": float(t_stat), "p_t": float(p_t), "p_u": float(p_u)}

    out_dir = r"C:\Users\higas\.gemini\antigravity\brain\8d06470c-7371-4623-b183-5044780425af\scratch"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ch5_unified_results.json"), "w", encoding="utf-8") as f:
        json.dump({"target_speed": target_speed, "seeds": seeds, "summary": summary, "tests": tests}, f, indent=2)

    np.savez_compressed(
        os.path.join(out_dir, "ch5_rep_trajs_seed100.npz"),
        **{f"{m}_X": rep_trajs[m][0] for m in methods},
        **{f"{m}_Y": rep_trajs[m][1] for m in methods},
    )

    print(f"\n=== UNIFIED 40-TRIAL RANDOM-IC SUMMARY ({time.time() - t0:.1f}s) ===")
    header = f"{'Method':<19} | {'Spd':>4} | {'mu_I [s]':>13} | {'var_I [s^2]':>15} | {'tau_max [s]':>13} | {'Overlap [%]':>13} | {'Cov (full/40)':>14}"
    print(header)
    print("-" * len(header))
    for m in methods:
        s = summary[m]
        print(
            f"{m:<19} | {s['mean_speed']['mean']:4.2f} | "
            f"{s['mu_I']['mean']:5.2f} +/- {s['mu_I']['std']:4.2f} | "
            f"{s['var_I']['mean']:6.2f} +/- {s['var_I']['std']:5.2f} | "
            f"{s['tau_max']['mean']:5.2f} +/- {s['tau_max']['std']:4.2f} | "
            f"{s['overlap_rate']['mean']:5.1f} +/- {s['overlap_rate']['std']:4.1f} | "
            f"{s['coverage']['mean']:5.1f}% ({s['full_cov_count']:2d}/40)"
        )

    print("\n=== STATISTICAL TESTS: proposed_sync vs async_k0 (n=40) ===")
    for metric in ["mu_I", "var_I", "tau_max", "overlap_rate"]:
        t = tests["async_k0"][metric]
        print(f"  {metric:<13}: t={t['t']:+7.3f}, p_t={t['p_t']:.3e}, p_u={t['p_u']:.3e}")

    print("\n=== STATISTICAL TESTS: proposed_sync vs baselines (n=40) ===")
    for other in ["periodic_patrol", "single_rossler", "single_chua_aniso", "random_walk_norm", "same_phase_sync"]:
        print(
            f"  vs {other:<18}: mu_I p={tests[other]['mu_I']['p_t']:.2e}, "
            f"var_I p_u={tests[other]['var_I']['p_u']:.2e}, "
            f"tau p={tests[other]['tau_max']['p_t']:.2e}, "
            f"ovlp p={tests[other]['overlap_rate']['p_t']:.2e}"
        )


if __name__ == "__main__":
    main()
