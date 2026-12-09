# -*- coding: utf-8 -*-
"""
run_extra.py
==============================================================================
卒業論文の再現確認（手順0），統計検定の確認（手順1），および追加実験B・C・D（手順2）を
同一の関数群で実行し，CSV と図を outputs/results/ へ出力するスクリプト．
付録Aのアルゴリズムを土台として，複数試行を NumPy で一括計算する．
"""

import csv
import math
import os
import time
import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================================
# パス設定
# ============================================================================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================================
# 共通力学系・ステージ構成（付録A準拠）
# ============================================================================
def chua_deriv_single(s, alpha=15.6, beta=28.0, m0=-1.143, m1=-0.714):
    """単一 Chua 回路の微分（付録Aの chua_deriv と同一）"""
    x, y, z = s
    g = m1 * x + 0.5 * (m0 - m1) * (abs(x + 1.0) - abs(x - 1.0))
    return np.array([alpha * (y - x - g), x - y + z, -beta * y], dtype=float)


def chua_deriv_nd(S, alpha=15.6, beta=28.0, m0=-1.143, m1=-0.714):
    """任意の先頭次元 (..., 3) に対するベクトル化 Chua 回路の微分"""
    x = S[..., 0]
    y = S[..., 1]
    z = S[..., 2]
    g = m1 * x + 0.5 * (m0 - m1) * (np.abs(x + 1.0) - np.abs(x - 1.0))
    out = np.empty_like(S)
    out[..., 0] = alpha * (y - x - g)
    out[..., 1] = x - y + z
    out[..., 2] = -beta * y
    return out


def build_chua_pool(pool_steps=60000, discard=2000, dt=0.008):
    """Chua アトラクタ上の 60,000 点サンプル集合を生成（付録Aと同一）"""
    s = np.array([0.7, 0.0, 0.0], dtype=float)
    pts = np.zeros((pool_steps, 3), dtype=float)
    for t in range(pool_steps + discard):
        k1 = chua_deriv_single(s)
        k2 = chua_deriv_single(s + 0.5 * dt * k1)
        k3 = chua_deriv_single(s + 0.5 * dt * k2)
        k4 = chua_deriv_single(s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if t >= discard:
            pts[t - discard] = s
    return pts


def build_stages_for_grid(N=4, M=4):
    """階層ステージ構成（付録Aと同一）"""
    n_x = int(np.ceil(np.log2(max(1, N))))
    n_y = int(np.ceil(np.log2(max(1, M))))
    stages, cur_w, cur_h = [], 1, 1
    for lev in range(max(n_x, n_y)):
        scale = float(2 ** lev)
        if lev < n_x:
            cur_w *= 2
            stages.append({
                "axis": "X", "bit_level": lev, "scale": scale,
                "speed": 1.0 / (1.30 ** len(stages))
            })
        if lev < n_y:
            cur_h *= 2
            stages.append({
                "axis": "Y", "bit_level": lev, "scale": scale,
                "speed": 1.0 / (1.30 ** len(stages))
            })
    return stages, cur_w, cur_h


def assign_polarities_current(stages, num_robots=4, N=4, M=4):
    """現行の極性割り当て（式4.5・表4.1・付録Aと同一）"""
    polarities = np.ones((len(stages), num_robots), dtype=float)
    for r in range(num_robots):
        cx = r % max(1, N)
        cy = (r + (r // max(1, N))) % max(1, M)
        for L, stg in enumerate(stages):
            lev = stg["bit_level"]
            bit = (cx >> lev) & 1 if stg["axis"] == "X" else (cy >> lev) & 1
            polarities[L, r] = 1.0 if bit == 1 else -1.0
    return polarities


def assign_polarities_improved(num_robots=4):
    """
    事前に定めた改良極性表（4ステージ・4台用）：
    b0 = r % 2, b1 = r // 2 とし，
    p0 = 2*(b0 xor b1) - 1, p1 = 2*b0 - 1, p2 = 2*b0 - 1, p3 = 2*b1 - 1
    """
    polarities = np.ones((4, num_robots), dtype=float)
    for r in range(num_robots):
        b0 = r % 2
        b1 = r // 2
        polarities[0, r] = 2 * (b0 ^ b1) - 1
        polarities[1, r] = 2 * b0 - 1
        polarities[2, r] = 2 * b0 - 1
        polarities[3, r] = 2 * b1 - 1
    return polarities


def assign_polarities_same_phase(num_stages=4, num_robots=4):
    """同相同期（全極性 +1）"""
    return np.ones((num_stages, num_robots), dtype=float)


# ============================================================================
# 第3章の5指標の計算（一括ベクトル化）
# ============================================================================
def compute_metrics_batch(traj_X, traj_Y, N=4, dt=0.008, discard=400,
                          init_from_zero=True):
    """
    traj_X, traj_Y: 形状 (n_trials, steps, R)
    init_from_zero=True : 評価開始時(k=discard)に未訪問時間 I_c = 0 で初期化（論文標準）
    init_from_zero=False: 先頭(k=0)から I_c を積算し，k>=discard の区間を集計（補助確認用）
    """
    n_trials, total_steps, R = traj_X.shape
    num_cells = N * N

    ix_all = np.clip(np.floor(traj_X).astype(int), 0, N - 1)
    iy_all = np.clip(np.floor(traj_Y).astype(int), 0, N - 1)
    cells_all = iy_all * N + ix_all  # (T, total_steps, R)

    X_eval = traj_X[:, discard:, :]
    Y_eval = traj_Y[:, discard:, :]
    cells_eval = cells_all[:, discard:, :]
    K_eval = X_eval.shape[1]

    # 平均移動速度 [cell/τ]
    dX = np.diff(X_eval, axis=1)
    dY = np.diff(Y_eval, axis=1)
    mean_speeds = np.mean(np.sqrt(dX * dX + dY * dY) / dt, axis=(1, 2))

    # 重複率 [%]（式3.10）
    c_sorted = np.sort(cells_eval, axis=2)
    has_overlap = np.any(c_sorted[:, :, 1:] == c_sorted[:, :, :-1], axis=2)
    overlap_rates = 100.0 * np.mean(has_overlap, axis=1)

    # 連続未訪問時間 I_c(t)（式3.8）
    I_curr = np.zeros((n_trials, num_cells), dtype=float)
    I_sum = np.zeros((n_trials, num_cells), dtype=float)
    I_sq_sum = np.zeros((n_trials, num_cells), dtype=float)
    I_max = np.zeros(n_trials, dtype=float)
    visited = np.zeros((n_trials, num_cells), dtype=bool)
    trial_idx = np.arange(n_trials)[:, None]

    start_k = discard if init_from_zero else 0
    for k in range(start_k, total_steps):
        I_curr += dt
        ck = cells_all[:, k, :]
        I_curr[trial_idx, ck] = 0.0
        if k >= discard:
            visited[trial_idx, ck] = True
            I_sum += I_curr
            I_sq_sum += I_curr * I_curr
            I_max = np.maximum(I_max, np.max(I_curr, axis=1))

    cell_means = I_sum / K_eval  # (n_trials, num_cells)
    mu_I = np.mean(cell_means, axis=1)
    var_I = np.mean(I_sq_sum / K_eval, axis=1) - mu_I * mu_I
    coverage = 100.0 * np.mean(visited, axis=1)
    full_cov = np.all(visited, axis=1)

    # 16マス平均ヒートマップに対するマス間空間分散
    mean_cell_map = np.mean(cell_means, axis=0)
    var_cell = float(np.var(mean_cell_map))

    return {
        "speed": mean_speeds,
        "mu_I": mu_I,
        "var_I": var_I,
        "tau_max": I_max,
        "overlap": overlap_rates,
        "coverage": coverage,
        "full_cov": full_cov,
        "cell_means": cell_means,
        "var_cell": var_cell,
    }


def summarize_metrics(m):
    """40試行の集計値（平均・標本標準偏差 ddof=1・完全被覆回数）を返す"""
    return {
        "speed_mean": float(np.mean(m["speed"])),
        "speed_sd": float(np.std(m["speed"], ddof=1)),
        "mu_I_mean": float(np.mean(m["mu_I"])),
        "mu_I_sd": float(np.std(m["mu_I"], ddof=1)),
        "var_I_mean": float(np.mean(m["var_I"])),
        "var_I_sd": float(np.std(m["var_I"], ddof=1)),
        "var_I_median": float(np.median(m["var_I"])),
        "tau_max_mean": float(np.mean(m["tau_max"])),
        "tau_max_sd": float(np.std(m["tau_max"], ddof=1)),
        "overlap_mean": float(np.mean(m["overlap"])),
        "overlap_sd": float(np.std(m["overlap"], ddof=1)),
        "coverage_mean": float(np.mean(m["coverage"])),
        "full_cov_count": int(np.sum(m["full_cov"])),
        "n_trials": int(len(m["mu_I"])),
        "var_cell": float(m["var_cell"]),
    }


def holm_adjust(p_values):
    """Holm のステップダウン多重比較補正（昇順順位 i に対し m-i+1 倍し単調性を保証）"""
    p_arr = np.asarray(p_values, dtype=float)
    m = len(p_arr)
    order = np.argsort(p_arr)
    adj_sorted = np.empty(m, dtype=float)
    prev = 0.0
    for rank_idx, idx in enumerate(order):
        mult = m - rank_idx
        val = min(1.0, p_arr[idx] * mult)
        val = max(prev, val)
        adj_sorted[rank_idx] = val
        prev = val
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    return adj


# ============================================================================
# 各巡回方式のシミュレーション関数（試行を一括ベクトル化）
# ============================================================================
def state_to_hierarchical_xy(S, stages, vW=4, vH=4, N=4, M=4, scale_gain=0.80):
    """階層状態 S (..., L, R, 3) からクリップ前およびクリップ後の座標 (X, Y) を算出"""
    num_stages = len(stages)
    scales = np.array([stg["scale"] for stg in stages])[:, None]          # (L, 1)
    is_x = np.array([stg["axis"] == "X" for stg in stages])[:, None]      # (L, 1)
    v_weights = np.array([1.0 / (1.5 ** L) for L in range(num_stages)])[:, None]

    u = (S[..., 0] / 3.0) * scale_gain    # (..., L, R)
    v = (S[..., 1] * 0.55) * scale_gain
    dx_L = np.where(is_x, scales * u, -scales * v * v_weights)
    dy_L = np.where(is_x, scales * v * v_weights, scales * u)
    raw_X = (vW / 2.0 + np.sum(dx_L, axis=-2)) * (N / float(vW))
    raw_Y = (vH / 2.0 + np.sum(dy_L, axis=-2)) * (M / float(vH))
    clip_X = np.clip(raw_X, 0.01, N - 0.01)
    clip_Y = np.clip(raw_Y, 0.01, M - 0.01)
    return clip_X, clip_Y, raw_X, raw_Y


def sim_hierarchical_chua(chua_pool, seeds, polarities, K_sync=3.0,
                          N=4, M=4, R=4, dt=0.008, steps=5000, scale_gain=0.80,
                          return_raw=False):
    """階層的90°回転 Chua ステージ独立同期の一括シミュレーション"""
    n_trials = len(seeds)
    stages, vW, vH = build_stages_for_grid(N, M)
    num_stages = len(stages)

    S = np.zeros((n_trials, num_stages, R, 3), dtype=float)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        idx = rng.integers(0, len(chua_pool), size=(num_stages, R))
        S[i] = chua_pool[idx]

    speeds = np.array([stg["speed"] for stg in stages])[None, :, None, None]
    pol_b = polarities[None, :, :, None]

    traj_X = np.zeros((n_trials, steps, R), dtype=float)
    traj_Y = np.zeros((n_trials, steps, R), dtype=float)
    raw_X_arr = np.zeros((n_trials, steps, R), dtype=float) if return_raw else None
    raw_Y_arr = np.zeros((n_trials, steps, R), dtype=float) if return_raw else None

    def deriv(S_c):
        F = chua_deriv_nd(S_c)
        if K_sync > 0.0:
            S_ref = np.mean(pol_b * S_c, axis=2, keepdims=True)
            Sync = K_sync * (pol_b * S_ref - S_c)
            return speeds * (F + Sync)
        return speeds * F

    for t in range(steps):
        cx, cy, rx, ry = state_to_hierarchical_xy(S, stages, vW, vH, N, M, scale_gain)
        traj_X[:, t, :] = cx
        traj_Y[:, t, :] = cy
        if return_raw:
            raw_X_arr[:, t, :] = rx
            raw_Y_arr[:, t, :] = ry
        k1 = deriv(S)
        k2 = deriv(S + 0.5 * dt * k1)
        k3 = deriv(S + 0.5 * dt * k2)
        k4 = deriv(S + dt * k3)
        S = S + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    if return_raw:
        return traj_X, traj_Y, raw_X_arr, raw_Y_arr
    return traj_X, traj_Y


def sim_periodic_patrol(seeds, target_speed=1.0649, N=4, R=4, dt=0.008, steps=5000):
    """比較1：周期巡回（4つの 2×2 ブロック内の4マス中心を等速周回）"""
    n_trials = len(seeds)
    # r=0:左下, r=1:右下, r=2:左上, r=3:右上
    origins = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
    traj_X = np.zeros((n_trials, steps, R), dtype=float)
    traj_Y = np.zeros((n_trials, steps, R), dtype=float)
    t_arr = np.arange(steps) * dt

    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        phases = rng.uniform(0.0, 4.0, size=R)
        for r in range(R):
            ox, oy = origins[r]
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


def sim_single_chua_aniso(chua_pool, seeds, speed_mult=None, target_speed=1.0649,
                          N=4, R=4, dt=0.008, steps=5000):
    """比較3：単一 Chua 異方拡大（99.5%点を領域中心から ±1.85 マスへ写像）"""
    xmax = float(np.percentile(np.abs(chua_pool[:, 0]), 99.5))
    ymax = float(np.percentile(np.abs(chua_pool[:, 1]), 99.5))
    sx = 1.85 / xmax
    sy = 1.85 / ymax

    if speed_mult is None:
        dP = chua_deriv_nd(chua_pool[::10])
        v_unit = float(np.mean(np.sqrt((dP[:, 0] * sx) ** 2 + (dP[:, 1] * sy) ** 2)))
        speed_mult = target_speed / v_unit

    n_trials = len(seeds)
    S = np.zeros((n_trials, R, 3), dtype=float)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        S[i] = chua_pool[rng.integers(0, len(chua_pool), size=R)]

    traj_X = np.zeros((n_trials, steps, R), dtype=float)
    traj_Y = np.zeros((n_trials, steps, R), dtype=float)
    for t in range(steps):
        traj_X[:, t, :] = np.clip(2.0 + S[:, :, 0] * sx, 0.01, N - 0.01)
        traj_Y[:, t, :] = np.clip(2.0 + S[:, :, 1] * sy, 0.01, N - 0.01)
        k1 = speed_mult * chua_deriv_nd(S)
        k2 = speed_mult * chua_deriv_nd(S + 0.5 * dt * k1)
        k3 = speed_mult * chua_deriv_nd(S + 0.5 * dt * k2)
        k4 = speed_mult * chua_deriv_nd(S + dt * k3)
        S = S + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return traj_X, traj_Y, speed_mult, sx, sy


def sim_block_fixed_chua(chua_pool, seeds, speed_mult, N=4, R=4, dt=0.008, steps=5000):
    """
    実験C：2×2ブロック固定 Chua ベースライン
    r=0:左下(1,1), r=1:右下(3,1), r=2:左上(1,3), r=3:右上(3,3)
    |x|, |y| の 99.5 パーセンタイルがブロック中心から ±0.95 マスになるよう異方拡大し，
    各ロボットの専用 2×2 ブロック内へクリップする．
    """
    xmax = float(np.percentile(np.abs(chua_pool[:, 0]), 99.5))
    ymax = float(np.percentile(np.abs(chua_pool[:, 1]), 99.5))
    sx = 0.95 / xmax
    sy = 0.95 / ymax

    cx_arr = np.array([1.0, 3.0, 1.0, 3.0])[None, :]
    cy_arr = np.array([1.0, 1.0, 3.0, 3.0])[None, :]
    x_lo = np.array([0.01, 2.01, 0.01, 2.01])[None, :]
    x_hi = np.array([1.99, 3.99, 1.99, 3.99])[None, :]
    y_lo = np.array([0.01, 0.01, 2.01, 2.01])[None, :]
    y_hi = np.array([1.99, 1.99, 3.99, 3.99])[None, :]

    n_trials = len(seeds)
    S = np.zeros((n_trials, R, 3), dtype=float)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        S[i] = chua_pool[rng.integers(0, len(chua_pool), size=R)]

    traj_X = np.zeros((n_trials, steps, R), dtype=float)
    traj_Y = np.zeros((n_trials, steps, R), dtype=float)
    for t in range(steps):
        traj_X[:, t, :] = np.clip(cx_arr + S[:, :, 0] * sx, x_lo, x_hi)
        traj_Y[:, t, :] = np.clip(cy_arr + S[:, :, 1] * sy, y_lo, y_hi)
        k1 = speed_mult * chua_deriv_nd(S)
        k2 = speed_mult * chua_deriv_nd(S + 0.5 * dt * k1)
        k3 = speed_mult * chua_deriv_nd(S + 0.5 * dt * k2)
        k4 = speed_mult * chua_deriv_nd(S + dt * k3)
        S = S + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return traj_X, traj_Y, sx, sy


def tune_block_fixed_chua_speed(chua_pool, seeds, target_speed=1.0600, dt=0.008, steps=5000, discard=400):
    """割線法により 2×2 ブロック固定 Chua の時間倍率を目標平均速度へ合わせる"""
    xmax = float(np.percentile(np.abs(chua_pool[:, 0]), 99.5))
    ymax = float(np.percentile(np.abs(chua_pool[:, 1]), 99.5))
    sx, sy = 0.95 / xmax, 0.95 / ymax
    dP = chua_deriv_nd(chua_pool[::10])
    v_unit = float(np.mean(np.sqrt((dP[:, 0] * sx) ** 2 + (dP[:, 1] * sy) ** 2)))
    m0 = target_speed / v_unit
    m1 = m0 * 1.02

    def eval_spd(mult):
        X, Y, _, _ = sim_block_fixed_chua(chua_pool, seeds, speed_mult=mult, dt=dt, steps=steps)
        dX = np.diff(X[:, discard:, :], axis=1)
        dY = np.diff(Y[:, discard:, :], axis=1)
        return float(np.mean(np.sqrt(dX * dX + dY * dY) / dt))

    f0 = eval_spd(m0) - target_speed
    f1 = eval_spd(m1) - target_speed
    for _ in range(5):
        if abs(f1) < 1e-4 or abs(f1 - f0) < 1e-12:
            break
        m2 = m1 - f1 * (m1 - m0) / (f1 - f0)
        m0, f0 = m1, f1
        m1 = m2
        f1 = eval_spd(m1) - target_speed
    return m1, f1 + target_speed


def sim_directional_diffusion(seeds, target_speed=1.0649, sigma_theta=1.5,
                              N=4, R=4, dt=0.008, steps=5000):
    """比較4：定速・方向拡散モデル（5.2節の式5.1準拠，鏡面反射）"""
    n_trials = len(seeds)
    traj_X = np.zeros((n_trials, steps, R), dtype=float)
    traj_Y = np.zeros((n_trials, steps, R), dtype=float)
    step_len = target_speed * dt
    sig_step = sigma_theta * math.sqrt(dt)

    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        x = rng.uniform(0.1, N - 0.1, size=R)
        y = rng.uniform(0.1, N - 0.1, size=R)
        th = rng.uniform(-math.pi, math.pi, size=R)
        noise = rng.normal(0.0, sig_step, size=(steps, R))
        for t in range(steps):
            traj_X[i, t, :] = x
            traj_Y[i, t, :] = y
            th = th + noise[t]
            x = x + step_len * np.cos(th)
            y = y + step_len * np.sin(th)
            # 鏡面反射
            m_xl = x < 0.01
            x = np.where(m_xl, 0.02 - x, x)
            th = np.where(m_xl, math.pi - th, th)
            m_xh = x > N - 0.01
            x = np.where(m_xh, 2.0 * (N - 0.01) - x, x)
            th = np.where(m_xh, math.pi - th, th)
            m_yl = y < 0.01
            y = np.where(m_yl, 0.02 - y, y)
            th = np.where(m_yl, -th, th)
            m_yh = y > N - 0.01
            y = np.where(m_yh, 2.0 * (N - 0.01) - y, y)
            th = np.where(m_yh, -th, th)
            x = np.clip(x, 0.01, N - 0.01)
            y = np.clip(y, 0.01, N - 0.01)
    return traj_X, traj_Y


# ============================================================================
# 手順0：再現確認
# ============================================================================
def run_step0_reproduction(chua_pool):
    print("\n" + "=" * 72)
    print("[手順0] 付録Aコードによる論文値（表5.1・表5.2）の再現確認")
    print("=" * 72)
    seeds = list(range(100, 140))
    stages, _, _ = build_stages_for_grid(4, 4)
    pol_cur = assign_polarities_current(stages, 4, 4, 4)

    X_p, Y_p = sim_hierarchical_chua(chua_pool, seeds, pol_cur, K_sync=3.0)
    X_a, Y_a = sim_hierarchical_chua(chua_pool, seeds, pol_cur, K_sync=0.0)
    X_s, Y_s = sim_hierarchical_chua(chua_pool, seeds, assign_polarities_same_phase(), K_sync=3.0)

    # 標準初期化（評価開始時 I_c = 0）
    mp = compute_metrics_batch(X_p, Y_p, init_from_zero=True)
    ma = compute_metrics_batch(X_a, Y_a, init_from_zero=True)
    ms = compute_metrics_batch(X_s, Y_s, init_from_zero=True)
    sp, sa, ss = summarize_metrics(mp), summarize_metrics(ma), summarize_metrics(ms)

    # 補助確認：先頭(k=0)から I_c を積算した場合
    mp_acc = compute_metrics_batch(X_p, Y_p, init_from_zero=False)
    sp_acc = summarize_metrics(mp_acc)

    # 論文値との比較（2 * SE 基準）
    paper_ref = [
        ("提案手法", "mu_I", 2.93, 0.52, sp["mu_I_mean"], sp["mu_I_sd"]),
        ("提案手法", "var_I", 18.93, 11.14, sp["var_I_mean"], sp["var_I_sd"]),
        ("提案手法", "tau_max", 22.08, 6.26, sp["tau_max_mean"], sp["tau_max_sd"]),
        ("提案手法", "overlap", 9.5, 2.3, sp["overlap_mean"], sp["overlap_sd"]),
        ("非同期", "mu_I", 3.17, 0.53, sa["mu_I_mean"], sa["mu_I_sd"]),
        ("非同期", "tau_max", 25.70, 5.89, sa["tau_max_mean"], sa["tau_max_sd"]),
        ("非同期", "overlap", 41.8, 8.0, sa["overlap_mean"], sa["overlap_sd"]),
    ]

    rows = []
    all_core_ok = True
    for method, metric, p_mean, p_sd, r_mean, r_sd in paper_ref:
        se = p_sd / math.sqrt(40.0)
        tol = 2.0 * se
        diff = r_mean - p_mean
        ok = abs(diff) <= tol
        if method == "提案手法" and metric in ("mu_I", "tau_max", "overlap"):
            all_core_ok = all_core_ok and ok
        rows.append({
            "method": method, "metric": metric,
            "paper_mean": p_mean, "paper_sd": p_sd,
            "repro_mean": round(r_mean, 4), "repro_sd": round(r_sd, 4),
            "diff": round(diff, 4), "two_SE_tol": round(tol, 4),
            "within_2SE": ok,
        })
        print(f"  {method:6s} {metric:8s}: paper={p_mean:6.2f}±{p_sd:5.2f} | "
              f"repro={r_mean:6.2f}±{r_sd:5.2f} | diff={diff:+.4f} (2SE={tol:.3f}) -> {'OK' if ok else 'NG'}")

    print(f"  [判定] 提案手法3指標の再現: {'再現成功' if all_core_ok else '不一致あり'}")
    print(f"  [参考] 先頭(k=0)積算時の提案手法: mu_I={sp_acc['mu_I_mean']:.2f}±{sp_acc['mu_I_sd']:.2f}, "
          f"tau_max={sp_acc['tau_max_mean']:.2f}±{sp_acc['tau_max_sd']:.2f}, overlap={sp_acc['overlap_mean']:.2f}%")

    out_csv = os.path.join(RESULTS_DIR, "step0_reproduction.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    return {
        "reproduced": all_core_ok,
        "mp": mp, "ma": ma, "ms": ms,
        "sp": sp, "sa": sa, "ss": ss,
        "sp_acc": sp_acc,
    }


# ============================================================================
# 手順1：統計検定と Holm 補正の確認
# ============================================================================
def run_step1_stats_check(step0_data):
    print("\n" + "=" * 72)
    print("[手順1] 6.3節① Welch検定 および 表5.2 Holm補正の確認")
    print("=" * 72)

    # (A) 6.3節①：条件1 (9.50 ± 2.53) vs 条件2 (10.51 ± 2.69), n=40
    m1, s1, n1 = 9.50, 2.53, 40
    m2, s2, n2 = 10.51, 2.69, 40
    se1_sq = (s1 ** 2) / n1
    se2_sq = (s2 ** 2) / n2
    t_welch = (m1 - m2) / math.sqrt(se1_sq + se2_sq)
    df_welch = ((se1_sq + se2_sq) ** 2) / ((se1_sq ** 2) / (n1 - 1) + (se2_sq ** 2) / (n2 - 1))
    p_welch = float(2.0 * stats.t.sf(abs(t_welch), df_welch))
    print(f"  [6.3節① 要約統計量からの Welch 検定]")
    print(f"    Cond1=9.50±2.53 vs Cond2=10.51±2.69 (n=40): t={t_welch:.4f}, df={df_welch:.2f}, p={p_welch:.4f}")
    print(f"    論文記載 p_Holm=0.0181 とは不一致（Welchでは p={p_welch:.4f} > 0.05，Holm補正後ならさらに大）")

    # (B) 表5.2：論文に記載の8個の補正前 p 値に対する Holm 補正
    tab52_items = [
        ("対非同期", "mu_I",     0.0423,   0.0847),
        ("対非同期", "var_I(U)", 0.0950,   0.0950),
        ("対非同期", "tau_max",  0.0093,   0.0280),
        ("対非同期", "overlap",  5.43e-28, 2.72e-27),
        ("対同相",   "mu_I",     9.12e-42, 6.38e-41),
        ("対同相",   "var_I(U)", 2.81e-14, 1.13e-13),
        ("対同相",   "tau_max",  4.68e-18, 1.87e-17),
        ("対同相",   "overlap",  5.92e-64, 4.74e-63),
    ]
    raw_ps = [x[2] for x in tab52_items]
    order = np.argsort(raw_ps)
    ranks = np.empty(len(raw_ps), dtype=int)
    for r_i, idx in enumerate(order):
        ranks[idx] = r_i + 1
    holm_from_printed = holm_adjust(raw_ps)

    # 再現データから算出した丸め前 p 値による厳密な Holm 補正も併記
    mp, ma, ms = step0_data["mp"], step0_data["ma"], step0_data["ms"]
    exact_raw = [
        float(stats.ttest_ind(mp["mu_I"], ma["mu_I"], equal_var=False).pvalue),
        float(stats.mannwhitneyu(mp["var_I"], ma["var_I"], alternative="two-sided").pvalue),
        float(stats.ttest_ind(mp["tau_max"], ma["tau_max"], equal_var=False).pvalue),
        float(stats.ttest_ind(mp["overlap"], ma["overlap"], equal_var=False).pvalue),
        float(stats.ttest_ind(mp["mu_I"], ms["mu_I"], equal_var=False).pvalue),
        float(stats.mannwhitneyu(mp["var_I"], ms["var_I"], alternative="two-sided").pvalue),
        float(stats.ttest_ind(mp["tau_max"], ms["tau_max"], equal_var=False).pvalue),
        float(stats.ttest_ind(mp["overlap"], ms["overlap"], equal_var=False).pvalue),
    ]
    holm_exact = holm_adjust(exact_raw)

    rows = []
    print("\n  [表5.2 Holm 補正の検算（8検定）]")
    for i, (cmp_name, metric, p_prt, h_prt) in enumerate(tab52_items):
        rank = int(ranks[i])
        mult = 8 - rank + 1
        h_calc = float(holm_from_printed[i])
        h_ex = float(holm_exact[i])
        ratio_paper = h_prt / p_prt
        rel_err = abs(h_prt - h_ex) / h_ex
        mismatch = rel_err > 0.02  # 2%超のズレを係数誤り・不一致として検出
        rows.append({
            "comparison": cmp_name,
            "metric": metric,
            "paper_raw_p": p_prt,
            "exact_raw_p": exact_raw[i],
            "rank_asc": rank,
            "correct_mult": mult,
            "paper_implied_mult": round(ratio_paper, 2),
            "paper_p_holm": h_prt,
            "calc_p_holm_from_printed": h_calc,
            "exact_p_holm": h_ex,
            "mismatch_flag": mismatch,
        })
        flag = "<<< MISMATCH!" if mismatch else "ok"
        print(f"    {cmp_name:4s} {metric:8s} | rank={rank} (×{mult}) | "
              f"paper_raw={p_prt:.2e} -> paper_holm={h_prt:.2e} (比={ratio_paper:.2f}) | "
              f"正={h_ex:.2e} | {flag}")

    out_csv = os.path.join(RESULTS_DIR, "step1_stats_check.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 6.3節①のWelch検算結果も別CSVへ保存
    out_w = os.path.join(RESULTS_DIR, "step1_sec63_welch_check.csv")
    with open(out_w, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["cond1_mean", "cond1_sd", "cond2_mean", "cond2_sd",
                                          "n", "welch_t", "welch_df", "welch_p_two_sided", "paper_p_holm"])
        w.writeheader()
        w.writerow({
            "cond1_mean": m1, "cond1_sd": s1, "cond2_mean": m2, "cond2_sd": s2,
            "n": n1, "welch_t": round(t_welch, 6), "welch_df": round(df_welch, 4),
            "welch_p_two_sided": round(p_welch, 6), "paper_p_holm": 0.0181,
        })

    return {"welch_63": (t_welch, df_welch, p_welch), "tab52_rows": rows}


# ============================================================================
# 手順2 実験B：極性割り当ての構造確認と改良案の検証
# ============================================================================
def compute_block_structure_stats(X_clip, Y_clip, X_raw, Y_raw, discard=400):
    """評価区間における 2×2 ブロック占有数・同ブロック割合・点対称残差を計算"""
    Xc = X_clip[:, discard:, :]
    Yc = Y_clip[:, discard:, :]
    Xr = X_raw[:, discard:, :]
    Yr = Y_raw[:, discard:, :]

    # 2×2 ブロックID: bx = (X >= 2), by = (Y >= 2) -> 0:左下, 1:右下, 2:左上, 3:右上
    blk = (Yc >= 2.0).astype(int) * 2 + (Xc >= 2.0).astype(int)  # (T, K, 4)
    blk_s = np.sort(blk, axis=2)
    n_uniq_blk = 1 + np.sum(blk_s[:, :, 1:] != blk_s[:, :, :-1], axis=2)  # (T, K)

    occ_counts = {}
    for k in (1, 2, 3, 4):
        occ_counts[f"blk_count_{k}_pct"] = float(100.0 * np.mean(n_uniq_blk == k))

    same_01 = float(100.0 * np.mean(blk[:, :, 0] == blk[:, :, 1]))
    same_23 = float(100.0 * np.mean(blk[:, :, 2] == blk[:, :, 3]))

    # 点対称残差（クリップ前座標）
    sym_03 = float(np.mean(np.abs(Xr[:, :, 0] + Xr[:, :, 3] - 4.0)
                           + np.abs(Yr[:, :, 0] + Yr[:, :, 3] - 4.0)))
    sym_12 = float(np.mean(np.abs(Xr[:, :, 1] + Xr[:, :, 2] - 4.0)
                           + np.abs(Yr[:, :, 1] + Yr[:, :, 2] - 4.0)))

    return {
        **occ_counts,
        "same_blk_01_pct": same_01,
        "same_blk_23_pct": same_23,
        "sym_residual_03": sym_03,
        "sym_residual_12": sym_12,
    }


def run_expB_polarity(chua_pool):
    print("\n" + "=" * 72)
    print("[実験B] 極性割り当ての構造確認と改良極性案の検証（40試行）")
    print("=" * 72)
    seeds = list(range(100, 140))
    stages, _, _ = build_stages_for_grid(4, 4)
    pol_cur = assign_polarities_current(stages, 4, 4, 4)
    pol_imp = assign_polarities_improved(4)

    Xc_cur, Yc_cur, Xr_cur, Yr_cur = sim_hierarchical_chua(
        chua_pool, seeds, pol_cur, K_sync=3.0, return_raw=True)
    Xc_imp, Yc_imp, Xr_imp, Yr_imp = sim_hierarchical_chua(
        chua_pool, seeds, pol_imp, K_sync=3.0, return_raw=True)

    st_cur = compute_block_structure_stats(Xc_cur, Yc_cur, Xr_cur, Yr_cur)
    st_imp = compute_block_structure_stats(Xc_imp, Yc_imp, Xr_imp, Yr_imp)

    m_cur = compute_metrics_batch(Xc_cur, Yc_cur)
    m_imp = compute_metrics_batch(Xc_imp, Yc_imp)
    s_cur = summarize_metrics(m_cur)
    s_imp = summarize_metrics(m_imp)

    # 検定（4指標をまとめて Holm 補正：mu_I, tau_max, overlap は Welch, var_I は MWU）
    t_mu = stats.ttest_ind(m_imp["mu_I"], m_cur["mu_I"], equal_var=False)
    u_var = stats.mannwhitneyu(m_imp["var_I"], m_cur["var_I"], alternative="two-sided")
    t_tau = stats.ttest_ind(m_imp["tau_max"], m_cur["tau_max"], equal_var=False)
    t_ov = stats.ttest_ind(m_imp["overlap"], m_cur["overlap"], equal_var=False)

    raw_p4 = [float(t_mu.pvalue), float(u_var.pvalue), float(t_tau.pvalue), float(t_ov.pvalue)]
    holm_p4 = holm_adjust(raw_p4)

    for label, st in [("現行極性", st_cur), ("改良極性", st_imp)]:
        print(f"  [{label}] 占有ブロック数割合: 1個={st['blk_count_1_pct']:.2f}%, "
              f"2個={st['blk_count_2_pct']:.2f}%, 3個={st['blk_count_3_pct']:.2f}%, 4個={st['blk_count_4_pct']:.2f}%")
        print(f"             同ブロック割合: (0,1)={st['same_blk_01_pct']:.2f}%, (2,3)={st['same_blk_23_pct']:.2f}% | "
              f"点対称残差: (0,3)={st['sym_residual_03']:.4f}, (1,2)={st['sym_residual_12']:.4f}")

    print(f"  [性能比較] 現行: spd={s_cur['speed_mean']:.3f}, mu_I={s_cur['mu_I_mean']:.2f}±{s_cur['mu_I_sd']:.2f}, "
          f"var_I={s_cur['var_I_mean']:.2f}±{s_cur['var_I_sd']:.2f}, tau_max={s_cur['tau_max_mean']:.2f}±{s_cur['tau_max_sd']:.2f}, "
          f"overlap={s_cur['overlap_mean']:.2f}±{s_cur['overlap_sd']:.2f}%, cov={s_cur['coverage_mean']:.1f}%({s_cur['full_cov_count']}/40)")
    print(f"             改良: spd={s_imp['speed_mean']:.3f}, mu_I={s_imp['mu_I_mean']:.2f}±{s_imp['mu_I_sd']:.2f}, "
          f"var_I={s_imp['var_I_mean']:.2f}±{s_imp['var_I_sd']:.2f}, tau_max={s_imp['tau_max_mean']:.2f}±{s_imp['tau_max_sd']:.2f}, "
          f"overlap={s_imp['overlap_mean']:.2f}±{s_imp['overlap_sd']:.2f}%, cov={s_imp['coverage_mean']:.1f}%({s_imp['full_cov_count']}/40)")
    print(f"  [検定(改良 vs 現行, 4指標Holm)] "
          f"mu_I: p={raw_p4[0]:.4e} (Holm={holm_p4[0]:.4e}), "
          f"var_I(U): p={raw_p4[1]:.4e} (Holm={holm_p4[1]:.4e}), "
          f"tau_max: p={raw_p4[2]:.4e} (Holm={holm_p4[2]:.4e}), "
          f"overlap: p={raw_p4[3]:.4e} (Holm={holm_p4[3]:.4e})")

    # CSV 保存
    struct_rows = [
        {"polarity": "現行極性（表4.1）", **{k: round(v, 4) for k, v in st_cur.items()}},
        {"polarity": "改良極性案",       **{k: round(v, 4) for k, v in st_imp.items()}},
    ]
    with open(os.path.join(RESULTS_DIR, "expB_polarity_structure.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(struct_rows[0].keys()))
        w.writeheader()
        w.writerows(struct_rows)

    cmp_rows = [
        {"method": "提案（現行極性）", **s_cur},
        {"method": "提案（改良極性）", **s_imp},
    ]
    with open(os.path.join(RESULTS_DIR, "expB_polarity_comparison.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cmp_rows[0].keys()))
        w.writeheader()
        w.writerows(cmp_rows)

    stat_rows = [
        {"metric": "mu_I",    "test": "Welch_t", "stat": float(t_mu.statistic),  "p_raw": raw_p4[0], "p_holm": float(holm_p4[0])},
        {"metric": "var_I",   "test": "MWU_U",   "stat": float(u_var.statistic), "p_raw": raw_p4[1], "p_holm": float(holm_p4[1])},
        {"metric": "tau_max", "test": "Welch_t", "stat": float(t_tau.statistic), "p_raw": raw_p4[2], "p_holm": float(holm_p4[2])},
        {"metric": "overlap", "test": "Welch_t", "stat": float(t_ov.statistic),  "p_raw": raw_p4[3], "p_holm": float(holm_p4[3])},
    ]
    with open(os.path.join(RESULTS_DIR, "expB_polarity_tests.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
        w.writeheader()
        w.writerows(stat_rows)

    return {
        "st_cur": st_cur, "st_imp": st_imp,
        "m_cur": m_cur, "m_imp": m_imp,
        "s_cur": s_cur, "s_imp": s_imp,
        "stat_rows": stat_rows,
    }


# ============================================================================
# 手順2 実験C：2×2 ブロック固定 Chua ベースラインの追加と比較表
# ============================================================================
def run_expC_baselines(chua_pool, expB_data):
    print("\n" + "=" * 72)
    print("[実験C] 2×2 ブロック固定 Chua ベースラインの追加と全7方式比較（40試行）")
    print("=" * 72)
    seeds = list(range(100, 140))
    stages, _, _ = build_stages_for_grid(4, 4)
    pol_cur = assign_polarities_current(stages, 4, 4, 4)

    target_spd = expB_data["s_cur"]["speed_mean"]  # 提案手法（現行極性）の実測平均速度（約1.065）
    print(f"  目標平均速度（提案手法実測値）: {target_spd:.4f} cell/τ")

    # 2×2 ブロック固定 Chua の時間倍率を割線法で調整
    bf_mult, bf_spd = tune_block_fixed_chua_speed(chua_pool, seeds, target_speed=target_spd)
    print(f"  ブロック固定 Chua 調整完了: speed_mult={bf_mult:.6f}, 実測平均速度={bf_spd:.4f} cell/τ")

    # 各ベースラインを同一40試行(seed=100..139)で実行
    X_async, Y_async = sim_hierarchical_chua(chua_pool, seeds, pol_cur, K_sync=0.0)
    X_per, Y_per = sim_periodic_patrol(seeds, target_speed=target_spd)
    X_sc, Y_sc, sc_mult, _, _ = sim_single_chua_aniso(chua_pool, seeds, target_speed=target_spd)
    X_bf, Y_bf, _, _ = sim_block_fixed_chua(chua_pool, seeds, speed_mult=bf_mult)
    X_rw, Y_rw = sim_directional_diffusion(seeds, target_speed=target_spd, sigma_theta=1.5)

    m_async = compute_metrics_batch(X_async, Y_async)
    m_per = compute_metrics_batch(X_per, Y_per)
    m_sc = compute_metrics_batch(X_sc, Y_sc)
    m_bf = compute_metrics_batch(X_bf, Y_bf)
    m_rw = compute_metrics_batch(X_rw, Y_rw)

    methods_list = [
        ("提案（現行極性）",     expB_data["m_cur"]),
        ("提案（改良極性）",     expB_data["m_imp"]),
        ("非同期（K_sync=0）",   m_async),
        ("周期巡回（2×2ループ）", m_per),
        ("単一Chua（異方拡大）", m_sc),
        ("2×2ブロック固定Chua",  m_bf),
        ("方向拡散（σθ=1.5）",   m_rw),
    ]

    rows = []
    for name, m in methods_list:
        s = summarize_metrics(m)
        rows.append({"method": name, **s})
        print(f"  {name:18s} | spd={s['speed_mean']:.2f} | mu_I={s['mu_I_mean']:4.2f}±{s['mu_I_sd']:4.2f} | "
              f"var_I={s['var_I_mean']:5.2f}±{s['var_I_sd']:5.2f} | tau_max={s['tau_max_mean']:5.2f}±{s['tau_max_sd']:4.2f} | "
              f"ov={s['overlap_mean']:5.1f}±{s['overlap_sd']:4.1f}% | cov={s['coverage_mean']:5.1f}% ({s['full_cov_count']}/40) | v_cell={s['var_cell']:.2f}")

    # 提案（現行・改良）vs 2×2ブロック固定Chua の検定（参考）
    for label, m_prop in [("現行極性", expB_data["m_cur"]), ("改良極性", expB_data["m_imp"])]:
        p_mu = float(stats.ttest_ind(m_prop["mu_I"], m_bf["mu_I"], equal_var=False).pvalue)
        p_va = float(stats.mannwhitneyu(m_prop["var_I"], m_bf["var_I"], alternative="two-sided").pvalue)
        p_tm = float(stats.ttest_ind(m_prop["tau_max"], m_bf["tau_max"], equal_var=False).pvalue)
        p_ov = float(stats.ttest_ind(m_prop["overlap"], m_bf["overlap"], equal_var=False).pvalue)
        ph = holm_adjust([p_mu, p_va, p_tm, p_ov])
        print(f"  [参考検定: {label} vs ブロック固定Chua (4指標Holm)] "
              f"mu_I={ph[0]:.3e}, var_I(U)={ph[1]:.3e}, tau_max={ph[2]:.3e}, ov={ph[3]:.3e}")

    out_csv = os.path.join(RESULTS_DIR, "expC_baselines_comparison.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    return {
        "rows": rows,
        "target_spd": target_spd,
        "sc_mult": sc_mult,
        "bf_mult": bf_mult,
    }


# ============================================================================
# 手順2 実験D：予測されにくさの簡易評価（300試行，h = 1..40 τ）
# ============================================================================
def sample_unit_vectors(rng, shape):
    """指定形状 (..., 3) の一様ランダム単位ベクトルを生成"""
    v = rng.normal(0.0, 1.0, size=shape)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, 1e-12)


def coords_to_cell(X, Y, N=4):
    ix = np.clip(np.floor(X).astype(int), 0, N - 1)
    iy = np.clip(np.floor(Y).astype(int), 0, N - 1)
    return iy * N + ix


def eval_match_and_chance(cells_true, cells_pert):
    """
    cells_true, cells_pert: 形状 (n_trials, H, R)
    戻り値: (各hの一致率[%], 各hの当てずっぽう水準[%])
    当てずっぽうの水準: 試行 i の本物と試行 (i+1)%n の誤差付きコピーの同時刻一致率
    """
    match_h = 100.0 * np.mean(cells_true == cells_pert, axis=(0, 2))
    pert_shifted = np.roll(cells_pert, shift=-1, axis=0)
    chance_h = 100.0 * np.mean(cells_true == pert_shifted, axis=(0, 2))
    return match_h, chance_h


def run_expD_hierarchical(chua_pool, seeds, polarities, K_sync, eps_list,
                          warmup=1500, h_max=40, steps_per_tau=125, dt=0.008):
    """階層 Chua 系（現行・改良・非同期）の予測一致率を300試行一括計算"""
    n_trials = len(seeds)
    stages, vW, vH = build_stages_for_grid(4, 4)
    num_stages = len(stages)
    R = 4
    speeds = np.array([stg["speed"] for stg in stages])[None, :, None, None]
    pol_b = polarities[None, :, :, None]

    # 初期状態
    S = np.zeros((n_trials, num_stages, R, 3), dtype=float)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        S[i] = chua_pool[rng.integers(0, len(chua_pool), size=(num_stages, R))]

    def deriv(S_c):
        F = chua_deriv_nd(S_c)
        if K_sync > 0.0:
            S_ref = np.mean(pol_b * S_c, axis=2, keepdims=True)
            Sync = K_sync * (pol_b * S_ref - S_c)
            return speeds * (F + Sync)
        return speeds * F

    def rk4_step(S_c):
        k1 = deriv(S_c)
        k2 = deriv(S_c + 0.5 * dt * k1)
        k3 = deriv(S_c + 0.5 * dt * k2)
        k4 = deriv(S_c + dt * k3)
        return S_c + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # 同期引き込みのウォームアップ（1500歩 = 12 τ）
    for _ in range(warmup):
        S = rk4_step(S)

    S0 = S.copy()

    # 本物の軌道を h=1..40 τ 記録
    cells_true = np.zeros((n_trials, h_max, R), dtype=int)
    S_t = S0.copy()
    for h in range(h_max):
        for _ in range(steps_per_tau):
            S_t = rk4_step(S_t)
        cx, cy, _, _ = state_to_hierarchical_xy(S_t, stages, vW, vH, 4, 4, 0.80)
        cells_true[:, h, :] = coords_to_cell(cx, cy)

    # 誤差付きコピー（各 ε）
    out = {}
    for eps in eps_list:
        rng_p = np.random.default_rng(10000 + int(round(eps * 1e6)))
        S_p = S0 + eps * sample_unit_vectors(rng_p, S0.shape)
        cells_pert = np.zeros((n_trials, h_max, R), dtype=int)
        for h in range(h_max):
            for _ in range(steps_per_tau):
                S_p = rk4_step(S_p)
            cx, cy, _, _ = state_to_hierarchical_xy(S_p, stages, vW, vH, 4, 4, 0.80)
            cells_pert[:, h, :] = coords_to_cell(cx, cy)
        out[eps] = eval_match_and_chance(cells_true, cells_pert)
    return out


def run_expD_single_chua(chua_pool, seeds, speed_mult, mode, eps_list,
                         warmup=1500, h_max=40, steps_per_tau=125, dt=0.008):
    """単一 Chua（異方拡大）または 2×2 ブロック固定 Chua の予測一致率"""
    n_trials = len(seeds)
    R = 4
    xmax = float(np.percentile(np.abs(chua_pool[:, 0]), 99.5))
    ymax = float(np.percentile(np.abs(chua_pool[:, 1]), 99.5))

    if mode == "aniso":
        sx, sy = 1.85 / xmax, 1.85 / ymax
        cx_arr = np.full((1, 4), 2.0)
        cy_arr = np.full((1, 4), 2.0)
        x_lo = y_lo = 0.01
        x_hi = y_hi = 3.99
    else:
        sx, sy = 0.95 / xmax, 0.95 / ymax
        cx_arr = np.array([[1.0, 3.0, 1.0, 3.0]])
        cy_arr = np.array([[1.0, 1.0, 3.0, 3.0]])
        x_lo = np.array([[0.01, 2.01, 0.01, 2.01]])
        x_hi = np.array([[1.99, 3.99, 1.99, 3.99]])
        y_lo = np.array([[0.01, 0.01, 2.01, 2.01]])
        y_hi = np.array([[1.99, 1.99, 3.99, 3.99]])

    S = np.zeros((n_trials, R, 3), dtype=float)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        S[i] = chua_pool[rng.integers(0, len(chua_pool), size=R)]

    def rk4_step(S_c):
        k1 = speed_mult * chua_deriv_nd(S_c)
        k2 = speed_mult * chua_deriv_nd(S_c + 0.5 * dt * k1)
        k3 = speed_mult * chua_deriv_nd(S_c + 0.5 * dt * k2)
        k4 = speed_mult * chua_deriv_nd(S_c + dt * k3)
        return S_c + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    for _ in range(warmup):
        S = rk4_step(S)
    S0 = S.copy()

    def to_cells(S_c):
        X = np.clip(cx_arr + S_c[:, :, 0] * sx, x_lo, x_hi)
        Y = np.clip(cy_arr + S_c[:, :, 1] * sy, y_lo, y_hi)
        return coords_to_cell(X, Y)

    cells_true = np.zeros((n_trials, h_max, R), dtype=int)
    S_t = S0.copy()
    for h in range(h_max):
        for _ in range(steps_per_tau):
            S_t = rk4_step(S_t)
        cells_true[:, h, :] = to_cells(S_t)

    out = {}
    for eps in eps_list:
        rng_p = np.random.default_rng(20000 + int(round(eps * 1e6)))
        S_p = S0 + eps * sample_unit_vectors(rng_p, S0.shape)
        cells_pert = np.zeros((n_trials, h_max, R), dtype=int)
        for h in range(h_max):
            for _ in range(steps_per_tau):
                S_p = rk4_step(S_p)
            cells_pert[:, h, :] = to_cells(S_p)
        out[eps] = eval_match_and_chance(cells_true, cells_pert)
    return out


def run_expD_periodic(seeds, target_speed, eps_list, warmup_tau=12.0, h_max=40):
    """周期巡回（位相に ±ε マス単位の誤差）の予測一致率"""
    n_trials = len(seeds)
    R = 4
    origins = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
    phases0 = np.zeros((n_trials, R), dtype=float)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        phases0[i] = (rng.uniform(0.0, 4.0, size=R) + target_speed * warmup_tau) % 4.0

    def phases_to_cells(ph_base, h_vals):
        # ph_base: (T, R), h_vals: (H,)
        s = (ph_base[:, None, :] + target_speed * h_vals[None, :, None]) % 4.0
        lx = np.where(s < 1.0, 0.5 + s,
             np.where(s < 2.0, 1.5,
             np.where(s < 3.0, 1.5 - (s - 2.0), 0.5)))
        ly = np.where(s < 1.0, 0.5,
             np.where(s < 2.0, 0.5 + (s - 1.0),
             np.where(s < 3.0, 1.5, 1.5 - (s - 3.0))))
        X = origins[None, None, :, 0] + lx
        Y = origins[None, None, :, 1] + ly
        return coords_to_cell(X, Y)

    h_vals = np.arange(1, h_max + 1, dtype=float)
    cells_true = phases_to_cells(phases0, h_vals)

    out = {}
    for eps in eps_list:
        rng_p = np.random.default_rng(30000 + int(round(eps * 1e6)))
        signs = rng_p.choice([-1.0, 1.0], size=phases0.shape)
        cells_pert = phases_to_cells((phases0 + eps * signs) % 4.0, h_vals)
        out[eps] = eval_match_and_chance(cells_true, cells_pert)
    return out


def run_expD_prw(seeds, target_speed, sigma_theta=1.5, eps_list=(0.01, 0.0001),
                 warmup=1500, h_max=40, steps_per_tau=125, dt=0.008):
    """方向拡散モデル（同じ初期位置・角度から別乱数列で動かしたコピーとの一致率；ε無関係）"""
    n_trials = len(seeds)
    R = 4
    N = 4
    step_len = target_speed * dt
    sig_step = sigma_theta * math.sqrt(dt)

    # 初期状態 + ウォームアップ（ベクトル化）
    x = np.zeros((n_trials, R), dtype=float)
    y = np.zeros((n_trials, R), dtype=float)
    th = np.zeros((n_trials, R), dtype=float)
    rng_main = np.random.default_rng(40000)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(sd)
        x[i] = rng.uniform(0.1, N - 0.1, size=R)
        y[i] = rng.uniform(0.1, N - 0.1, size=R)
        th[i] = rng.uniform(-math.pi, math.pi, size=R)

    def advance(x_c, y_c, th_c, n_steps, rng_obj):
        for _ in range(n_steps):
            th_c = th_c + rng_obj.normal(0.0, sig_step, size=th_c.shape)
            x_c = x_c + step_len * np.cos(th_c)
            y_c = y_c + step_len * np.sin(th_c)
            m_xl = x_c < 0.01
            x_c = np.where(m_xl, 0.02 - x_c, x_c)
            th_c = np.where(m_xl, math.pi - th_c, th_c)
            m_xh = x_c > N - 0.01
            x_c = np.where(m_xh, 2.0 * (N - 0.01) - x_c, x_c)
            th_c = np.where(m_xh, math.pi - th_c, th_c)
            m_yl = y_c < 0.01
            y_c = np.where(m_yl, 0.02 - y_c, y_c)
            th_c = np.where(m_yl, -th_c, th_c)
            m_yh = y_c > N - 0.01
            y_c = np.where(m_yh, 2.0 * (N - 0.01) - y_c, y_c)
            th_c = np.where(m_yh, -th_c, th_c)
            x_c = np.clip(x_c, 0.01, N - 0.01)
            y_c = np.clip(y_c, 0.01, N - 0.01)
        return x_c, y_c, th_c

    x, y, th = advance(x, y, th, warmup, rng_main)
    x0, y0, th0 = x.copy(), y.copy(), th.copy()

    rng_true = np.random.default_rng(41000)
    rng_copy = np.random.default_rng(42000)
    cells_true = np.zeros((n_trials, h_max, R), dtype=int)
    cells_copy = np.zeros((n_trials, h_max, R), dtype=int)

    xt, yt, tht = x0.copy(), y0.copy(), th0.copy()
    xp, yp, thp = x0.copy(), y0.copy(), th0.copy()
    for h in range(h_max):
        xt, yt, tht = advance(xt, yt, tht, steps_per_tau, rng_true)
        xp, yp, thp = advance(xp, yp, thp, steps_per_tau, rng_copy)
        cells_true[:, h, :] = coords_to_cell(xt, yt)
        cells_copy[:, h, :] = coords_to_cell(xp, yp)

    res = eval_match_and_chance(cells_true, cells_copy)
    return {eps: res for eps in eps_list}


def run_expD_predictability(chua_pool, expC_data):
    print("\n" + "=" * 72)
    print("[実験D] 予測されにくさの簡易評価（300試行, seed=300..599, h=1..40 τ）")
    print("=" * 72)
    seeds = list(range(300, 600))
    eps_list = [0.01, 0.0001]
    stages, _, _ = build_stages_for_grid(4, 4)
    pol_cur = assign_polarities_current(stages, 4, 4, 4)
    pol_imp = assign_polarities_improved(4)

    target_spd = expC_data["target_spd"]
    sc_mult = expC_data["sc_mult"]
    bf_mult = expC_data["bf_mult"]

    results = {}
    t0 = time.time()
    results["提案（現行極性）"] = run_expD_hierarchical(chua_pool, seeds, pol_cur, 3.0, eps_list)
    print(f"  完了: 提案（現行極性） ({time.time()-t0:.1f}s)")
    t1 = time.time()
    results["提案（改良極性）"] = run_expD_hierarchical(chua_pool, seeds, pol_imp, 3.0, eps_list)
    print(f"  完了: 提案（改良極性） ({time.time()-t1:.1f}s)")
    t1 = time.time()
    results["非同期（K_sync=0）"] = run_expD_hierarchical(chua_pool, seeds, pol_cur, 0.0, eps_list)
    print(f"  完了: 非同期 ({time.time()-t1:.1f}s)")
    t1 = time.time()
    results["単一Chua（異方拡大）"] = run_expD_single_chua(chua_pool, seeds, sc_mult, "aniso", eps_list)
    print(f"  完了: 単一Chua（異方拡大） ({time.time()-t1:.1f}s)")
    t1 = time.time()
    results["2×2ブロック固定Chua"] = run_expD_single_chua(chua_pool, seeds, bf_mult, "block", eps_list)
    print(f"  完了: 2×2ブロック固定Chua ({time.time()-t1:.1f}s)")
    t1 = time.time()
    results["周期巡回（2×2ループ）"] = run_expD_periodic(seeds, target_speed=target_spd, eps_list=eps_list)
    results["方向拡散（σθ=1.5）"] = run_expD_prw(seeds, target_speed=target_spd, sigma_theta=1.5, eps_list=eps_list)
    print(f"  完了: 周期巡回・方向拡散 ({time.time()-t1:.1f}s)")

    method_order = [
        "提案（現行極性）",
        "提案（改良極性）",
        "非同期（K_sync=0）",
        "単一Chua（異方拡大）",
        "2×2ブロック固定Chua",
        "周期巡回（2×2ループ）",
        "方向拡散（σθ=1.5）",
    ]

    # 各 ε の全 h=1..40 CSV 保存 & 要約表作成
    summary_rows = []
    for eps in eps_list:
        eps_tag = "0.01" if eps == 0.01 else "0.0001"
        full_csv = os.path.join(RESULTS_DIR, f"expD_predictability_eps{eps_tag}.csv")
        fieldnames = ["h_tau"]
        for m in method_order:
            fieldnames.append(f"{m}_match_pct")
            fieldnames.append(f"{m}_chance_pct")
        with open(full_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for h_idx in range(40):
                row = {"h_tau": h_idx + 1}
                for m in method_order:
                    mh, ch = results[m][eps]
                    row[f"{m}_match_pct"] = round(float(mh[h_idx]), 3)
                    row[f"{m}_chance_pct"] = round(float(ch[h_idx]), 3)
                w.writerow(row)

        print(f"\n  --- ε = {eps_tag} (h=5, 10, 20, 40 τ 一致率[%] / 当てずっぽう水準[%] / 予測可能時間[τ]) ---")
        for m in method_order:
            mh, ch = results[m][eps]
            chance_mean = float(np.mean(ch))
            # 当てずっぽう水準 + 5 ポイント以下になる最初の h (1..40)
            below = np.where(mh <= chance_mean + 5.0)[0]
            h_pred = int(below[0] + 1) if len(below) > 0 else ">40"
            srow = {
                "eps": eps_tag,
                "method": m,
                "h5_pct": round(float(mh[4]), 1),
                "h10_pct": round(float(mh[9]), 1),
                "h20_pct": round(float(mh[19]), 1),
                "h40_pct": round(float(mh[39]), 1),
                "chance_pct": round(chance_mean, 1),
                "h_pred_tau": h_pred,
            }
            summary_rows.append(srow)
            print(f"    {m:18s} | h=5:{srow['h5_pct']:5.1f}% | h=10:{srow['h10_pct']:5.1f}% | "
                  f"h=20:{srow['h20_pct']:5.1f}% | h=40:{srow['h40_pct']:5.1f}% | "
                  f"chance={srow['chance_pct']:4.1f}% | h_pred={str(h_pred):>3s} τ")

    with open(os.path.join(RESULTS_DIR, "expD_summary_table.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # グラフ描画（日本語フォント使用）
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    colors = {
        "提案（現行極性）":     "#1f77b4",
        "提案（改良極性）":     "#17becf",
        "非同期（K_sync=0）":   "#ff7f0e",
        "単一Chua（異方拡大）": "#2ca02c",
        "2×2ブロック固定Chua":  "#9467bd",
        "周期巡回（2×2ループ）": "#d62728",
        "方向拡散（σθ=1.5）":   "#7f7f7f",
    }
    lstyles = {
        "提案（現行極性）":     "-",
        "提案（改良極性）":     "--",
        "非同期（K_sync=0）":   "-.",
        "単一Chua（異方拡大）": "-",
        "2×2ブロック固定Chua":  ":",
        "周期巡回（2×2ループ）": "-",
        "方向拡散（σθ=1.5）":   "--",
    }
    h_axis = np.arange(1, 41)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=200, sharey=True)
    for ax, eps, panel_title in [
        (axes[0], 0.01,   r"(a) 初期状態誤差 $\varepsilon = 0.01$（本表）"),
        (axes[1], 0.0001, r"(b) 初期状態誤差 $\varepsilon = 0.0001$（補助表）"),
    ]:
        for m in method_order:
            mh, ch = results[m][eps]
            ax.plot(h_axis, mh, label=m, color=colors[m], linestyle=lstyles[m], linewidth=1.9)
            ax.axhline(float(np.mean(ch)), color=colors[m], linestyle=":", linewidth=0.9, alpha=0.55)
        ax.set_title(panel_title, fontsize=11.5, pad=6)
        ax.set_xlabel(r"予測先時間 $h$ [正規化時間 $\tau$]（$1\tau = 2.5\ \mathrm{s}$）", fontsize=10)
        ax.set_xlim(1, 40)
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].set_ylabel("同一マス一致率 [%]", fontsize=10.5)
    axes[1].annotate("点線：各方式の当てずっぽう水準\n（ブロック固定系≈25%，全領域系≈6〜9%）",
                     xy=(2.2, 48), fontsize=8.5, color="#333333",
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9.0,
               frameon=True, bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.11, 1, 1])
    fig_path = os.path.join(RESULTS_DIR, "expD_predictability_curves.png")
    fig.savefig(fig_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  図を保存: {fig_path}")

    return {"results": results, "summary_rows": summary_rows}


# ============================================================================
# メイン実行
# ============================================================================
def main():
    t_start = time.time()
    print("Chua サンプル点集合（60,000点）を構築中...")
    chua_pool = build_chua_pool(pool_steps=60000, discard=2000, dt=0.008)

    step0 = run_step0_reproduction(chua_pool)
    step1 = run_step1_stats_check(step0)
    expB = run_expB_polarity(chua_pool)
    expC = run_expC_baselines(chua_pool, expB)
    expD = run_expD_predictability(chua_pool, expC)

    print(f"\n全処理完了（合計経過時間: {time.time() - t_start:.1f} 秒）")


if __name__ == "__main__":
    main()
