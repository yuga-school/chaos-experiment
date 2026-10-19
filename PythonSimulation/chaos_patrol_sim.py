"""
chaos_patrol_sim.py
結合レスラー系による多ロボット巡回（Idleness評価）の最小プロトタイプ
"""
import numpy as np
import csv, sys, time

# ---------------- パラメータ ----------------
RP = dict(a=0.165, b=0.2, c=10.0, w=1.0)   # phase-coherent領域
R_STATE = 14.0                              # 状態(x,y)の写像スケール
L = 1.0                                     # アリーナ一辺
DT = 0.05


# ---------------- 結合レスラー ----------------
def rhs(S, Kc, alpha, A, Kr, obstacles, rp=RP):
    N = S.shape[0]
    x, y, z = S[:, 0], S[:, 1], S[:, 2]
    dx = -rp["w"] * y - z
    dy = rp["w"] * x + rp["a"] * y
    dz = rp["b"] + z * (x - rp["c"])
    if Kc != 0.0:
        idx = np.arange(N)
        ang = alpha * (idx[:, None] - idx[None, :])      # alpha_ij
        xr = np.cos(ang) * x[None, :] - np.sin(ang) * y[None, :]
        yr = np.sin(ang) * x[None, :] + np.cos(ang) * y[None, :]
        dx += Kc * (A * (xr - x[:, None])).sum(1)
        dy += Kc * (A * (yr - y[:, None])).sum(1)
        dz += Kc * (A * (z[None, :] - z[:, None])).sum(1)
    if Kr != 0.0:
        P = S[:, :2]
        D = P[:, None, :] - P[None, :, :]                 # i - j
        r2 = (D ** 2).sum(2) + 1.0
        np.fill_diagonal(r2, np.inf)
        rep = (D / r2[:, :, None] ** 1.5).sum(1)
        for ob in obstacles:                              # 障害物 = 静的ノード
            d = P - ob[None, :]
            rep += d / ((d ** 2).sum(1, keepdims=True) + 1.0) ** 1.5
        dx += Kr * rep[:, 0]
        dy += Kr * rep[:, 1]
    return np.stack([dx, dy, dz], 1)


def rk4(S, h, *args):
    k1 = rhs(S, *args)
    k2 = rhs(S + 0.5 * h * k1, *args)
    k3 = rhs(S + 0.5 * h * k2, *args)
    k4 = rhs(S + h * k3, *args)
    return S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def to_pos(S):
    return np.clip(L / 2 + S[:, :2] / R_STATE * L / 2, 0, L - 1e-9)


def traj_coupled(N, T, Kc, alpha, topo="all", Kr=0.0, obstacles=(), seed=0,
                 transient=300.0):
    rng = np.random.default_rng(seed)
    S = np.column_stack([rng.uniform(-8, 8, N), rng.uniform(-8, 8, N),
                         rng.uniform(0.0, 5.0, N)])
    if topo == "all":
        A = (np.ones((N, N)) - np.eye(N)) / max(N - 1, 1)
    else:  # ring
        A = np.zeros((N, N))
        for i in range(N):
            A[i, (i + 1) % N] = A[i, (i - 1) % N] = 0.5
    obs = [np.asarray(o, float) * R_STATE / (L / 2) for o in obstacles]  # 位置→状態座標
    args = (Kc, alpha, A, Kr, obs)
    for _ in range(int(transient / DT)):
        S = rk4(S, DT, *args)
    out = np.empty((int(T / DT), N, 2))
    for t in range(out.shape[0]):
        S = rk4(S, DT, *args)
        out[t] = to_pos(S)
    return out


# ---------------- ベースライン ----------------
def traj_random_walk(N, T, v, seed=0, sigma=0.4):
    rng = np.random.default_rng(seed)
    P = rng.uniform(0, L, (N, 2)); th = rng.uniform(0, 2 * np.pi, N)
    out = np.empty((int(T / DT), N, 2))
    for t in range(out.shape[0]):
        th += rng.normal(0, sigma, N)
        P += v * DT * np.column_stack([np.cos(th), np.sin(th)])
        P, th = _reflect(P, th)
        out[t] = P
    return out


def traj_levy(N, T, v, seed=0, mu=1.8, tmin=1.0):
    rng = np.random.default_rng(seed)
    P = rng.uniform(0, L, (N, 2)); th = rng.uniform(0, 2 * np.pi, N)
    left = tmin * (1 - rng.random(N)) ** (-1 / (mu - 1))
    out = np.empty((int(T / DT), N, 2))
    for t in range(out.shape[0]):
        P += v * DT * np.column_stack([np.cos(th), np.sin(th)])
        P, th = _reflect(P, th)
        left -= DT
        e = left <= 0
        if e.any():
            th[e] = rng.uniform(0, 2 * np.pi, e.sum())
            left[e] = tmin * (1 - rng.random(e.sum())) ** (-1 / (mu - 1))
        out[t] = P
    return out


def traj_boustrophedon(N, T, v, seed=0, lanes_total=12):
    """N台が縦帯を分担する往復走査（周期的・決定的な基準）"""
    rng = np.random.default_rng(seed)
    out = np.empty((int(T / DT), N, 2))
    w = L / N
    lane = w / max(lanes_total // N, 1)
    for i in range(N):
        n_l = max(lanes_total // N, 1)
        pts = []
        for k in range(n_l):
            xs = i * w + (k + 0.5) * lane
            ys = (0, L) if k % 2 == 0 else (L, 0)
            pts += [(xs, ys[0]), (xs, ys[1])]
        pts = np.array(pts + pts[::-1][1:-1])           # 往復して周期化
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        s0 = rng.uniform(0, s[-1])
        ss = (s0 + v * DT * np.arange(out.shape[0])) % s[-1]
        out[:, i, 0] = np.interp(ss, s, pts[:, 0])
        out[:, i, 1] = np.interp(ss, s, pts[:, 1])
    return out


def _reflect(P, th):
    for d in range(2):
        lo, hi = P[:, d] < 0, P[:, d] > L
        P[lo, d] *= -1; P[hi, d] = 2 * L - P[hi, d]
        th[lo | hi] = (np.pi - th[lo | hi]) if d == 0 else (-th[lo | hi])
    return np.clip(P, 0, L - 1e-9), th


def mean_speed(traj):
    return np.linalg.norm(np.diff(traj, axis=0), axis=2).mean() / DT


# ---------------- Idleness 評価 ----------------
def evaluate(traj, G=16, blocked=None):
    """traj: (steps, N, 2) in [0,L). 戻り値: 指標dict"""
    steps = traj.shape[0]
    last = np.zeros((G, G))
    ever = np.zeros((G, G), bool)
    free = np.ones((G, G), bool) if blocked is None else ~blocked
    mean_idle = np.empty(steps); max_idle = np.empty(steps); var_idle = np.empty(steps)
    revisits = []
    t_cover = np.nan
    cells = np.minimum((traj / L * G).astype(int), G - 1)
    for t in range(steps):
        cx, cy = cells[t, :, 0], cells[t, :, 1]
        key = np.unique(cx * G + cy)
        kx, ky = key // G, key % G
        gap = t - last[kx, ky]
        revisits.extend(gap[(gap > 1) & ever[kx, ky]].tolist())
        last[kx, ky] = t
        ever[kx, ky] = True
        if np.isnan(t_cover) and ever[free].all():
            t_cover = t * DT
        idle = (t - last)[free]
        mean_idle[t], max_idle[t], var_idle[t] = idle.mean(), idle.max(), idle.var()
    burn = steps // 5                                      # 立ち上がり除外
    rv = np.array(revisits) * DT
    return dict(
        mean_idle=mean_idle[burn:].mean() * DT,
        max_idle_avg=max_idle[burn:].mean() * DT,
        max_idle_worst=max_idle[burn:].max() * DT,
        var_idle=var_idle[burn:].mean() * DT ** 2,
        t_cover=t_cover,
        revisit_cv=(rv.std() / rv.mean()) if len(rv) > 5 else np.nan,  # 周期性ほど小
        visited_frac=ever.mean(),
    )


def phase_order(traj_xy):
    """位置軌跡の中心まわりの位相から Kuramoto 秩序変数 R1, R2 を算出"""
    ph = np.arctan2(traj_xy[..., 1] - L / 2, traj_xy[..., 0] - L / 2)
    R1 = np.abs(np.exp(1j * ph).mean(1)).mean()
    R2 = np.abs(np.exp(2j * ph).mean(1)).mean()
    return R1, R2


# ---------------- 実験 ----------------
def run_experiment(N=3, T=1500.0, seeds=5, Kc_list=(0, 0.02, 0.05, 0.1, 0.2, 0.5),
                   out_csv="results.csv", G=16):
    rows = []
    t0 = time.time()
    for seed in range(seeds):
        ref = traj_coupled(N, T, 0.0, 0.0, seed=seed)
        v = mean_speed(ref)
        base = {
            "random_walk": traj_random_walk(N, T, v, seed),
            "levy": traj_levy(N, T, v, seed),
            "boustrophedon": traj_boustrophedon(N, T, v, seed),
            "independent_chaos(Kc=0)": ref,
        }
        for name, tr in base.items():
            m = evaluate(tr, G); m.update(method=name, Kc=0, alpha=0, seed=seed, R1=np.nan, R2=np.nan)
            rows.append(m)
        for label, alpha in (("sync", 0.0), ("splay", 2 * np.pi / N)):
            for Kc in Kc_list:
                if Kc == 0:
                    continue
                tr = traj_coupled(N, T, Kc, alpha, seed=seed)
                m = evaluate(tr, G)
                m["R1"], m["R2"] = phase_order(tr)
                m.update(method=f"coupled_{label}", Kc=Kc, alpha=alpha, seed=seed)
                rows.append(m)
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", file=sys.stderr)
    keys = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    return rows


def summarize(rows):
    import collections
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["method"], r["Kc"])].append(r)
    print(f"{'method':28s}{'Kc':>6s}{'meanIdle':>10s}{'maxIdle':>10s}{'cover_t':>10s}{'revCV':>8s}{'R1':>6s}{'R2':>6s}")
    for (m, Kc), rs in g.items():
        f = lambda k: np.nanmean([r[k] for r in rs])
        print(f"{m:28s}{Kc:6.2f}{f('mean_idle'):10.1f}{f('max_idle_avg'):10.1f}"
              f"{f('t_cover'):10.1f}{f('revisit_cv'):8.2f}{f('R1'):6.2f}{f('R2'):6.2f}")


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    rows = run_experiment(N=3, T=300.0 if quick else 1500.0,
                          seeds=2 if quick else 10,
                          Kc_list=(0.05, 0.2) if quick else (0.02, 0.05, 0.1, 0.2, 0.5))
    summarize(rows)
