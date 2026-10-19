"""
chaos_sync_suite.py
主要カオスアトラクタ（Thomas, Rossler, Lorenz, Halvorsen）における
2台ロボットの強結合カオス同期シミュレーションと可視化
"""
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. 各カオス系の微分方程式定義 ---
def deriv_thomas(s, b=0.19):
    x, y, z = s
    return np.array([-b * x + np.sin(y),
                     -b * y + np.sin(z),
                     -b * z + np.sin(x)])

def deriv_rossler(s, a=0.165, b=0.2, c=10.0):
    x, y, z = s
    return np.array([-y - z,
                     x + a * y,
                     b + z * (x - c)])

def deriv_lorenz(s, sigma=10.0, rho=28.0, beta=8.0/3.0):
    x, y, z = s
    return np.array([sigma * (y - x),
                     x * (rho - z) - y,
                     x * y - beta * z])

def deriv_halvorsen(s, a=1.89):
    x, y, z = s
    return np.array([-a * x - 4 * y - 4 * z - y**2,
                     -a * y - 4 * z - 4 * x - z**2,
                     -a * z - 4 * x - 4 * y - x**2])

# --- 2. 各カオス系の設定パラメータ ---
CHAOS_CONFIGS = {
    'Thomas': {
        'func': deriv_thomas,
        'init1': np.array([1.5, 0.5, -0.5]),
        'init2': np.array([-2.5, 2.0, 1.5]),
        'K_strong': 1.5,
        'dt': 0.05,
        'steps': 4000,
        'scale_to_m': 0.045, # toioマット (±0.2m) へのスケール
        'desc': 'Fully Symmetric, Bounded & Smooth (High Space Filling)'
    },
    'Rossler': {
        'func': deriv_rossler,
        'init1': np.array([8.0, 8.0, 0.0]),
        'init2': np.array([-8.0, -8.0, 2.0]),
        'K_strong': 0.8,
        'dt': 0.02,
        'steps': 6000,
        'scale_to_m': 0.013,
        'desc': 'Midterm Base System (Donut-shaped Attractor)'
    },
    'Lorenz': {
        'func': deriv_lorenz,
        'init1': np.array([8.0, 8.0, 20.0]),
        'init2': np.array([-8.0, -8.0, 25.0]),
        'K_strong': 5.0,
        'dt': 0.01,
        'steps': 6000,
        'scale_to_m': 0.010,
        'desc': 'Classic Butterfly Attractor (Two lobes)'
    },
    'Halvorsen': {
        'func': deriv_halvorsen,
        'init1': np.array([2.0, 0.0, 0.0]),
        'init2': np.array([-3.0, 2.0, 3.0]),
        'K_strong': 1.2,
        'dt': 0.01,
        'steps': 6000,
        'scale_to_m': 0.020,
        'desc': '3-fold Cyclic Symmetric Attractor'
    }
}

# --- 3. 2台結合系のRK4シミュレーション関数 ---
def run_coupled_sync(func, init1, init2, K, dt, steps):
    s1 = init1.copy().astype(float)
    s2 = init2.copy().astype(float)
    
    t1_hist = np.zeros((steps, 3))
    t2_hist = np.zeros((steps, 3))
    err_hist = np.zeros(steps)
    
    for t in range(steps):
        t1_hist[t] = s1
        t2_hist[t] = s2
        err_hist[t] = np.linalg.norm(s1 - s2)
        
        # 相互結合付き微分関数
        def coupled_deriv(st1, st2):
            d1 = func(st1) + K * (st2 - st1)
            d2 = func(st2) + K * (st1 - st2)
            return d1, d2
        
        # 4次ルンゲクッタ (RK4)
        k1_1, k1_2 = coupled_deriv(s1, s2)
        k2_1, k2_2 = coupled_deriv(s1 + 0.5 * dt * k1_1, s2 + 0.5 * dt * k1_2)
        k3_1, k3_2 = coupled_deriv(s1 + 0.5 * dt * k2_1, s2 + 0.5 * dt * k2_2)
        k4_1, k4_2 = coupled_deriv(s1 + dt * k3_1, s2 + dt * k3_2)
        
        s1 += (dt / 6.0) * (k1_1 + 2 * k2_1 + 2 * k3_1 + k4_1)
        s2 += (dt / 6.0) * (k1_2 + 2 * k2_2 + 2 * k3_2 + k4_2)
        
    return t1_hist, t2_hist, err_hist

# --- 4. 一括実行＆グラフ出力 ---
def execute_benchmark(save_dir):
    print("="*65)
    print("  カオス軌道別 2台ロボット同期シミュレーション実行")
    print("="*65)
    
    fig, axes = plt.subplots(4, 2, figsize=(15, 18))
    plt.subplots_adjust(hspace=0.38, wspace=0.25)
    
    results = {}
    for idx, (name, cfg) in enumerate(CHAOS_CONFIGS.items()):
        dt = cfg['dt']
        steps = cfg['steps']
        K_val = cfg['K_strong']
        t_axis = np.arange(steps) * dt
        
        # 非結合 (K=0) と 強結合 (K=K_strong) の比較
        t1_u, t2_u, err_u = run_coupled_sync(cfg['func'], cfg['init1'], cfg['init2'], K=0.0, dt=dt, steps=steps)
        t1_c, t2_c, err_c = run_coupled_sync(cfg['func'], cfg['init1'], cfg['init2'], K=K_val, dt=dt, steps=steps)
        
        # 1. 軌道プロット (XY平面投影)
        ax_traj = axes[idx, 0]
        ax_traj.plot(t1_c[:, 0], t1_c[:, 1], color='#0088cc', label='Robot 1', alpha=0.5, lw=0.9)
        ax_traj.plot(t2_c[:, 0], t2_c[:, 1], color='#ff0066', linestyle='--', label='Robot 2 (Synchronized)', alpha=0.5, lw=0.9)
        ax_traj.scatter(cfg['init1'][0], cfg['init1'][1], color='blue', s=40, zorder=5, label='Start R1')
        ax_traj.scatter(cfg['init2'][0], cfg['init2'][1], color='red', s=40, zorder=5, label='Start R2')
        ax_traj.set_title(f'[{name}] 2-Robot Trajectory (K={K_val})\n{cfg["desc"]}', fontsize=11, fontweight='bold')
        ax_traj.set_xlabel('X')
        ax_traj.set_ylabel('Y')
        ax_traj.grid(True, alpha=0.3)
        ax_traj.legend(loc='upper right', fontsize=8)
        
        # 2. 同期誤差プロット (対数スケール)
        ax_err = axes[idx, 1]
        ax_err.plot(t_axis, err_u, color='gray', linestyle=':', label='Uncoupled (K=0: Diverges)', alpha=0.7, lw=1.2)
        ax_err.plot(t_axis, err_c, color='#cc0000', label=f'Strong Coupled (K={K_val}: Converges)', lw=1.8)
        ax_err.set_title(f'[{name}] State Synchronization Error ||s1 - s2||', fontsize=11, fontweight='bold')
        ax_err.set_xlabel('Time [s]')
        ax_err.set_ylabel('Euclidean Error (Log Scale)')
        ax_err.set_yscale('log')
        ax_err.grid(True, alpha=0.3)
        ax_err.legend(loc='upper right', fontsize=8)
        
        final_err = err_c[-1]
        is_synced = final_err < 1e-4
        results[name] = {'final_error': final_err, 'synced': is_synced}
        print(f"[{name:10s}] K = {K_val:4.1f} | 最終誤差: {final_err:.2e} | 同期成功: {is_synced}")
    
    out_img = os.path.join(save_dir, 'chaos_sync_comparison.png')
    plt.savefig(out_img, dpi=150, bbox_inches='tight')
    plt.close()
    print("="*65)
    print(f"比較グラフ画像を保存しました: {out_img}")
    return results

if __name__ == '__main__':
    save_path = r'C:\Users\81809\.gemini\antigravity\brain\53878974-31a1-4f28-ba8c-f2fe8dff43bb'
    execute_benchmark(save_path)
