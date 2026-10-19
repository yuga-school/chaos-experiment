import pandas as pd
import matplotlib.pyplot as plt

# サイバーパンク風のダークテーマ設定
plt.style.use("dark_background")

csv_file = "rossler_log.csv"
try:
    df = pd.read_csv(csv_file)
except FileNotFoundError:
    print(f"Error: {csv_file} not found.")
    exit(1)

fig, ax = plt.subplots(figsize=(12, 10))
fig.patch.set_facecolor('#0a0a12')
ax.set_facecolor('#0a0a12')

def plot_neon_line(x, y, color, label):
    # メインの線
    ax.plot(x, y, color=color, linewidth=2.5, label=label, zorder=3)
    # ネオンのグロー（発光）エフェクト
    for lw in [4, 7, 10]:
        ax.plot(x, y, color=color, linewidth=lw, alpha=0.15, zorder=2)

# ロボット軌跡をプロット
plot_neon_line(df['RobotX'], df['RobotY'], '#00f3ff', 'toio Robot Trajectory')

# グリッドや軸の装飾
ax.grid(color='#222233', linestyle='--', linewidth=1, zorder=1)
ax.spines['bottom'].set_color('#444455')
ax.spines['left'].set_color('#444455')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(colors='#888899', labelsize=12)

plt.title('toio Robot Kinematics vs Rössler Attractor', color='white', fontsize=20, pad=20, fontweight='bold')
plt.legend(facecolor='#11111a', edgecolor='#333344', labelcolor='white', fontsize=14, loc='upper right')

plt.tight_layout()
plt.savefig("rossler_comparison.png", dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
print("Beautiful plot saved to rossler_comparison.png")
