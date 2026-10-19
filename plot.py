import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# パラメータ
a = 0.2
b = 0.2
c = 5.7
dt = 0.05
steps = 600 # 30 seconds

# 理想的なレスラー方程式のシミュレーション (オイラー法)
ideal_x, ideal_y, ideal_z = [0.0], [0.0], [1.0]

for _ in range(steps):
    x, y, z = ideal_x[-1], ideal_y[-1], ideal_z[-1]
    dx = -y - z
    dy = x + a * y
    dz = b + z * (x - c)
    
    ideal_x.append(x + dx * dt)
    ideal_y.append(y + dy * dt)
    ideal_z.append(z + dz * dt)

# CSVを読み込む
df = pd.read_csv('rossler_log.csv')

# プロットを作成
plt.figure(figsize=(10, 10))

# 理想軌跡をプロット
plt.plot(ideal_x, ideal_y, 'g--', alpha=0.5, label='Ideal Rossler Attractor', linewidth=2)

# ロボットの軌跡をプロット
plt.plot(df['RobotX'], df['RobotY'], 'b-', alpha=0.7, label='Robot Trajectory', linewidth=2)
plt.scatter(df['RobotX'].iloc[0], df['RobotY'].iloc[0], color='blue', marker='o', s=100, label='Robot Start')
plt.scatter(df['RobotX'].iloc[-1], df['RobotY'].iloc[-1], color='red', marker='x', s=100, label='Robot End')

plt.title('Rossler Attractor - Ideal vs Robot Trajectory')
plt.xlabel('X')
plt.ylabel('Y')
plt.grid(True)
plt.legend()
plt.axis('equal')

# 画像として保存
output_path = r'C:\Users\81809\.gemini\antigravity\brain\53878974-31a1-4f28-ba8c-f2fe8dff43bb\scratch\rossler_comparison.png'
os.makedirs(os.path.dirname(output_path), exist_ok=True)
plt.savefig(output_path)
print(f"Saved comparison plot to {output_path}")
