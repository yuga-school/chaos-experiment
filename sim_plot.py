import numpy as np
import matplotlib.pyplot as plt
import os

def simulate_robot(steps=2000, dt=0.05):
    # Parameters exactly as in rossler.cs
    a, b, c = 0.2, 0.2, 5.7
    matScale = 30.0
    kw = 40.0
    
    # Start at center (0,0 mathematically), angle 270 (UP)
    cube_x = 250.0
    cube_y = 250.0
    theta_rad = np.radians(270.0)
    z = 1.0
    
    xs, ys = [], []
    
    for _ in range(steps):
        x_val = (cube_x - 250.0) / matScale
        y_val = (cube_y - 250.0) / matScale
        
        z = max(0.0, min(40.0, z))
        
        f = -y_val - z
        g = x_val + a * y_val
        dz = b + z * (x_val - c)
        
        h = f * np.cos(theta_rad) + g * np.sin(theta_rad)
        I = -f * np.sin(theta_rad) + g * np.cos(theta_rad)
        
        v_math = np.sqrt(f**2 + g**2 + 1e-6)
        
        dx_dt = f
        dy_dt = g
        df = -dy_dt - dz
        dg = dx_dt + a * dy_dt
        
        w_ff = (f * dg - g * df) / (f**2 + g**2 + 1e-6)
        
        # Exact logic from rossler.cs
        kv = matScale / 2.5
        v = kv * h
        w = (w_ff * 5.32) + kw * I
        
        left = v + w
        right = v - w
        
        maxSpeed = max(abs(left), abs(right))
        if maxSpeed > 115.0:
            left = left * (115.0 / maxSpeed)
            right = right * (115.0 / maxSpeed)
            
        # Kinematics
        v_phys = (left + right) / 2.0 * 2.5
        w_phys = (left - right) / 2.0 * 2.5 / (26.6 / 2.0)
        
        cube_x += v_phys * np.cos(theta_rad) * dt
        cube_y += v_phys * np.sin(theta_rad) * dt
        theta_rad += w_phys * dt
        
        # MAGIC FIX: actual_dt_math
        actual_dt_math = max(0.0, h / v_math) * dt
        z += dz * actual_dt_math
        
        xs.append(x_val)
        ys.append(y_val)
        
    return xs, ys

# Ideal Rossler
ideal_x, ideal_y, ideal_z = [0.0], [0.0], [1.0]
a, b, c = 0.2, 0.2, 5.7
for _ in range(600):
    x, y, z = ideal_x[-1], ideal_y[-1], ideal_z[-1]
    ideal_x.append(x + (-y - z) * 0.05)
    ideal_y.append(y + (x + a * y) * 0.05)
    ideal_z.append(z + (b + z * (x - c)) * 0.05)

rx, ry = simulate_robot()

plt.figure(figsize=(8, 8))
plt.plot(ideal_x, ideal_y, 'g--', label='Ideal (600 steps)', linewidth=2)
plt.plot(rx, ry, 'b-', label='Robot Trajectory (2000 steps, waits for turning)', alpha=0.7, linewidth=2)
plt.scatter(rx[0], ry[0], c='blue', s=100, label='Start', zorder=5)
plt.title('Perfect Sync with Turning Wait (actual_dt_math)')
plt.xlabel('X'); plt.ylabel('Y')
plt.legend()
plt.axis('equal')
plt.grid(True)

output_path = r'C:\Users\81809\.gemini\antigravity\brain\53878974-31a1-4f28-ba8c-f2fe8dff43bb\scratch\rossler_sim_comparison.png'
plt.savefig(output_path)
print("Saved plot.")
