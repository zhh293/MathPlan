import numpy as np
import matplotlib.pyplot as plt

L = 338.0
theta_deg = 60.0
phi_deg = 30.0

def spherical_to_cartesian(L, theta_deg, phi_deg):
    th = np.deg2rad(theta_deg)
    ph = np.deg2rad(phi_deg)
    x = L * np.sin(th) * np.cos(ph)
    y = L * np.sin(th) * np.sin(ph)
    z = L * np.cos(th)
    return np.array([x, y, z])

def rotation_to_cartesian(L, theta_deg, phi_deg):
    th = np.deg2rad(theta_deg)
    ph = np.deg2rad(phi_deg)
    Ry = np.array([[ np.cos(th), 0, np.sin(th)],
                   [          0, 1,          0],
                   [-np.sin(th), 0, np.cos(th)]])
    Rz = np.array([[np.cos(ph), -np.sin(ph), 0],
                   [np.sin(ph),  np.cos(ph), 0],
                   [         0,           0, 1]])
    r0 = np.array([0.0, 0.0, L])
    return Rz @ (Ry @ r0)

def safety_check(theta_deg, phi_deg, theta_lim=92.5, phi_lim=92.5):
    return abs(theta_deg) <= theta_lim and abs(phi_deg) <= phi_lim

r1 = spherical_to_cartesian(L, theta_deg, phi_deg)
r2 = rotation_to_cartesian(L, theta_deg, phi_deg)
assert np.allclose(r1, r2, atol=1e-9)

print(f"x={r1[0]:.1f} mm, y={r1[1]:.1f} mm, z={r1[2]:.1f} mm")
print("safe" if safety_check(theta_deg, phi_deg) else "unsafe")

plt.rcParams.update({
    "figure.facecolor": "#f3f4f6",
    "axes.facecolor": "#f3f4f6",
    "axes.edgecolor": "#2c3e50",
    "axes.labelcolor": "#2c3e50",
    "text.color": "#2c3e50",
    "grid.color": "#cfd8dc",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False
})

fig = plt.figure(figsize=(8, 8), dpi=200)
ax = fig.add_subplot(111, projection="3d")
ax.set_box_aspect((1, 1, 1))
lim = L * 1.15
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_zlim(0, lim)
ax.set_xlabel("x (mm)")
ax.set_ylabel("y (mm)")
ax.set_zlabel("z (mm)")
ax.set_title("Unitree G1 Left Arm Pose (Pitch 60°, Yaw 30°)")

ax.quiver(0, 0, 0, L, 0, 0, color="#d32f2f", linewidth=3, arrow_length_ratio=0.06)
ax.quiver(0, 0, 0, 0, L, 0, color="#388e3c", linewidth=3, arrow_length_ratio=0.06)
ax.quiver(0, 0, 0, 0, 0, L, color="#1976d2", linewidth=3, arrow_length_ratio=0.06)
ax.text(L*1.02, 0, 0, "x", color="#d32f2f", fontsize=12, weight="bold")
ax.text(0, L*1.02, 0, "y", color="#388e3c", fontsize=12, weight="bold")
ax.text(0, 0, L*1.02, "z", color="#1976d2", fontsize=12, weight="bold")

ax.quiver(0, 0, 0, r1[0], r1[1], r1[2],
          color="#00d4ff", linewidth=3, arrow_length_ratio=0.06)

ax.plot([0, r1[0]], [0, r1[1]], [0, 0],
        color="#f1c40f", linewidth=2, linestyle="--")
ax.plot([r1[0], r1[0]], [r1[1], r1[1]], [0, r1[2]],
        color="#f1c40f", linewidth=2, linestyle="--")

th = np.deg2rad(theta_deg)
ph = np.deg2rad(phi_deg)

r_arc_theta = L * 0.35
t = np.linspace(0, th, 120)
arc_theta = np.vstack([r_arc_theta*np.sin(t)*np.cos(ph),
                       r_arc_theta*np.sin(t)*np.sin(ph),
                       r_arc_theta*np.cos(t)]).T
ax.plot(arc_theta[:,0], arc_theta[:,1], arc_theta[:,2],
        color="#ff6b6b", linewidth=2)

t2 = np.linspace(0, ph, 120)
rho = L*np.sin(th)
r_arc_phi = rho * 0.45
arc_phi = np.vstack([r_arc_phi*np.cos(t2),
                     r_arc_phi*np.sin(t2),
                     np.zeros_like(t2)]).T
ax.plot(arc_phi[:,0], arc_phi[:,1], arc_phi[:,2],
        color="#6a4c93", linewidth=2)

mid_theta = np.array([r_arc_theta*np.sin(th/2)*np.cos(ph),
                      r_arc_theta*np.sin(th/2)*np.sin(ph),
                      r_arc_theta*np.cos(th/2)])
mid_phi = np.array([r_arc_phi*np.cos(ph/2),
                    r_arc_phi*np.sin(ph/2),
                    0])

ax.text(r1[0]*1.02, r1[1]*1.02, r1[2]*1.02, f"({r1[0]:.1f}, {r1[1]:.1f}, {r1[2]:.1f}) mm",
        color="#2c3e50", fontsize=10)
ax.text(mid_theta[0], mid_theta[1], mid_theta[2], "θ=60°", color="#ff6b6b", fontsize=12)
ax.text(mid_phi[0],   mid_phi[1],   mid_phi[2],   "φ=30°", color="#6a4c93", fontsize=12)

u = np.linspace(0, 2*np.pi, 40)
v = np.linspace(0, np.pi/2, 20)
xs = L*np.outer(np.cos(u), np.sin(v))
ys = L*np.outer(np.sin(u), np.sin(v))
zs = L*np.outer(np.ones_like(u), np.cos(v))
ax.plot_surface(xs, ys, zs, rstride=2, cstride=2,
                color="#9fa8da", alpha=0.04, linewidth=0)

ax.grid(True, alpha=0.35, linewidth=0.6)
plt.tight_layout()
plt.savefig("g1_arm_pose.png", dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")
plt.show()