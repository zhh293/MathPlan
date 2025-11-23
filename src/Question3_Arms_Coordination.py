import numpy as np
import matplotlib.pyplot as plt

# Parameters
r = 0.30
T = 4.0
omega = 2 * np.pi / T
L1 = 0.25
L2 = 0.25
psi_deg = 45.0
psi = np.deg2rad(psi_deg)
w_shoulder = 0.40

phi0_deg = 6.0
phi0 = np.deg2rad(phi0_deg)
k_ankle = 0.35

def right_arm_local(t):
    x = r * np.cos(omega * t)
    z = r * np.sin(omega * t)
    y = 0.0
    return np.array([x, y, z])

def left_arm_local(t):
    x = r * np.cos(omega * t)
    z = -r * np.sin(omega * t)
    y = 0.0
    return np.array([x, y, z])

def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0],
                     [np.sin(a),  np.cos(a), 0],
                     [0,          0,         1]])

Rz = rot_z(psi)
p_sh_R = np.array([0.0,  +w_shoulder/2, 1.40])
p_sh_L = np.array([0.0,  -w_shoulder/2, 1.40])

def ik_angles(x, z):
    d2 = x**2 + z**2
    A = (d2 - L1**2 - L2**2) / (2 * L1 * L2)
    A = np.clip(A, -1.0, 1.0)
    theta_e = np.pi - np.arccos(A)
    alpha = np.arctan2(z, x)
    beta = np.arctan2(L2 * np.sin(theta_e), L1 + L2 * np.cos(theta_e))
    theta_s = alpha - beta
    return theta_s, theta_e

def hip_roll_L(t):
    return  phi0 * np.sin(omega * t)

def hip_roll_R(t):
    return -phi0 * np.sin(omega * t)

def ankle_roll_L(t):
    return -k_ankle * phi0 * np.sin(omega * t)

def ankle_roll_R(t):
    return  k_ankle * phi0 * np.sin(omega * t)

ts = np.linspace(0.0, T, 800)

xR = r * np.cos(omega * ts)
zR = r * np.sin(omega * ts)
xL = r * np.cos(omega * ts)
zL = -r * np.sin(omega * ts)

dR = np.sqrt(xR**2 + zR**2)
dL = np.sqrt(xL**2 + zL**2)
reach_R = (np.abs(L1 - L2) - 1e-6 <= dR) & (dR <= L1 + L2 + 1e-6)
reach_L = (np.abs(L1 - L2) - 1e-6 <= dL) & (dL <= L1 + L2 + 1e-6)

theta_s_R = np.zeros_like(ts)
theta_e_R = np.zeros_like(ts)
theta_s_L = np.zeros_like(ts)
theta_e_L = np.zeros_like(ts)
for i, t in enumerate(ts):
    ths, thee = ik_angles(xR[i], zR[i])
    theta_s_R[i] = ths
    theta_e_R[i] = thee
    thsL, theeL = ik_angles(xL[i], zL[i])
    theta_s_L[i] = thsL
    theta_e_L[i] = theeL

pass

lim_shoulder = np.deg2rad(92.5)
lim_elbow_min = 0.0
lim_elbow_max = np.deg2rad(160.0)
valid_R = (np.abs(theta_s_R) <= lim_shoulder) & (theta_e_R >= lim_elbow_min) & (theta_e_R <= lim_elbow_max) & reach_R
valid_L = (np.abs(theta_s_L) <= lim_shoulder) & (theta_e_L >= lim_elbow_min) & (theta_e_L <= lim_elbow_max) & reach_L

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

# 3D world visualization
fig3d = plt.figure(figsize=(9, 9), dpi=220, constrained_layout=True)
ax3d = fig3d.add_subplot(111, projection="3d")
ax3d.set_box_aspect((1,1,1))
lim = r * 1.4
ax3d.set_xlim(-lim, lim)
ax3d.set_ylim(-lim, lim)
ax3d.set_zlim(0, 2.0)
ax3d.set_xlabel("x (m)")
ax3d.set_ylabel("y (m)")
ax3d.set_zlabel("z (m)")
ax3d.set_title(f"Arms Circular Motion with Torso Yaw {psi_deg}°", pad=18)

axis_len_xy = min(0.26, lim*0.75)
axis_len_z  = 1.50
ax3d.quiver(0,0,0, axis_len_xy,0,0, color="#b23b3b", linewidth=1.4, arrow_length_ratio=0.035, alpha=0.65)
ax3d.quiver(0,0,0, 0,axis_len_xy,0, color="#2e7d32", linewidth=1.4, arrow_length_ratio=0.035, alpha=0.65)
ax3d.quiver(0,0,0, 0,0,axis_len_z,  color="#1565c0", linewidth=1.8, arrow_length_ratio=0.035, alpha=0.8)
ax3d.text(axis_len_xy*1.02,0,0,"x-axis", color="#b23b3b")
ax3d.text(0,axis_len_xy*1.02,0,"y-axis", color="#2e7d32")
ax3d.text(0,0,axis_len_z*1.02,"z-axis", color="#1565c0")

PR = np.vstack([right_arm_local(t) for t in ts])
PL = np.vstack([left_arm_local(t) for t in ts])
PRw = (Rz @ PR.T).T + p_sh_R
PLw = (Rz @ PL.T).T + p_sh_L

sin_psi = np.sin(psi)
c1 = 0.45
c2 = 0.40
m_upper = 2.0
m_forearm = 1.5
m_hand = 0.5
m_torso = 20.0
h_base = 1.30
h_amp = 0.02

x1R = L1 * np.cos(theta_s_R)
hR = theta_s_R + theta_e_R
x2R = x1R + L2 * np.cos(hR)

x1L = L1 * np.cos(theta_s_L)
hL = theta_s_L + theta_e_L
x2L = x1L + L2 * np.cos(hL)

y_upper_R = sin_psi * (c1 * x1R)
y_fore_R = sin_psi * (x1R + c2 * L2 * np.cos(hR))
y_hand_R  = sin_psi * x2R

y_upper_L = sin_psi * (c1 * x1L)
y_fore_L = sin_psi * (x1L + c2 * L2 * np.cos(hL))
y_hand_L  = sin_psi * x2L

y_total = (
    m_upper * (y_upper_R + y_upper_L) +
    m_forearm * (y_fore_R + y_fore_L) +
    m_hand * (y_hand_R + y_hand_L)
)
y_com = y_total / (m_torso + 2 * (m_upper + m_forearm + m_hand))
h_com_t = h_base + h_amp * np.sin(omega * ts)
phi_raw = np.clip(y_com / h_com_t, -phi0, phi0)

dt = ts[1] - ts[0]
tau = 0.2
alpha = dt / (tau + dt)
phi_f = np.empty_like(phi_raw)
phi_f[0] = phi_raw[0]
for i in range(1, phi_f.size):
    phi_f[i] = phi_f[i-1] + alpha * (phi_raw[i] - phi_f[i-1])

def rate_limit(arr, max_rate, dt):
    out = np.empty_like(arr)
    out[0] = arr[0]
    limit = max_rate * dt
    for i in range(1, out.size):
        d = arr[i] - out[i-1]
        out[i] = out[i-1] + np.clip(d, -limit, limit)
    return out

phi_rl = rate_limit(phi_f, np.deg2rad(120.0), dt)

hipL = phi_rl
hipR = -phi_rl

swing_factor = 0.25
support_left = np.sin(omega * ts) >= 0.0
ankL_raw = np.where(support_left, -k_ankle * phi_rl, -k_ankle * phi_rl * swing_factor)
ankR_raw = np.where(support_left,  k_ankle * phi_rl * swing_factor,  k_ankle * phi_rl)

tau_ank = 0.10
alpha_ank = dt / (tau_ank + dt)
ankL = np.empty_like(ankL_raw)
ankR = np.empty_like(ankR_raw)
ankL[0] = ankL_raw[0]
ankR[0] = ankR_raw[0]
for i in range(1, ankL.size):
    ankL[i] = ankL[i-1] + alpha_ank * (ankL_raw[i] - ankL[i-1])
    ankR[i] = ankR[i-1] + alpha_ank * (ankR_raw[i] - ankR[i-1])

ax3d.plot(PRw[:,0], PRw[:,1], PRw[:,2], color="#00c4ff", linewidth=2.6, label="Right hand path (cyan)")
ax3d.plot(PLw[:,0], PLw[:,1], PLw[:,2], color="#6a4c93", linewidth=2.6, label="Left hand path (purple)")
ax3d.scatter([p_sh_R[0], p_sh_L[0]], [p_sh_R[1], p_sh_L[1]], [p_sh_R[2], p_sh_L[2]],
             color=["#00c4ff", "#6a4c93"], s=28)
maskR = ~valid_R
maskL = ~valid_L
if np.any(maskR):
    ax3d.scatter(PRw[maskR,0], PRw[maskR,1], PRw[maskR,2], color="#b23b3b", s=10, label="Right invalid")
if np.any(maskL):
    ax3d.scatter(PLw[maskL,0], PLw[maskL,1], PLw[maskL,2], color="#b23b3b", s=10, label="Left invalid")
startR = 0
startL = 0
ax3d.scatter([PRw[startR,0]], [PRw[startR,1]], [PRw[startR,2]], color="#00c4ff", s=40)
ax3d.scatter([PLw[startL,0]], [PLw[startL,1]], [PLw[startL,2]], color="#6a4c93", s=40)
ax3d.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98), frameon=False, title="Legend")
ax3d.grid(True, alpha=0.35, linewidth=0.6)
plt.savefig("g1_question3_arms_world.png", dpi=340, facecolor=fig3d.get_facecolor())

# Signals
fig = plt.figure(figsize=(12,9), dpi=220, constrained_layout=True)
gs = fig.add_gridspec(2,2)
ax1 = fig.add_subplot(gs[0,0])
ax2 = fig.add_subplot(gs[0,1])
ax3 = fig.add_subplot(gs[1,0])
ax4 = fig.add_subplot(gs[1,1])

ax1.plot(ts, xR, color="#1976d2", linewidth=2, label="x_R(t)")
ax1.plot(ts, zR, color="#d32f2f", linewidth=2, label="z_R(t)")
ax1.plot(ts, xL, color="#6a4c93", linewidth=1.8, linestyle="--", label="x_L(t)")
ax1.plot(ts, zL, color="#00d4ff", linewidth=1.8, linestyle="--", label="z_L(t)")
ax1.set_title("Local Circular Trajectories", pad=12)
ax1.set_xlabel("time (s)")
ax1.set_ylabel("meters")
ax1.grid(True, alpha=0.35)
ax1.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)

ax2.plot(ts, np.rad2deg(theta_s_R), color="#1976d2", linewidth=2, label="shoulder pitch R")
ax2.plot(ts, np.rad2deg(theta_e_R), color="#d32f2f", linewidth=2, label="elbow R")
ax2.plot(ts, np.rad2deg(theta_s_L), color="#6a4c93", linewidth=1.8, linestyle="--", label="shoulder pitch L")
ax2.plot(ts, np.rad2deg(theta_e_L), color="#00d4ff", linewidth=1.8, linestyle="--", label="elbow L")
ax2.set_title("Arm Joint Angles", pad=12)
ax2.set_xlabel("time (s)")
ax2.set_ylabel("degrees")
ax2.grid(True, alpha=0.35)
ax2.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)

ax3.plot(ts, np.rad2deg(hipL), color="#6a4c93", linewidth=2, label="hip roll L")
ax3.plot(ts, np.rad2deg(hipR), color="#00d4ff", linewidth=2, label="hip roll R")
ax3.set_title("Hip Roll (COM+LPF+RateLimit)", pad=12)
ax3.set_xlabel("time (s)")
ax3.set_ylabel("degrees")
ax3.grid(True, alpha=0.35)
ax3.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)

ax4.plot(ts, np.rad2deg(ankL), color="#6a4c93", linewidth=2, label="ankle roll L")
ax4.plot(ts, np.rad2deg(ankR), color="#00d4ff", linewidth=2, label="ankle roll R")
ax4.set_title(f"Ankle Roll (k={k_ankle})", pad=12)
ax4.set_xlabel("time (s)")
ax4.set_ylabel("degrees")
ax4.grid(True, alpha=0.35)
ax4.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)

plt.savefig("g1_question3_signals.png", dpi=340, facecolor=fig.get_facecolor(), bbox_inches="tight")

# 2D projections for clarity
fig2d = plt.figure(figsize=(10,4), dpi=280, constrained_layout=True)
ax_top = fig2d.add_subplot(1,2,1)
ax_side = fig2d.add_subplot(1,2,2)
ax_top.plot(PRw[:,0], PRw[:,1], color="#00c4ff", linewidth=2.2, label="Right (top view)")
ax_top.plot(PLw[:,0], PLw[:,1], color="#6a4c93", linewidth=2.2, label="Left (top view)")
if np.any(maskR):
    ax_top.scatter(PRw[maskR,0], PRw[maskR,1], color="#b23b3b", s=10)
if np.any(maskL):
    ax_top.scatter(PLw[maskL,0], PLw[maskL,1], color="#b23b3b", s=10)
ax_top.set_xlabel("x (m)"); ax_top.set_ylabel("y (m)")
ax_top.set_title("Top View (xy)", pad=12)
ax_top.axis("equal"); ax_top.grid(True, alpha=0.35)
ax_top.legend(loc="upper right", frameon=False)

ax_side.plot(PRw[:,0], PRw[:,2], color="#00c4ff", linewidth=2.2, label="Right (side)")
ax_side.plot(PLw[:,0], PLw[:,2], color="#6a4c93", linewidth=2.2, label="Left (side)")
if np.any(maskR):
    ax_side.scatter(PRw[maskR,0], PRw[maskR,2], color="#b23b3b", s=10)
if np.any(maskL):
    ax_side.scatter(PLw[maskL,0], PLw[maskL,2], color="#b23b3b", s=10)
ax_side.set_xlabel("x (m)"); ax_side.set_ylabel("z (m)")
ax_side.set_title("Side View (xz)", pad=12)
ax_side.axis("equal"); ax_side.grid(True, alpha=0.35)
ax_side.legend(loc="upper right", frameon=False)
plt.savefig("g1_question3_projections.png", dpi=340, facecolor=fig2d.get_facecolor())
plt.show()

print(f"Period T={T:.2f}s, yaw={psi_deg}°, radius r={r:.2f}m")
