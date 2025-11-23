import numpy as np
import matplotlib.pyplot as plt

D = 10.0
v_avg = 2.0
T = D / v_avg

l1 = 0.30
l2 = 0.30
h_hip = 0.80
h_max = 0.10
L_step = 0.30
T_step = L_step / v_avg
t_s_ratio = 0.20
t_w_ratio = 0.60

def x_body(t):
    s = t / T
    return D * (3 * s**2 - 2 * s**3)

def v_body(t):
    s = t / T
    return D / T * (6 * s - 6 * s**2)

def step_index(t):
    return int(np.floor(t / T_step))

def swing_window(k):
    t0 = k * T_step
    ts = t0 + t_s_ratio * T_step
    tw = t_w_ratio * T_step
    return ts, tw

def x_foot_world(t):
    k = step_index(t)
    x_contact = k * L_step
    ts, tw = swing_window(k)
    if (t >= ts) and (t <= ts + tw):
        u = (t - ts) / tw
        return x_contact + L_step * (3 * u**2 - 2 * u**3)
    return x_contact

def z_foot_world(t):
    k = step_index(t)
    ts, tw = swing_window(k)
    if (t >= ts) and (t <= ts + tw):
        return h_max * np.sin(np.pi * (t - ts) / tw)
    return 0.0

def v_foot_world(t):
    k = step_index(t)
    ts, tw = swing_window(k)
    if (t >= ts) and (t <= ts + tw):
        u = (t - ts) / tw
        return L_step * (6 * u - 6 * u**2) / tw
    return 0.0

def vz_foot_world(t):
    k = step_index(t)
    ts, tw = swing_window(k)
    if (t >= ts) and (t <= ts + tw):
        return h_max * (np.pi / tw) * np.cos(np.pi * (t - ts) / tw)
    return 0.0

def rel_states(t):
    xb = x_body(t)
    xf = x_foot_world(t)
    xr = xb - xf
    zr = h_hip - z_foot_world(t)
    vx = v_body(t) - v_foot_world(t)
    vz = -vz_foot_world(t)
    return xr, zr, vx, vz

def knee_angle(t):
    xr, zr, _, _ = rel_states(t)
    A = (xr**2 + zr**2 - l1**2 - l2**2) / (2 * l1 * l2)
    A = np.clip(A, -1.0, 1.0)
    return np.arccos(A)

def hip_angle(t):
    theta2 = knee_angle(t)
    xr, zr, _, _ = rel_states(t)
    alpha = np.arctan2(zr, xr)
    beta = np.arctan2(l2 * np.sin(theta2), l1 + l2 * np.cos(theta2))
    return alpha - beta

def knee_angular_velocity(t):
    xr, zr, vx, vz = rel_states(t)
    A = (xr**2 + zr**2 - l1**2 - l2**2) / (2 * l1 * l2)
    A = np.clip(A, -0.999999, 0.999999)
    Adot = (2 * xr * vx + 2 * zr * vz) / (2 * l1 * l2)
    return -Adot / np.sqrt(1.0 - A**2)

ts = np.linspace(0.0, T, 2001)
x_b = x_body(ts)
x_f = np.array([x_foot_world(t) for t in ts])
z_f = np.array([z_foot_world(t) for t in ts])
theta2 = np.array([knee_angle(t) for t in ts])
theta1 = np.array([hip_angle(t) for t in ts])
omega2 = np.array([knee_angular_velocity(t) for t in ts])

imax = int(np.argmax(np.abs(omega2)))
t_star = ts[imax]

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

fig = plt.figure(figsize=(12, 9), dpi=200, constrained_layout=True)
gs = fig.add_gridspec(2, 2)
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[1, :])

ax1.plot(ts, x_b, color="#1976d2", linewidth=2, label="body x(t)")
ax1.plot(ts, x_f, color="#d32f2f", linewidth=1.8, label="foot x(t)")
ax1.set_xlabel("time (s)")
ax1.set_ylabel("x (m)")
ax1.set_title("Forward Motion", pad=12)
ax1.grid(True, alpha=0.35)
ax1.legend(loc="upper left")

ax2.plot(ts, z_f, color="#6a4c93", linewidth=2, label="foot z(t)")
ax2.set_xlabel("time (s)")
ax2.set_ylabel("z (m)")
ax2.set_title("Vertical Foot Lift", pad=12)
ax2.grid(True, alpha=0.35)
ax2.legend(loc="upper left")

ax3.plot(ts, np.rad2deg(theta2), color="#00d4ff", linewidth=2, label="knee angle θ2(t)")
ax3.plot(ts, np.rad2deg(omega2), color="#f1c40f", linewidth=2, label="knee angular vel dθ2/dt")
ax3.scatter([t_star], [np.rad2deg(theta2[imax])], color="#00d4ff", s=30)
ax3.scatter([t_star], [np.rad2deg(omega2[imax])], color="#f1c40f", s=30)
ax3.axvline(t_star, color="#2c3e50", linestyle="--", linewidth=1)
ax3.text(t_star, np.rad2deg(omega2[imax])*1.02, f"t*={t_star:.2f}s", color="#2c3e50")
ax3.set_xlabel("time (s)")
ax3.set_ylabel("deg / deg/s")
ax3.set_title("Knee Dynamics", pad=12)
ax3.grid(True, alpha=0.35)
ax3.legend(loc="upper right")

plt.rcParams.update({"axes.titlepad": 12})
plt.savefig("g1_question2_trajectory.png", dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")

xr_star, zr_star, _, _ = rel_states(t_star)
th2 = knee_angle(t_star)
th1 = hip_angle(t_star)
hip = np.array([0.0, 0.0])
knee = hip + np.array([l1 * np.cos(th1), l1 * np.sin(th1)])
foot = knee + np.array([l2 * np.cos(th1 + th2), l2 * np.sin(th1 + th2)])

fig2 = plt.figure(figsize=(6, 6), dpi=200)
ax = fig2.add_subplot(111)
ax.plot([hip[0], knee[0]], [hip[1], knee[1]], color="#1976d2", linewidth=4)
ax.plot([knee[0], foot[0]], [knee[1], foot[1]], color="#d32f2f", linewidth=4)
ax.scatter([hip[0], knee[0], foot[0]], [hip[1], knee[1], foot[1]], color=["#1976d2", "#d32f2f", "#00d4ff"], s=40)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("x (m)")
ax.set_ylabel("z (m)")
ax.set_title("Leg at t* with Max Knee Angular Speed")
ax.grid(True, alpha=0.35)
ax.set_xlim(-0.2, max(foot[0], xr_star) + 0.2)
ax.set_ylim(0.0, max(foot[1], zr_star) + 0.2)
plt.tight_layout()
plt.savefig("g1_question2_leg.png", dpi=300, facecolor=fig2.get_facecolor(), bbox_inches="tight")
plt.show()

print(f"T={T:.2f}s")
print(f"t*={t_star:.3f}s")