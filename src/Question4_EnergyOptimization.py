import numpy as np
import matplotlib.pyplot as plt

E_batt_wh = 864.0

def smooth01(t, T):
    s = t / T
    return 3 * s**2 - 2 * s**3

def smooth_mj(t, T):
    s = t / T
    return 10 * s**3 - 15 * s**4 + 6 * s**5

def ramp_angle(a0, a1, t, T):
    return a0 + (a1 - a0) * smooth01(t, T)

def compute_derivatives(q, dt):
    qdot = np.gradient(q, dt, edge_order=2)
    qddot = np.gradient(qdot, dt, edge_order=2)
    return qdot, qddot

class JointParams:
    def __init__(self, I, c, g_coef, f_c, eta, tau_limit, qdot_limit):
        self.I = I
        self.c = c
        self.g = g_coef
        self.f = f_c
        self.eta = eta
        self.tau_limit = tau_limit
        self.qdot_limit = qdot_limit

def soft_limit(x, limit):
    return limit * np.tanh(x / max(limit, 1e-6))

def joint_power(q, qdot, qddot, prm):
    tau_raw = prm.I * qddot + prm.c * qdot + prm.g * np.sin(q) + prm.f * np.tanh(qdot*10)
    tau = soft_limit(tau_raw, prm.tau_limit)
    qdot_l = soft_limit(qdot, prm.qdot_limit)
    return np.abs(tau * qdot_l) / prm.eta

dt = 0.0025

T1 = 1.5
T2 = 5.0
T3 = 4.0

ts1 = np.arange(0.0, T1 + dt, dt)
ts2 = np.arange(0.0, T2 + dt, dt)
ts3 = np.arange(0.0, T3 + dt, dt)

sp = JointParams(0.05, 0.20, 5.0, 0.30, 0.80, tau_limit=60.0, qdot_limit=6.0)
sy = JointParams(0.04, 0.18, 4.0, 0.25, 0.80, tau_limit=60.0, qdot_limit=6.0)
hp = JointParams(0.15, 0.60, 20.0, 0.50, 0.85, tau_limit=180.0, qdot_limit=8.0)
kn = JointParams(0.12, 0.50, 18.0, 0.50, 0.85, tau_limit=160.0, qdot_limit=8.0)
hr = JointParams(0.12, 0.40, 10.0, 0.40, 0.85, tau_limit=100.0, qdot_limit=6.0)
ar = JointParams(0.08, 0.30, 8.0, 0.35, 0.85, tau_limit=80.0, qdot_limit=6.0)

theta_s_1 = np.deg2rad(ramp_angle(0.0, 60.0, ts1, T1))
phi_s_1 = np.deg2rad(ramp_angle(0.0, 30.0, ts1, T1))
th1_dot, th1_ddot = compute_derivatives(theta_s_1, dt)
ph1_dot, ph1_ddot = compute_derivatives(phi_s_1, dt)
P1_sp = joint_power(theta_s_1, th1_dot, th1_ddot, sp)
P1_sy = joint_power(phi_s_1, ph1_dot, ph1_ddot, sy)

h = 0.338
h_hip = 0.85
L1_leg = 0.50
L2_leg = 0.50
L_step = 0.60
tw_ratio_orig = 0.60
t_s_ratio = 0.20
h_max_orig = 0.10

def x_body(t):
    return 10.0 * smooth01(t, T2)

def v_body(t):
    s = t / T2
    return 10.0 / T2 * (6 * s - 6 * s**2)

def step_index(t):
    return int(np.floor(t / (L_step / 2.0)))

def swing_window(k, T_step, tw_ratio):
    t0 = k * T_step
    ts = t0 + t_s_ratio * T_step
    tw = tw_ratio * T_step
    return ts, tw

def x_foot_world(t, tw_ratio):
    T_step = L_step / 2.0
    k = step_index(t)
    xc = k * L_step / 2.0
    ts, tw = swing_window(k, T_step, tw_ratio)
    if (t >= ts) and (t <= ts + tw):
        return xc + (L_step / 2.0) * smooth01(t - ts, tw)
    return xc

def z_foot_world(t, tw_ratio, h_max):
    T_step = L_step / 2.0
    k = step_index(t)
    ts, tw = swing_window(k, T_step, tw_ratio)
    if (t >= ts) and (t <= ts + tw):
        return h_max * np.sin(np.pi * (t - ts) / tw)
    return 0.0

def rel_states(t, tw_ratio, h_max):
    xb = x_body(t)
    xf = x_foot_world(t, tw_ratio)
    xr = xb - xf
    zf = z_foot_world(t, tw_ratio, h_max)
    zr = h_hip - zf
    vx = v_body(t)
    vf = 0.0
    vzf = 0.0
    return xr, zr

def knee_angle(t, tw_ratio, h_max):
    xr, zr = rel_states(t, tw_ratio, h_max)
    A = (xr**2 + zr**2 - L1_leg**2 - L2_leg**2) / (2 * L1_leg * L2_leg)
    A = np.clip(A, -1.0, 1.0)
    return np.arccos(A)

def hip_angle(t, tw_ratio, h_max):
    th2 = knee_angle(t, tw_ratio, h_max)
    xr, zr = rel_states(t, tw_ratio, h_max)
    alpha = np.arctan2(zr, xr)
    beta = np.arctan2(L2_leg * np.sin(th2), L1_leg + L2_leg * np.cos(th2))
    return alpha - beta

theta2_orig = np.array([knee_angle(t, tw_ratio_orig, h_max_orig) for t in ts2])
theta1_orig = np.array([hip_angle(t, tw_ratio_orig, h_max_orig) for t in ts2])
th2_dot, th2_ddot = compute_derivatives(theta2_orig, dt)
th1_dot, th1_ddot = compute_derivatives(theta1_orig, dt)
P2_kn = joint_power(theta2_orig, th2_dot, th2_ddot, kn)
P2_hp = joint_power(theta1_orig, th1_dot, th1_ddot, hp)

omega3 = 2 * np.pi / T3
R_arm = 0.30
def arm_circle_xz_right(t):
    return R_arm * np.cos(omega3 * t), R_arm * np.sin(omega3 * t)

def arm_circle_xz_left(t):
    return R_arm * np.cos(omega3 * t), -R_arm * np.sin(omega3 * t)

def ik_arm_angles(x, z):
    d2 = x**2 + z**2
    A = (d2 - L1_leg**2 - L2_leg**2) / (2 * L1_leg * L2_leg)
    A = np.clip(A, -1.0, 1.0)
    theta_e = np.pi - np.arccos(A)
    alpha = np.arctan2(z, x)
    beta = np.arctan2(L2_leg * np.sin(theta_e), L1_leg + L2_leg * np.cos(theta_e))
    theta_s = alpha - beta
    return theta_s, theta_e

theta_s_R = np.zeros_like(ts3)
theta_e_R = np.zeros_like(ts3)
theta_s_L = np.zeros_like(ts3)
theta_e_L = np.zeros_like(ts3)
for i, t in enumerate(ts3):
    xR, zR = arm_circle_xz_right(t)
    xL, zL = arm_circle_xz_left(t)
    ths, the = ik_arm_angles(xR, zR)
    thsL, theL = ik_arm_angles(xL, zL)
    theta_s_R[i] = ths
    theta_e_R[i] = the
    theta_s_L[i] = thsL
    theta_e_L[i] = theL

thsR_dot, thsR_ddot = compute_derivatives(theta_s_R, dt)
theR_dot, theR_ddot = compute_derivatives(theta_e_R, dt)
thsL_dot, thsL_ddot = compute_derivatives(theta_s_L, dt)
theL_dot, theL_ddot = compute_derivatives(theta_e_L, dt)

P3_sp_R = joint_power(theta_s_R, thsR_dot, thsR_ddot, sp)
P3_el_R = joint_power(theta_e_R, theR_dot, theR_ddot, sp)
P3_sp_L = joint_power(theta_s_L, thsL_dot, thsL_ddot, sp)
P3_el_L = joint_power(theta_e_L, theL_dot, theL_ddot, sp)

psi_deg = 45.0
psi = np.deg2rad(psi_deg)
sin_psi = np.sin(psi)
c1 = 0.45
c2 = 0.40
m_upper = 2.0
m_forearm = 1.5
m_hand = 0.5
m_torso = 20.0
h_base = 1.30
h_amp = 0.02
phi0 = np.deg2rad(6.0)
k_ankle = 0.35

x1R = L1_leg * np.cos(theta_s_R)
hR = theta_s_R + theta_e_R
x2R = x1R + L2_leg * np.cos(hR)

x1L = L1_leg * np.cos(theta_s_L)
hL = theta_s_L + theta_e_L
x2L = x1L + L2_leg * np.cos(hL)

y_upper_R = sin_psi * (c1 * x1R)
y_fore_R = sin_psi * (x1R + c2 * L2_leg * np.cos(hR))
y_hand_R  = sin_psi * x2R

y_upper_L = sin_psi * (c1 * x1L)
y_fore_L = sin_psi * (x1L + c2 * L2_leg * np.cos(hL))
y_hand_L  = sin_psi * x2L

y_total = (
    m_upper * (y_upper_R + y_upper_L) +
    m_forearm * (y_fore_R + y_fore_L) +
    m_hand * (y_hand_R + y_hand_L)
)
y_com = y_total / (m_torso + 2 * (m_upper + m_forearm + m_hand))
h_com_t = h_base + h_amp * np.sin(omega3 * ts3)
phi_raw = np.clip(y_com / h_com_t, -phi0, phi0)

dt3 = ts3[1] - ts3[0]
tau = 0.2
alpha = dt3 / (tau + dt3)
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

phi_rl = rate_limit(phi_f, np.deg2rad(120.0), dt3)
hip_roll_L = phi_rl
hip_roll_R = -phi_rl

swing_factor = 0.25
support_left = np.sin(omega3 * ts3) >= 0.0
ankL_raw = np.where(support_left, -k_ankle * phi_rl, -k_ankle * phi_rl * swing_factor)
ankR_raw = np.where(support_left,  k_ankle * phi_rl * swing_factor,  k_ankle * phi_rl)

tau_ank = 0.10
alpha_ank = dt3 / (tau_ank + dt3)
ankle_roll_L = np.empty_like(ankL_raw)
ankle_roll_R = np.empty_like(ankR_raw)
ankle_roll_L[0] = ankL_raw[0]
ankle_roll_R[0] = ankR_raw[0]
for i in range(1, ankle_roll_L.size):
    ankle_roll_L[i] = ankle_roll_L[i-1] + alpha_ank * (ankL_raw[i] - ankle_roll_L[i-1])
    ankle_roll_R[i] = ankle_roll_R[i-1] + alpha_ank * (ankR_raw[i] - ankle_roll_R[i-1])

hrL_dot, hrL_ddot = compute_derivatives(hip_roll_L, dt)
hrR_dot, hrR_ddot = compute_derivatives(hip_roll_R, dt)
arL_dot, arL_ddot = compute_derivatives(ankle_roll_L, dt)
arR_dot, arR_ddot = compute_derivatives(ankle_roll_R, dt)

P3_hr_L = joint_power(hip_roll_L, hrL_dot, hrL_ddot, hr)
P3_hr_R = joint_power(hip_roll_R, hrR_dot, hrR_ddot, hr)
P3_ar_L = joint_power(ankle_roll_L, arL_dot, arL_ddot, ar)
P3_ar_R = joint_power(ankle_roll_R, arR_dot, arR_ddot, ar)

P1_total = P1_sp + P1_sy
P2_total = P2_kn + P2_hp
P3_total = P3_sp_R + P3_el_R + P3_sp_L + P3_el_L + P3_hr_L + P3_hr_R + P3_ar_L + P3_ar_R

E1_J = np.trapz(P1_total, ts1)
E2_J = np.trapz(P2_total, ts2)
E3_J = np.trapz(P3_total, ts3)
E_orig_wh = (E1_J + E2_J + E3_J) / 3600.0

tw_ratio_opt = 0.80
h_max_opt = 0.06
def x_foot_world_opt(t):
    T_step = L_step / 2.0
    k = step_index(t)
    xc = k * L_step / 2.0
    ts, tw = swing_window(k, T_step, tw_ratio_opt)
    if (t >= ts) and (t <= ts + tw):
        return xc + (L_step / 2.0) * smooth_mj(t - ts, tw)
    return xc
def rel_states_opt(t):
    xb = x_body(t)
    xf = x_foot_world_opt(t)
    xr = xb - xf
    zf = z_foot_world(t, tw_ratio_opt, h_max_opt)
    zr = h_hip - zf
    return xr, zr

def knee_angle_opt(t):
    xr, zr = rel_states_opt(t)
    A = (xr**2 + zr**2 - L1_leg**2 - L2_leg**2) / (2 * L1_leg * L2_leg)
    A = np.clip(A, -1.0, 1.0)
    return np.arccos(A)

def hip_angle_opt(t):
    th2 = knee_angle_opt(t)
    xr, zr = rel_states_opt(t)
    alpha = np.arctan2(zr, xr)
    beta = np.arctan2(L2_leg * np.sin(th2), L1_leg + L2_leg * np.cos(th2))
    return alpha - beta

theta2_opt = np.array([knee_angle_opt(t) for t in ts2])
theta1_opt = np.array([hip_angle_opt(t) for t in ts2])
th2o_dot, th2o_ddot = compute_derivatives(theta2_opt, dt)
th1o_dot, th1o_ddot = compute_derivatives(theta1_opt, dt)
P2_kn_opt = joint_power(theta2_opt, th2o_dot, th2o_ddot, kn)
P2_hp_opt = joint_power(theta1_opt, th1o_dot, th1o_ddot, hp)

k_ankle_opt = 0.28
phi_rl_opt = 0.80 * phi_rl
hip_roll_L_opt = phi_rl_opt
hip_roll_R_opt = -phi_rl_opt
ankL_opt_raw = np.where(support_left, -k_ankle_opt * phi_rl_opt, -k_ankle_opt * phi_rl_opt * swing_factor)
ankR_opt_raw = np.where(support_left,  k_ankle_opt * phi_rl_opt * swing_factor,  k_ankle_opt * phi_rl_opt)
ankle_roll_L_opt = np.empty_like(ankL_opt_raw)
ankle_roll_R_opt = np.empty_like(ankR_opt_raw)
ankle_roll_L_opt[0] = ankL_opt_raw[0]
ankle_roll_R_opt[0] = ankR_opt_raw[0]
for i in range(1, ankle_roll_L_opt.size):
    ankle_roll_L_opt[i] = ankle_roll_L_opt[i-1] + alpha_ank * (ankL_opt_raw[i] - ankle_roll_L_opt[i-1])
    ankle_roll_R_opt[i] = ankle_roll_R_opt[i-1] + alpha_ank * (ankR_opt_raw[i] - ankle_roll_R_opt[i-1])

hrLo_dot, hrLo_ddot = compute_derivatives(hip_roll_L_opt, dt)
hrRo_dot, hrRo_ddot = compute_derivatives(hip_roll_R_opt, dt)
arLo_dot, arLo_ddot = compute_derivatives(ankle_roll_L_opt, dt)
arRo_dot, arRo_ddot = compute_derivatives(ankle_roll_R_opt, dt)

P3_hr_L_opt = joint_power(hip_roll_L_opt, hrLo_dot, hrLo_ddot, hr)
P3_hr_R_opt = joint_power(hip_roll_R_opt, hrRo_dot, hrRo_ddot, hr)
P3_ar_L_opt = joint_power(ankle_roll_L_opt, arLo_dot, arLo_ddot, ar)
P3_ar_R_opt = joint_power(ankle_roll_R_opt, arRo_dot, arRo_ddot, ar)

P3_total_opt = P3_sp_R + P3_el_R + P3_sp_L + P3_el_L + P3_hr_L_opt + P3_hr_R_opt + P3_ar_L_opt + P3_ar_R_opt
P2_total_opt = P2_kn_opt + P2_hp_opt
P1_total_opt = P1_total

E1o_J = np.trapz(P1_total_opt, ts1)
E2o_J = np.trapz(P2_total_opt, ts2)
E3o_J = np.trapz(P3_total_opt, ts3)
E_opt_wh = (E1o_J + E2o_J + E3o_J) / 3600.0

gamma_orig = E_orig_wh / E_batt_wh
gamma_opt = E_opt_wh / E_batt_wh
delta_E_wh = E_orig_wh - E_opt_wh
YE = delta_E_wh / E_orig_wh * 100.0

ts = np.concatenate([ts1, ts2 + ts1[-1], ts3 + ts1[-1] + ts2[-1]])
P_total_orig = np.concatenate([P1_total, P2_total, P3_total])
P_total_opt = np.concatenate([P1_total_opt, P2_total_opt, P3_total_opt])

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

fig = plt.figure(figsize=(12, 8), dpi=220, constrained_layout=True)
ax1 = fig.add_subplot(2,1,1)
ax2 = fig.add_subplot(2,1,2)

ax1.plot(ts, P_total_orig, color="#b23b3b", linewidth=2.2, label="total power (orig)")
ax1.plot(ts, P_total_opt, color="#1565c0", linewidth=2.2, label="total power (opt)")
ax1.set_title("Total Power vs Time", pad=12)
ax1.set_xlabel("time (s)")
ax1.set_ylabel("power (W)")
ax1.grid(True, alpha=0.35)
ax1.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)

# phase bands
t1_end = ts1[-1]
t2_end = t1_end + ts2[-1]
ax1.axvspan(0, t1_end, color="#b23b3b", alpha=0.06, label="Phase1")
ax1.axvspan(t1_end, t2_end, color="#2e7d32", alpha=0.06, label="Phase2")
ax1.axvspan(t2_end, ts[-1], color="#6a4c93", alpha=0.06, label="Phase3")
ax1.text(t1_end/2, ax1.get_ylim()[1]*0.92, "Phase1", color="#b23b3b")
ax1.text((t1_end+t2_end)/2, ax1.get_ylim()[1]*0.92, "Phase2", color="#2e7d32")
ax1.text((t2_end+ts[-1])/2, ax1.get_ylim()[1]*0.92, "Phase3", color="#6a4c93")

labels = ["Phase1", "Phase2", "Phase3"]
orig = np.array([E1_J, E2_J, E3_J]) / 3600.0
opt = np.array([E1o_J, E2o_J, E3o_J]) / 3600.0
idx = np.arange(len(labels))
width = 0.35
ax2.bar(idx - width/2, orig, width=width, color="#b23b3b", label="orig")
ax2.bar(idx + width/2, opt, width=width, color="#1565c0", label="opt")
ax2.set_xticks(idx)
ax2.set_xticklabels(labels)
ax2.set_ylabel("energy (Wh)")
ax2.set_title("Energy by Phase", pad=12)
ax2.grid(True, axis="y", alpha=0.35)
ax2.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)

plt.savefig("g1_question4_energy.png", dpi=340, facecolor=fig.get_facecolor())
plt.show()

print(f"E_orig={E_orig_wh:.2f} Wh, E_opt={E_opt_wh:.2f} Wh, saving={delta_E_wh:.2f} Wh ({YE:.1f}%)")
print(f"gamma_orig={gamma_orig:.3f}, gamma_opt={gamma_opt:.3f}")

# Breakdown figure
fig_b = plt.figure(figsize=(12,6), dpi=320, constrained_layout=True)
axb = fig_b.add_subplot(111)
groups = [
    ("hip+knee", (E2_J/3600.0, E2o_J/3600.0)),
    ("arms", ((np.trapz(P3_sp_R+P3_el_R+P3_sp_L+P3_el_L, ts3)/3600.0),
               (np.trapz(P3_sp_R+P3_el_R+P3_sp_L+P3_el_L, ts3)/3600.0))),
    ("rolls", ((np.trapz(P3_hr_L+P3_hr_R+P3_ar_L+P3_ar_R, ts3)/3600.0),
               (np.trapz(P3_hr_L_opt+P3_hr_R_opt+P3_ar_L_opt+P3_ar_R_opt, ts3)/3600.0)))
]
labels_b = [g[0] for g in groups]
orig_b = [g[1][0] for g in groups]
opt_b  = [g[1][1] for g in groups]
idx_b = np.arange(len(labels_b))
width_b = 0.35
axb.bar(idx_b - width_b/2, orig_b, width=width_b, color="#b23b3b", label="orig")
axb.bar(idx_b + width_b/2, opt_b,  width=width_b, color="#1565c0", label="opt")
axb.set_xticks(idx_b)
axb.set_xticklabels(labels_b)
axb.set_ylabel("energy (Wh)")
axb.set_title("Energy Breakdown by Group", pad=12)
axb.grid(True, axis="y", alpha=0.35)
axb.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False)
for i,(o,p) in enumerate(zip(orig_b, opt_b)):
    axb.text(i-0.18, o*1.02, f"{o:.2f}", color="#b23b3b", fontsize=9)
    axb.text(i+0.02, p*1.02, f"{p:.2f}", color="#1565c0", fontsize=9)
plt.savefig("g1_question4_energy_breakdown.png", dpi=340, facecolor=fig_b.get_facecolor())
