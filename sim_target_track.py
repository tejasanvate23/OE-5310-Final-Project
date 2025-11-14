# sim_target_track.py — PN target tracking (2D surface vessel)
import numpy as np, math
import matplotlib.pyplot as plt
from pathlib import Path

# --- small utilities ---
def wrap_angle(a):
    return (a + np.pi) % (2*np.pi) - np.pi

# local yaw-rate PI (so we don’t edit control.py)
def yawrate_pi(r_cmd, r_hat, integ, k_pr=1.8, k_ir=0.8, dt=0.05, delta_lim=np.deg2rad(25)):
    err = r_cmd - r_hat
    integ += err*dt
    delta = k_pr*err + k_ir*integ
    return float(np.clip(delta, -delta_lim, delta_lim)), integ

# simple YAML reader reused
def read_config_yaml(path):
    params = {}
    for line in open(path, 'r'):
        line=line.strip()
        if not line or line.startswith("#"): 
            continue
        if ":" in line:
            k, v = line.split(":",1)
            k = k.strip(); v = v.strip()
            if "#" in v: v = v.split("#",1)[0].strip()
            try:
                if v.lower().endswith("deg"):
                    params[k] = float(v[:-3])
                else:
                    params[k] = float(v) if ('.' in v or 'e' in v.lower()) else int(v)
            except:
                params[k] = v
    return params

# imports from our project
from models import step_euler, jacobians, discretize_euler
from observers import kf_predict, kf_update, kf_init, luenberger_init, luenberger_update
from disturbances import apply_rudder_bias, sensor_noise

def main():
    root = Path(__file__).resolve().parent
    cfg = read_config_yaml(root / "config.yaml")

    # vessel
    params = {"u0": cfg["u0"], "T": cfg["T"], "K": cfg["K"]}
    dt = cfg["dt"]; sim_time = cfg["sim_time"]
    delta_limit = math.radians(cfg["delta_limit_deg"])
    sigma = np.array([cfg["sigma_x"], cfg["sigma_y"],
                      math.radians(cfg["sigma_psi_deg"]), math.radians(cfg["sigma_r_deg"])])
    bias = math.radians(cfg["rudder_bias_deg"])
    delay_steps = int(cfg["actuator_delay_steps"])
    observer_mode = str(cfg["observer"]).strip()

    # PN params
    N = 4.0                         # navigation constant
    intercept_range = 5.0           # meters threshold to count “hit”
    # target motion (constant speed & heading)
    tgt_speed = 3.5                 # m/s
    tgt_heading = math.radians(30)  # rad

    # init states
    x = np.array([0.0, 0.0, 0.0, 0.0])   # vehicle [x,y,psi,r]
    xt = np.array([60.0, -15.0])         # target initial position
    vt = np.array([tgt_speed*math.cos(tgt_heading), tgt_speed*math.sin(tgt_heading)])

    # observer linearization (reuse same discrete model as path sim)
    A,B = jacobians(x, 0.0, params)
    Ad,Bd = discretize_euler(A,B,dt)
    H = np.eye(4)
    if observer_mode == "kf":
        x0 = x.copy()
        P0 = np.diag([1.0, 1.0, math.radians(5)**2, math.radians(2)**2])
        Q  = np.diag([1e-3, 1e-3, math.radians(0.5)**2, math.radians(0.2)**2])
        R  = np.diag([sigma[0]**2, sigma[1]**2, sigma[2]**2, sigma[3]**2])
        x_hat, P, Qk, Rk = kf_init(x0, P0, Q, R)
    else:
        x_hat = luenberger_init(x.copy())
        L = np.diag([0.15, 0.15, 0.35, 0.45])

    # sim loop
    Nsteps = int(sim_time/dt)
    delay_buf = [0.0]*delay_steps
    integ = 0.0
    lam_prev = None
    t_arr=[]; veh_xy=[]; tgt_xy=[]; rng_arr=[]
    hit_time = None

    for k in range(Nsteps):
        t_now = k*dt
        # target kinematics
        xt = xt + vt*dt

        # relative geometry
        rel = xt - x[:2]
        rng = float(np.linalg.norm(rel))
        lam = math.atan2(rel[1], rel[0])
        lam_dot = 0.0 if lam_prev is None else wrap_angle(lam - lam_prev)/dt
        lam_prev = lam

        # PN yaw-rate command
        r_cmd = N * lam_dot

        # measurement with noise
        z = sensor_noise(x, sigma)

        # observer (estimate psi, r)
        u_for_obs = delay_buf[0] if delay_buf else 0.0
        if observer_mode == "kf":
            x_pred, P_pred = kf_predict(x_hat, P, Ad, Bd, u_for_obs, Qk)
            x_hat, P = kf_update(x_pred, P_pred, z, H, Rk)
        else:
            x_hat = luenberger_update(x_hat, z, Ad, L, H, Bd, u_for_obs)

        # yaw-rate PI → delta
        delta_cmd, integ = yawrate_pi(r_cmd, x_hat[3], integ, dt=dt, delta_lim=delta_limit)

        # delay + bias
        delay_buf.append(delta_cmd)
        delta_to_apply = delay_buf.pop(0)
        delta_to_apply = apply_rudder_bias(delta_to_apply, bias)

        # plant step
        x = step_euler(x, delta_to_apply, dt, params, rudder_bias=0.0)

        # log
        t_arr.append(t_now); veh_xy.append(x[:2].copy()); tgt_xy.append(xt.copy()); rng_arr.append(rng)

        # intercept?
        if hit_time is None and rng < intercept_range:
            hit_time = t_now
            break  # stop once intercepted

    # plots
    out = root / "out"; out.mkdir(exist_ok=True, parents=True)

    veh_xy = np.array(veh_xy); tgt_xy = np.array(tgt_xy); rng_arr = np.array(rng_arr); t_arr = np.array(t_arr)

    # paths
    fig, ax = plt.subplots(figsize=(6,5))
    ax.plot(veh_xy[:,0], veh_xy[:,1], label="Vehicle")
    ax.plot(tgt_xy[:,0], tgt_xy[:,1], label="Target")
    ax.plot(veh_xy[-1,0], veh_xy[-1,1], 'o')
    ax.plot(tgt_xy[-1,0], tgt_xy[-1,1], 's')
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ttl = "PN Tracking — Intercept" if hit_time is not None else "PN Tracking — No Intercept"
    ax.set_title(ttl)
    ax.legend()
    fig.tight_layout(); fig.savefig(out / "target_paths.png"); plt.close(fig)

    # range over time
    fig2, ax2 = plt.subplots(figsize=(7,3.2))
    ax2.plot(t_arr, rng_arr)
    ax2.set_xlabel("time [s]"); ax2.set_ylabel("range [m]")
    if hit_time is not None:
        ax2.axvline(hit_time, linestyle='--')
        ax2.set_title(f"Range to Target (hit at {hit_time:.2f}s)")
    else:
        ax2.set_title("Range to Target")
    fig2.tight_layout(); fig2.savefig(out / "target_range.png"); plt.close(fig2)

    if hit_time is not None:
        print(f"Intercept achieved at ~{hit_time:.2f} s")
    print("Saved:", out / "target_paths.png", "and", out / "target_range.png")

if __name__ == "__main__":
    main()
