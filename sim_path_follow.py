import numpy as np, math
from pathlib import Path

# simple YAML reader (no extra deps): key: value per line
def read_config_yaml(path):
    params = {}
    for line in open(path, 'r'):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip(); v = v.strip()
            if "#" in v:
                v = v.split("#", 1)[0].strip()
            try:
                if v.lower().endswith("deg"):
                    params[k] = float(v[:-3])
                else:
                    params[k] = float(v) if ('.' in v or 'e' in v.lower()) else int(v)
            except:
                params[k] = v
    return params

from models import step_euler, jacobians, discretize_euler
from guidance import waypoint_manager_rectangles, los_guidance
from control import heading_pd_gains_via_poles, heading_pd_control
from observers import kf_predict, kf_update, kf_init, luenberger_init, luenberger_update
from disturbances import apply_rudder_bias, sensor_noise
from plots import plot_path, plot_timeseries

def main():
    root = Path(__file__).resolve().parent
    cfg = read_config_yaml(root / "config.yaml")

    params = {"u0": cfg["u0"], "T": cfg["T"], "K": cfg["K"]}
    dt = cfg["dt"]; sim_time = cfg["sim_time"]
    lookahead = cfg["lookahead"]; wp_acc = cfg["wp_accept_radius"]
    zeta = cfg["zeta"]; omega_n = cfg["omega_n"]
    delta_limit = math.radians(cfg["delta_limit_deg"])
    sigma = np.array([cfg["sigma_x"], cfg["sigma_y"],
                      math.radians(cfg["sigma_psi_deg"]), math.radians(cfg["sigma_r_deg"])])
    bias = math.radians(cfg["rudder_bias_deg"])
    delay_steps = int(cfg["actuator_delay_steps"])
    observer_mode = str(cfg["observer"]).strip()

    # waypoints & controller gains
    wps = waypoint_manager_rectangles()
    k1, k2 = heading_pd_gains_via_poles(params["T"], params["K"], zeta, omega_n)

    # initial state
    x = np.array([-10.0, -10.0, math.radians(10.0), 0.0])
    wp_i = 0
    N = int(sim_time / dt)

    # logs
    xs=[]; ys=[]; psis=[]; rs=[]; deltas=[]; psids=[]; carrots=[]; ctes=[]

    # linearization (for observers)
    A, B = jacobians(x, 0.0, params)
    Ad, Bd = discretize_euler(A, B, dt)
    H = np.eye(4)

    if observer_mode == "kf":
        x0 = x.copy()
        P0 = np.diag([1.0, 1.0, math.radians(5)**2, math.radians(2)**2])
        Q  = np.diag([1e-3, 1e-3, math.radians(0.5)**2, math.radians(0.2)**2])
        R  = np.diag([sigma[0]**2, sigma[1]**2, sigma[2]**2, sigma[3]**2])
        x_hat, P, Qk, Rk = kf_init(x0, P0, Q, R)
    else:
        x_hat = luenberger_init(x.copy())
        # simple diagonal gain (fast poles)
        L = np.diag([0.15, 0.15, 0.35, 0.45])

    delay_buf = [0.0] * delay_steps

    for k in range(N):
        # guidance
        psi_d, wp_i, carrot, cte = los_guidance(x[:2], wps, wp_i, lookahead, wp_acc)

        # noisy measurement
        z = sensor_noise(x, sigma)

        # observer
        u_for_obs = delay_buf[0] if delay_buf else 0.0
        if observer_mode == "kf":
            x_pred, P_pred = kf_predict(x_hat, P, Ad, Bd, u_for_obs, Qk)
            x_hat, P = kf_update(x_pred, P_pred, z, H, Rk)
        else:
            x_hat = luenberger_update(x_hat, z, Ad, L, H, Bd, u_for_obs)

        # control
        delta_cmd = heading_pd_control(psi_d, x_hat[2], x_hat[3], k1, k2, delta_limit)

        # delay + bias
        delay_buf.append(delta_cmd)
        delta_to_apply = delay_buf.pop(0)
        delta_to_apply = apply_rudder_bias(delta_to_apply, bias)

        # plant step
        x = step_euler(x, delta_to_apply, dt, params, rudder_bias=0.0)

        # log
        xs.append(x[0]); ys.append(x[1]); psis.append(x[2]); rs.append(x[3])
        deltas.append(delta_to_apply); psids.append(psi_d); carrots.append(carrot); ctes.append(cte)

    xs = np.array(xs); ys = np.array(ys); psis = np.array(psis); rs = np.array(rs)
    deltas = np.array(deltas); psids = np.array(psids); ctes = np.array(ctes)

    out = root / "out"
    out.mkdir(exist_ok=True, parents=True)
    plot_path(wps, xs, ys, carrots=carrots, out_path=str(out / "path_rectangle.png"))
    plot_timeseries(np.arange(len(psis)) * dt, psis, psids, rs, deltas, ctes,
                    out_path=str(out / "timeseries.png"))

    print("Done. Figures saved in", out)

if __name__ == "__main__":
    main()
