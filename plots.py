import matplotlib.pyplot as plt
import numpy as np

def plot_path(wps, xs, ys, carrots=None, out_path="out/path.png"):
    fig, ax = plt.subplots(figsize=(6,5))
    for i in range(len(wps)-1):
        ax.plot([wps[i][0], wps[i+1][0]],[wps[i][1], wps[i+1][1]], marker='o')
    ax.plot(xs, ys)
    if carrots is not None and len(carrots)>0:
        cxs = [c[0] for c in carrots]; cys = [c[1] for c in carrots]
        ax.plot(cxs, cys, linestyle='--')
    ax.set_aspect('equal', adjustable='box')
    ax.set_title("Path Following (LOS) — Rectangle")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    fig.tight_layout(); fig.savefig(out_path); plt.close(fig)

def plot_timeseries(t, psi, psi_d, r, delta, cte, out_path="out/timeseries.png"):
    # 1) heading vs desired
    fig1, ax1 = plt.subplots(figsize=(7,3.2))
    ax1.plot(t, psi, label="psi")
    ax1.plot(t, psi_d, label="psi_d")
    ax1.set_xlabel("time [s]"); ax1.set_ylabel("heading [rad]"); ax1.set_title("Heading vs Command")
    ax1.legend(); fig1.tight_layout(); fig1.savefig(out_path.replace(".png","_psi.png")); plt.close(fig1)

    # 2) yaw rate
    fig2, ax2 = plt.subplots(figsize=(7,3.2))
    ax2.plot(t, r)
    ax2.set_xlabel("time [s]"); ax2.set_ylabel("r [rad/s]"); ax2.set_title("Yaw rate")
    fig2.tight_layout(); fig2.savefig(out_path.replace(".png","_r.png")); plt.close(fig2)

    # 3) rudder
    fig3, ax3 = plt.subplots(figsize=(7,3.2))
    ax3.plot(t, delta)
    ax3.set_xlabel("time [s]"); ax3.set_ylabel("delta [rad]"); ax3.set_title("Rudder command")
    fig3.tight_layout(); fig3.savefig(out_path.replace(".png","_delta.png")); plt.close(fig3)

    # 4) cross-track error
    fig4, ax4 = plt.subplots(figsize=(7,3.2))
    ax4.plot(t, cte)
    ax4.set_xlabel("time [s]"); ax4.set_ylabel("CTE [m]"); ax4.set_title("Cross-track error")
    fig4.tight_layout(); fig4.savefig(out_path.replace(".png","_cte.png")); plt.close(fig4)
