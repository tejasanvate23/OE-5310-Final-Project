import numpy as np
from guidance import segment_proj_and_cte

def cross_track_series(traj_xy, wps):
    """Compute CTE along a path; returns (series, RMS, max|cte|)."""
    cte = []
    wp_i = 0
    for p in traj_xy:
        a, b = wps[wp_i], wps[wp_i+1]
        _, _, _, err, _ = segment_proj_and_cte(p, a, b)
        cte.append(err)
        proj, t, _, _, _ = segment_proj_and_cte(p, a, b)
        if t > 0.99 and wp_i < len(wps)-2:
            wp_i += 1
    cte = np.array(cte)
    return cte, float(np.sqrt(np.mean(cte**2))), float(np.max(np.abs(cte)))
