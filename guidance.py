import numpy as np
import math

def wrap_angle(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def segment_proj_and_cte(p, a, b):
    """Project point p on segment ab; return (proj, t, s, cte, seg_len)."""
    ax, ay = a; bx, by = b; px, py = p
    vx, vy = bx-ax, by-ay
    wx, wy = px-ax, py-ay
    seg_len2 = vx*vx + vy*vy
    if seg_len2 == 0:
        return np.array(a), 0.0, 0.0, 0.0, 0.0
    t = (wx*vx + wy*vy) / seg_len2
    t_clamped = np.clip(t, 0.0, 1.0)
    proj = np.array([ax + t_clamped*vx, ay + t_clamped*vy])
    seg_len = math.sqrt(seg_len2)
    s = t_clamped * seg_len
    # signed cross-track error via 2D cross product
    cross = vx*wy - vy*wx
    cte = cross / (seg_len + 1e-9)
    return proj, t_clamped, s, cte, seg_len

def adaptive_lookahead(L_base, t, L_min=4.0, L_max=None):
    """
    Shrink lookahead as we approach the corner (t -> 1).
    t is the projection fraction on the current segment [0..1].
    """
    if L_max is None:
        L_max = L_base
    L = L_base * (0.6 + 0.4*(1.0 - t))  # 1.0 at start, ~0.6 near corner
    return float(np.clip(L, L_min, L_max))

def los_carrot_across_corner(a, b, c, p, lookahead):
    """
    Carrot that can spill into the NEXT segment (b->c) if s+L > |ab|.
    Returns: carrot, cte_on_ab, seg_len_ab, t_on_ab
    """
    # project p onto ab
    proj, t, s, cte, seg_len = segment_proj_and_cte(p, a, b)
    L_eff = adaptive_lookahead(lookahead, t)  # shrink near corner
    s_carrot = s + L_eff

    # carrot on current segment?
    if s_carrot <= seg_len or c is None:
        # clamp on ab
        t_carrot = np.clip(s_carrot / (seg_len + 1e-9), 0.0, 1.0)
        ax, ay = a; bx, by = b
        carrot = np.array([ax + t_carrot*(bx-ax), ay + t_carrot*(by-ay)])
        return carrot, cte, seg_len, t

    # else spill into next segment b->c
    rem = s_carrot - seg_len
    vx2, vy2 = c[0]-b[0], c[1]-b[1]
    L2 = math.hypot(vx2, vy2) + 1e-9
    t2 = np.clip(rem / L2, 0.0, 1.0)
    carrot = np.array([b[0] + t2*vx2, b[1] + t2*vy2])
    # keep CTE referenced to current segment (stable)
    return carrot, cte, seg_len, t



def waypoint_manager_rectangles():
    """Default rectangle (closed loop)."""
    return [
        np.array([0.0,0.0]),
        np.array([100.0,0.0]),
        np.array([100.0,60.0]),
        np.array([0.0,60.0]),
        np.array([0.0,0.0])
    ]

def los_guidance(p, wps, wp_i, lookahead, wp_accept_radius):
    a, b = wps[wp_i], wps[wp_i+1]
    c = wps[wp_i+2] if (wp_i+2) < len(wps) else None

    carrot, cte, seg_len, t = los_carrot_across_corner(a, b, c, p, lookahead)

    # switch segment a bit earlier so we don’t “stick” to the tip
    if t > 0.92 and wp_i < len(wps)-2:
        wp_i += 1
        a, b = wps[wp_i], wps[wp_i+1]
        c = wps[wp_i+2] if (wp_i+2) < len(wps) else None
        carrot, cte, seg_len, t = los_carrot_across_corner(a, b, c, p, lookahead)

    # desired heading to carrot
    psi_d = math.atan2(carrot[1]-p[1], carrot[0]-p[0])

    # standard waypoint arrival
    if np.linalg.norm(b - p) < wp_accept_radius and wp_i < len(wps)-2:
        wp_i += 1

    return psi_d, wp_i, carrot, cte

