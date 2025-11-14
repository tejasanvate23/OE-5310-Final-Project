import numpy as np

# --------- Kalman Filter (discrete) ----------
def kf_predict(x, P, Ad, Bd, u, Q):
    Bd = np.asarray(Bd).reshape(-1)       # <— flatten
    x_pred = Ad @ x + Bd * u
    P_pred = Ad @ P @ Ad.T + Q
    return x_pred, P_pred

def kf_update(x_pred, P_pred, z, H, R):
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)
    y = z - H @ x_pred
    x_upd = x_pred + K @ y
    P_upd = (np.eye(len(P_pred)) - K @ H) @ P_pred
    return x_upd, P_upd

def kf_init(x0, P0, Q, R):
    return x0.copy(), P0.copy(), Q.copy(), R.copy()

# --------- Luenberger (discrete) -------------
def luenberger_init(x0):
    return x0.copy()

def luenberger_update(x_hat, z, Ad, L, H, Bd, u):
    Bd = np.asarray(Bd).reshape(-1)       # <— flatten
    return Ad @ x_hat + Bd*u + L @ (z - H @ x_hat)
