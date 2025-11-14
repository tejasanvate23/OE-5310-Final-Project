import numpy as np
import math

def wrap_angle(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def heading_pd_gains_via_poles(T, K, zeta, omega_n):
    """
    From desired 2nd-order error dynamics:
    k1 = (T/K) * omega_n^2
    k2 = (T/K) * (2*zeta*omega_n - 1/T)
    """
    k1 = (T / K) * (omega_n**2)
    k2 = (T / K) * (2.0*zeta*omega_n - 1.0/T)
    return float(k1), float(k2)

def heading_pd_control(psi_d, psi_hat, r_hat, k1, k2, delta_limit_rad):
    e = wrap_angle(psi_d - psi_hat)
    delta = k1*e - k2*r_hat
    return float(np.asarray(np.clip(delta, -delta_limit_rad, delta_limit_rad)).reshape(()))

