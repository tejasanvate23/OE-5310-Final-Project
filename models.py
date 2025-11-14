import numpy as np
import math

def wrap_angle(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def f_continuous(x, delta, params):
    """
    2D surface vessel with constant surge speed u0.
    x = [x, y, psi, r]
    x_dot = [u0 cos psi, u0 sin psi, r, -(1/T) r + (K/T) delta]
    """
    u0 = params["u0"]; T = params["T"]; K = params["K"]
    px, py, psi, r = x
    xdot = np.zeros(4)
    xdot[0] = u0*np.cos(psi)
    xdot[1] = u0*np.sin(psi)
    xdot[2] = r
    xdot[3] = -(1.0/T)*r + (K/T)*delta
    return xdot

def step_euler(x, delta, dt, params, rudder_bias=0.0):
    """Euler step with optional rudder bias disturbance."""
    return x + f_continuous(x, delta + rudder_bias, params)*dt

def jacobians(x_eq, delta_eq, params):
    """Linearize continuous model around (x_eq, delta_eq)."""
    u0 = params["u0"]; T = params["T"]; K = params["K"]
    px, py, psi, r = x_eq
    A = np.zeros((4,4)); B = np.zeros((4,1))
    A[0,2] = -u0*np.sin(psi)
    A[1,2] =  u0*np.cos(psi)
    A[2,3] =  1.0
    A[3,3] = -1.0/T
    B[3,0] = K/T
    return A, B

def discretize_euler(A, B, dt):
    """Ad = I + A dt, Bd = (B dt) as 1-D vector."""
    Ad = np.eye(A.shape[0]) + A*dt
    Bd = (B*dt).reshape(A.shape[0])   # <— make control vector 1-D (length 4)
    return Ad, Bd
