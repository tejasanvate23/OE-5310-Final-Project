import numpy as np

def apply_rudder_bias(delta, bias_rad):
    return delta + bias_rad

def sensor_noise(z_true, std_vec):
    """Add i.i.d. Gaussian noise with per-channel std."""
    return z_true + np.random.normal(0.0, 1.0, size=len(std_vec))*std_vec
