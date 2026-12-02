import numpy as np

# PQ EOTF Constants (ST 2084)
m1, m2 = 2610./16384., 2523./4096.*128.
c1, c2, c3 = 3424./4096., 2413./4096.*32., 2392./4096.*32.


def pq_eotf(norm_val):
    """Convert a normalized PQ signal (0-1) to linear light (0-1)"""
    val = np.power(np.maximum(norm_val, 0), 1.0/m2)
    num = np.maximum(val - c1, 0)
    den = c2 - c3 * val
    return np.power(num / den, 1.0/m1)


def pq_inverse(nits):
    """Convert nits to a PQ signal value (only used for plot axes)"""
    y = np.clip(nits / 10000.0, 1e-10, 1.0)
    v = np.power(y, m1)
    return np.power((c1 + c2 * v) / (1 + c3 * v), m2)
