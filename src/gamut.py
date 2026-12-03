import numpy as np


# Gamut primaries (CIE xy)
GAMUT_709 = np.array([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]])
GAMUT_P3 = np.array([[0.68, 0.32], [0.265, 0.69], [0.15, 0.06]])
GAMUT_2020 = np.array([[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]])
D65 = (0.3127, 0.3290)
