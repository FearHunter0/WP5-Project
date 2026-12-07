import math
from curves import Curves

E = 72.4 * 10 ** 9
curve = "A"
type = "dashed"
poisson = 0.33

def skinBuckling(a, b, t):
    value = a/b
    k_s = Curves().skinBuckling(value, curve, type)
    return math.pi ** 2 * k_s * E / (12 * (1 - poisson ** 2)) * (t / b) ** 2