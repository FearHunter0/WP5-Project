# engineWeight_moment and engineWeight_force give back moment and force at the attachment point of the engine at quarter chord, which is at x=3.67-4.483/2+7.75, y=0.35*0.5*58.5, z=1.94+tan(2.15 deg)

import math

Weight = 7277 * 9.80665

x = 3.67 - 4.483/2 + 7.75
y = 0.35*0.5*58.5
z = 1.94 + math.tan(2.15/180*math.pi)

def engineWeight_moment():
    return Weight * x

def engineWeight_force():
    return Weight