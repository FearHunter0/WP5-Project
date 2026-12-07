# thrust_moment and thrust_force give back moment and force at the attachment point of the engine, which is at x=3.67, y=0.35*0.5*58.5, z=1.94+tan(2.15 deg)

import math

Thrust = 372367.7

x = 3.67
y = 0.35*0.5*58.5
z = 1.94 + math.tan(2.15/180*math.pi)


def thrust_moment():
    return -Thrust * z

def thrust_force():
    return Thrust
    

