import numpy as np
import shearForce as sf
import Torque as tq
import wingbox_section as wb
import ks_hinged as kh

#skin thickness 
t=0.009  
k_v = 1.25
safety_factor = 1.5
v = 0.33  #Poisson's ratio
E = 

#To find a from ks use:
#a = kh.ab_from_ks(ks_req) * b

#lists with shear results for positive and negative load cases
lc_pos = sf.compute_case(sf.CASES[0])   # LC-09, n = +2.5
lc_neg = sf.compute_case(sf.CASES[1])   # LC-05, n = -1.0

y_list = lc_pos['y'].tolist()           # [m], same stations for both cases
V_pos = lc_pos['shear'].tolist()    # [N], n = +2.5
V_neg = lc_neg['shear'].tolist()    # [N], n = -1.0

#length of the list = 2404
#print(V_pos[0], V_neg[0])       # root shear for each case


#lists with torque results for positive and negative load cases
tq_pos = tq.compute_case(tq.CASES[0])   # LC-09, n = +2.5
tq_neg = tq.compute_case(tq.CASES[1])   # LC-05, n = -1.0

y_list     = tq_pos['y'].tolist()       # [m], same stations for both cases
torque_pos = tq_pos['torque'].tolist()  # [N·m], n = +2.5
torque_neg = tq_neg['torque'].tolist()  # [N·m], n = -1.0

#length of the list = 2404
#print(torque_pos[0], torque_neg[0])     # root torque for each case



# Lists with spar heights -> Same y points as the shear/torque lists (2404 points, root to tip)
y = sf.compute_case(sf.CASES[0])['y']
hf_c, hr_c = wb.spar_height_ratios()     # h/c ratios from the airfoil file
c = wb.chord(y)                          # works on the whole array at once
h_front = (hf_c * c).tolist()            # [m]
h_rear  = (hr_c * c).tolist()            # [m]

#print(len(h_front), len(h_rear))         # 2404 2404
#print(h_front[0], h_rear[0])             # root: ≈ 0.732, ≈ 0.728
#print(h_front[-1], h_rear[-1])           # tip:  ≈ 0.220, ≈ 0.219

#list of chord lengths -> same y points as the shear/torque lists (2404 points, root to tip)
y = sf.compute_case(sf.CASES[0])['y']   # same 2404 stations as shear/torque
chord_list = sf.chord(y).tolist()       # [m]


#writing first for positive load case and set thickness 
#I) find applied shear stress

#1) shear contribution

average_shear_list = []
max_shear_list = []
for i in range(len(V_pos)):
    average_shear = V_pos[i]/((h_front[i] + h_rear[i]) * t)   # [Pa]
    average_shear_list.append(average_shear)
    max_shear_list.append(k_v * average_shear)

print(max_shear_list)   # max shear stress for positive load case

#2) torque contribution

#area as a function of y
A_list = []
for i in range(len(y)):
    A = ((h_front[i] + h_rear[i]) * chord_list[i])/2  # [m^2]
    A_list.append(A)

tourque_shear_list = []
for i in range(len(torque_pos)):
    q=torque_pos[i]/(2 * A_list[i] * t)   # [Pa]
    torque_shear = q/t
    tourque_shear_list.append(torque_shear)

#3) total shear stress applied
total_applied_shear_front= []
total_applied_shear_rear = []
for i in range(len(max_shear_list)):
    total_applied_shear_front.append(max_shear_list[i] + tourque_shear_list[i])
    total_applied_shear_rear.append(max_shear_list[i] - tourque_shear_list[i])

while True:
    for i in range(len(y_list)):
        ks_front = (total_applied_shear_front[i] * 12 * (1-v**2))/(pi**2 * E)





