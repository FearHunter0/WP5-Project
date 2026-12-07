import numpy as np
import matplotlib.pyplot as plt

sp1 = 0.3 #position of front spar in % of the chord
sp2 = 0.7 #position of rear spar in % of the chord
ang_le = 0.5370 #leading edge sweep angle in rad
span = 58.5 #wing span in m
c_root = 8.753 #root chord in m
c_tip = 2.631 #tip chord in m
t = 0.010 #thickness of the wingbox in m
x = 20 #distance along the wingspan
k_front = 0.7 #ratio front spar and top section
k_rear = 0.4 #ratio rear spar and top section

#For multi-cell wing box
t1 = 0.001 #thickness of the walls of the cell on the left
t2 = 0.002 #thickness of the walls of the cell on the right
t3 = 0.001 #thickness of the wall in the middle
sp3 = 0.5 #position of the middle spar in % of the wing box
G = 27*10**9 #shear modulus in Pa

#For the stringers
A_s = 0.002 #cross sectional area of each stringer
n = 5 #number of stringers on each side (>2!!!!)

#SELECTOR (m=0 means 2 spars w stringers, m=1 means a third spar w stringers, else means 2 spars w/o stingers)
m = 0





def tors_const_s(t,x):
    #This function determines the torsional constant of a single cell wingbox
    A, l_total, l_top, l_front, l_rear, l_bottom = lengths(sp1, sp2, c_tip, c_root, ang_le, span, x, k_front, k_rear)
    J_wingbox = 4 * A**2 * t / l_total
    #print(f"J = {J_wingbox}")
    return J_wingbox

def lengths(sp1, sp2, c_tip, c_root, ang_le, span, x, k_front, k_rear):
    #This function determines the lenghts of the top, front, rear and bottom section along the span
    tap_ratio = c_tip/c_root #taper ratio
    ang_1 = np.tan(ang_le)-sp1*2*c_root*(1-tap_ratio)/span
    ang_2 = np.tan(ang_le)-sp2*2*c_root*(1-tap_ratio)/span

    #Now we can determine the lenght of the top section of the wing box as
    #the distance between the lines defined by ang_1 and ang_2

    l_top = -np.tan(ang_1)*x-(-np.tan(ang_2)*x-(sp2*c_root-sp1*c_root))
    l_front = l_top*k_front #length of the front spar
    l_rear = l_top*k_rear #length of the rear spar
    l_bottom = np.sqrt(l_top**2+(l_front-l_rear)**2) #using the pythagorean theorem
    l_total = l_top + l_front + l_rear + l_bottom #total perimeter length 
    
    area = l_front*l_rear+(l_front-l_rear)*l_front/2 
    
    #print(f"Ang_1 = {ang_1}\n Ang_2 = {ang_2}\n L_top = {l_top}\n L_front = {l_front}\n L_rear = {l_rear}\n Area = {area}\n")
    return area, l_total, l_top, l_front, l_rear, l_bottom

def tors_const_m(sp3, G, t1, t2, t3, x):
    #This fuction determines the torsional constant in a wing box with two cells
    
    area, l_total, l_top, l_front, l_rear, l_bottom = lengths(sp1, sp2, c_tip, c_root, ang_le, span, x, k_front, k_rear)
    
    #determine geometries
    l_middle = l_front-(l_front-l_rear)*sp3 #length of the middle spar
    A1 = l_top*sp3*l_middle + l_top*sp3*(l_front-l_rear)*sp3/2 #area of the left cell
    A2 = l_rear*(1-sp3)*l_top + (l_front-l_rear-(l_front-l_rear)*sp3)*l_top*(1-sp3)/2 #area of the right cell

    #solve system
    matrix = np.array([[0.,2*A1,2*A2],
                      [-1,(l_middle/(G*t3)+l_top*sp3/(G*t1)+l_front/(G*t1)+np.sqrt(((l_front-l_rear)*sp3)**2+(l_top*sp3)**2)/(G*t1))/(2*A1), -l_middle/(2*A1*G*t3)],
                      [-1,-l_middle/(A2*2*G*t3),(l_rear/(G*t2)+l_top*(1-sp3)/(G*t2)+l_middle/(G*t3)+np.sqrt((l_front-l_rear-(l_front-l_rear)*sp3)**2+(l_top*(1-sp3))**2)/(G*t2))/(2*A2)]])
    righthandside = np.array([1.,0.,0.])
    solution = np.linalg.solve(matrix,righthandside)
    
    #determine J
    J_wingbox_m = 1/(G*solution[0])

    
    #print(f"l_middle = {l_middle}\n A1 = {A1}\n A2 = {A2}\n [do/dy, q1, q2] = {solution}\n J_wingbox = {J_wingbox_m}\n")
    return J_wingbox_m

def centroid(x):
    #This function determines the centroid of the wingbox
    
    area, l_total, l_top, l_front, l_rear, l_bottom = lengths(sp1, sp2, c_tip, c_root, ang_le, span, x, k_front, k_rear)
    
    #We use the formula of the centroid for a trapezoid
    x_c = (l_rear**2+l_rear*l_front+l_front**2)/(3*(l_rear+l_front))
    y_c = l_front*(2*l_rear + l_front)/(3*(l_rear+l_front))

    #print(f"x_c = {x_c}\n y_c = {y_c}\n")
    return x_c, y_c

    


def tors_const_stringers(n, A_s, x):
    #This function determines the torsional constant added by the stringers
    
    area, l_total, l_top, l_front, l_rear, l_bottom = lengths(sp1, sp2, c_tip, c_root, ang_le, span, x, k_front, k_rear)
    x_c, y_c = centroid(x)    
    J_stringers = 0
    
    #We can determine the torsion constant for the stringers in the top and bottom section
    for r in range(n):
        J_stringers = J_stringers + A_s*(x_c**2+(r*l_top/(n-1)-y_c)**2) + A_s*((l_front-(l_front-l_rear)/l_top*r*l_top/(n-1)-x_c)**2+(r*l_top/(n-1)-y_c)**2)

    #print(f"J_stringers = {J_stringers}")
    return J_stringers


def J(x, m = 0):
    #Obtain values from the previous functions
    J_single = tors_const_s(t, x)
    J_double = tors_const_m(sp3, G, t1, t2, t3, x)
    J_stringers = tors_const_stringers(n, A_s, x)
    J = 0

    #Decide the setup 
    if m == 0:
        J = J_single + J_stringers
    elif m == 1:
        J = J_double + J_stringers
    else:
        J = J_single 

    print(f"J = {J}")
    return J

   
        
        
        
        
J(5)
#centroid() 
#tors_const_stringers(n, A_s)
#tors_const_m(sp3, G, t1, t2, t3)    
#tors_const_s(t)
#lengths(sp1, sp2, c_tip, c_root, ang_le, span, x, k_front, k_rear)
