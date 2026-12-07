import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
import scipy as sp
from scipy import interpolate

import bendingMoment as bM
import shearForce as sf
import wingbox_section as wb
import Torque as tq




E = 73e9  # Young's modulus [Pa]
L = sf.HALF_SPAN_M
MAX_DEFLECTION_M = 0.15 * sf.SPAN_M
MAX_TWIST_DEG = 10.0

#BENDING STIFFNESS ===========================


# Wing box layout: use the same values as your option in wingbox_section.py
WINGBOX_DESIGN = wb.make_design("Option 1",
    t_top=([0, 10.24], [0.005, 0.005]), t_bot=([0, 10.24], [0.005, 0.005]),
    t_fs=([0], [0.002]), t_rs=([0], [0.002]),
    n_top=([0, 10, 20], [5, 5, 5]), n_bot=([0, 10, 20], [5, 5, 5]),
    a_st=([0], [0.0075]),
    # t_ms=([0], [0.010]), x_ms=0.375,   # uncomment for a third (middle) spar
)
HF_C, HR_C = wb.spar_height_ratios()


def Ixx(y):
    # Second moment of area [m^4] from wingbox_section.py
    return wb.section_properties(y, WINGBOX_DESIGN, HF_C, HR_C)["Ixx"]

# Torsional constant [m^4]

sp1 = 0.15 #position of front spar in % of the chord
sp2 = 0.6 #position of rear spar in % of the chord
ang_le = 0.5370 #leading edge sweep angle in rad
span = 58.5 #wing span in m
c_root = 8.753 #root chord in m
c_tip = 2.631 #tip chord in m
t = 0.002 #thickness of the wingbox in m
#x = 20 #distance along the wingspan
k_front = 0.186 #ratio front spar and top section
k_rear = 0.185 #ratio rear spar and top section


#For multi-cell wing box
t1 = 0.001 #thickness of the walls of the cell on the left
t2 = 0.002 #thickness of the walls of the cell on the right
t3 = 0.001 #thickness of the wall in the middle
sp3 = 0.5 #position of the middle spar in % of the wing box
G = 27*10**9 #shear modulus in Pa

#For the stringers
A_s = 0.0075 #cross sectional area of each stringer
n1 = 15 #number of stringers on each side in section 1 (>2!!!!) 
n2 = 10 #number of stringers on each side in section 2 (>2!!!!)
n3 = 5 #number of stringers on each side in section 3 (>2!!!!)
x_st1 = 10 #x position of the end of the first section in [m]
x_st2 = 20 # x position of the end of the second section in [m]

#Spars
x_sp1 = 0 #x position of the end of the first section

#SELECTOR (m=0 means 2 spars w stringers, m=1 means a third spar w stringers, else means 2 spars w/o stingers)
#m = 0 OUT OF USE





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

    l_top = -ang_1*x-(-ang_2*x-(sp2*c_root-sp1*c_root))
    l_front = l_top*k_front #length of the front spar
    l_rear = l_top*k_rear #length of the rear spar
    l_bottom = np.sqrt(l_top**2+(l_front-l_rear)**2) #using the pythagorean theorem
    l_total = l_top + l_front + l_rear + l_bottom #total perimeter length 
    
    area = l_top*(l_front+l_rear)/2 
    
    #print(f"Ang_1 = {ang_1}\n Ang_2 = {ang_2}\n L_top = {l_top}\n L_front = {l_front}\n L_rear = {l_rear}\n Area = {area}\n")
    return area, l_total, l_top, l_front, l_rear, l_bottom

def tors_const_m(sp3, G, t1, t2, t3, x):
    #Check if the value of x is larger than the span
    if span <= x:
        print(f"Error: The value of x is larger than the wing span. Tors_const_m module.")
    else:  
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

    


def tors_const_stringers(n1, n2, n3, x_st1, x_st2, span, A_s, x):
    #Check if the value of x is larger than the span
    if span <= x:
        print(f"Error: The value of x is larger than the wing span. Tors_const_stringers module.")
    else:
        
        #Determine the number of stringers depending on x
        pos = [x_st1, x_st2, span]
        stringers = [int(n1), int(n2), int(n3)]
    
        n = sp.interpolate.interp1d(pos, stringers, kind="next", fill_value="extrapolate")
              
        #This function determines the torsional constant added by the stringers    
        area, l_total, l_top, l_front, l_rear, l_bottom = lengths(sp1, sp2, c_tip, c_root, ang_le, span, x, k_front, k_rear)
        x_c, y_c = centroid(x)    
        J_stringers = 0
        
        
        #We can determine the torsion constant for the stringers in the top and bottom section
        for r in range(int(n(x))):
            J_stringers = J_stringers + A_s*(x_c**2+(r*l_top/(n(x)-1)-y_c)**2) + A_s*((l_front-(l_front-l_rear)/l_top*r*l_top/(n(x)-1)-x_c)**2+(r*l_top/(n(x)-1)-y_c)**2)

        #print(f"J_stringers = {J_stringers}")
        return J_stringers   
  
    
    

def J(x):
    #Check if the value of x is larger than the span
    if span <= x:
        print(f"Error: The value of x is larger than the wing span. Tors_const_stringers module.")
    else:
        
        #Determine the number of spars depending on x
        pos = [x_sp1, span]
        spars = [1, 0]
    
        m = sp.interpolate.interp1d(pos, spars, kind="next", fill_value="extrapolate")
    
    #Obtain values from the previous functions
    J_single = tors_const_s(t, x)
    J_double = tors_const_m(sp3, G, t1, t2, t3, x)
    J_stringers = tors_const_stringers(n1, n2, n3, x_st1, x_st2, span, A_s, x)
    J = 0

    #Decide the setup 
    if m(x) == 0:
        J = J_single 
    elif m(x) == 1:
        J = J_double 

    #print(f"J = {J}")
    return J
   
def plot_section_properties(name, second_moment, torsional_constant):
    y = np.linspace(0.0, L, 500)

    I_values = np.array([second_moment(station) for station in y])
    J_values = np.array([torsional_constant(station) for station in y])

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7))

    axes[0].plot(y, I_values, label=r"$I_{xx}$")
    axes[0].set_ylabel(r"$I_{xx}$ [m$^4$]")
    axes[0].set_title(f"WP4.2: {name}")

    axes[1].plot(y, J_values, label=r"$J$")
    axes[1].set_ylabel(r"$J$ [m$^4$]")
    axes[1].set_xlabel("Spanwise position y [m]")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()  
        
        
        
# Each entry supplies the design's Ixx(y) and J(y), both in m^4.
DESIGNS = {"Existing WP4.2 stiffness example": (Ixx, J)}

# Set to a function taking (case, y) and returning internal torque [N m].
CASE_TORQUE = tq.torque_at



def evaluate_design(loads, second_moment):
    # Integrate bending for every case with zero root displacement and slope.
    results = []
    for load in loads:
        y = load["y"]
        stiffness = E * np.array([second_moment(station) for station in y])
        if not np.all(np.isfinite(stiffness) & (stiffness > 0)):
            raise ValueError("Bending stiffness must be finite and positive along the half-span.")
        slope = cumulative_trapezoid(-load["moment"] / stiffness, y, initial=0)
        deflection = cumulative_trapezoid(slope, y, initial=0)
        results.append({**load, "deflection": deflection})
    return results


def plot_critical_cases(name, critical, torsional_constant, torque_for_case):
    include_twist = torque_for_case is not None
    fig, axes = plt.subplots(2 if include_twist else 1, 1, sharex=True,
                             squeeze=False, figsize=(10, 7 if include_twist else 5))
    ax = axes[0, 0]
    for direction, result in critical:
        case = result["case"]
        y = result["y"]
        label = f"{direction}: {case.label}"
        ax.plot(y, result["deflection"], label=label)
        if include_twist:
            stiffness = G * np.array([torsional_constant(station) for station in y])
            torque = np.array([torque_for_case(case, station) for station in y])
            if not np.all(np.isfinite(stiffness) & (stiffness > 0)):
                raise ValueError("Torsional stiffness must be finite and positive along the half-span.")
            if not np.all(np.isfinite(torque)):
                raise ValueError(f"Torque must be finite along the half-span for {case.case_id}.")
            twist = np.degrees(cumulative_trapezoid(torque / stiffness, y, initial=0))
            axes[1, 0].plot(y, twist, label=label)
            print(f"{label} | Tip twist {twist[-1]:+.3f} deg | "
                  f"Passes: {abs(twist[-1]) <= MAX_TWIST_DEG}")

    ax.axhline(MAX_DEFLECTION_M, color="gray", linestyle="--", label="Deflection limit")
    ax.axhline(-MAX_DEFLECTION_M, color="gray", linestyle="--")
    ax.set(title=f"WP4.2: {name} (preliminary)", ylabel="Vertical deflection [m]")
    if include_twist:
        ax_twist = axes[1, 0]
        ax_twist.axhline(MAX_TWIST_DEG, color="gray", linestyle="--", label="Twist limit")
        ax_twist.axhline(-MAX_TWIST_DEG, color="gray", linestyle="--")
        ax_twist.set(ylabel="Twist [deg]")
    for axis in axes.flat:
        axis.grid(alpha=0.3)
        axis.legend()
    axes[-1, 0].set_xlabel("Spanwise position y [m]")
    fig.tight_layout()


def main():
    loads = bM.bending_results(sf.CASES)
    print("Preliminary loads use shared XFLR5 profiles and fixed ideal fuel fill.")
    if CASE_TORQUE is None:
        print("Twist requires a case-specific torque distribution.")
    for name, (second_moment, torsional_constant) in DESIGNS.items():
        results = evaluate_design(loads, second_moment)
        critical = sf.critical_cases(results, lambda result: result["deflection"][-1])
        selected = {result["case"].case_id: direction for direction, result in critical}

        print(f"\n{name} | {len(results)} load cases | Deflection limit ±{MAX_DEFLECTION_M:.3f} m")
        print("Case  | Tip deflection [m] | Passes | Critical direction")
        for result in results:
            case_id = result["case"].case_id
            tip = result["deflection"][-1]
            print(f"{case_id} | {tip:+18.4f} | {str(abs(tip) <= MAX_DEFLECTION_M):6} | "
                  f"{selected.get(case_id, '')}")

        plot_critical_cases(name, critical, torsional_constant, CASE_TORQUE)
        plot_section_properties(name, second_moment, torsional_constant)
        plot_critical_cases(name, critical, torsional_constant, CASE_TORQUE)
    plt.show()
    



if __name__ == "__main__":
    main()
