import numpy as np
import scipy as sp
import bendingMoment as bM
import wingbox_section as wb
import shearForce as sf
from design_options import DESIGNS, OPTION_1, OPTION_2, OPTION_3


HF_C, HR_C = wb.spar_height_ratios() #get the spar height ratios
K = 1
E = 72.4*10**9 #Young's modulus of the stringers in [Pa]
saf_fact = 1.5 #safety factor
marg_saf = 1 #margin of safety



def main(K,E, saf_fact, marg_saf):
    designs = [OPTION_1, OPTION_2, OPTION_3]
    book = {}
    book1= {}
    #for each design
    for design in designs:
        print(f'Design = {design["name"]}')
        #for each load case        
        for n in range(2):
            print(f'Load case = {n}')

            M = np.array(bM.bending_results(sf.CASES)[n]['moment'])
            yy = np.array(bM.bending_results(sf.CASES)[n]['y'])
            
            Properties = {'Option 1 - Lightweight':
                          {'xbar':np.array([wb.section_properties(y, OPTION_1, HF_C, HR_C)['xbar'] for y in yy]),
                           'zbar':np.array([wb.section_properties(y, OPTION_1, HF_C, HR_C)['zbar'] for y in yy]),
                           'Izz':np.array([wb.section_properties(y, OPTION_1, HF_C, HR_C)['Izz'] for y in yy]),
                           'Ixx':np.array([wb.section_properties(y, OPTION_1, HF_C, HR_C)['Ixx'] for y in yy]),
                           'Ixz':np.array([wb.section_properties(y, OPTION_1, HF_C, HR_C)['Ixz'] for y in yy]),
                           'y':yy,
                           'moment':M},
                          'Option 2 - Manufacturing':
                          {'xbar':np.array([wb.section_properties(y, OPTION_2, HF_C, HR_C)['xbar'] for y in yy]),
                           'zbar':np.array([wb.section_properties(y, OPTION_2, HF_C, HR_C)['zbar'] for y in yy]),
                           'Izz':np.array([wb.section_properties(y, OPTION_2, HF_C, HR_C)['Izz'] for y in yy]),
                           'Ixx':np.array([wb.section_properties(y, OPTION_2, HF_C, HR_C)['Ixx'] for y in yy]),
                           'Ixz':np.array([wb.section_properties(y, OPTION_2, HF_C, HR_C)['Ixz'] for y in yy]),
                           'y':yy,
                           'moment':M},
                          'Option 3 - Load distribution':
                          {'xbar':np.array([wb.section_properties(y, OPTION_3, HF_C, HR_C)['xbar'] for y in yy]),
                           'zbar':np.array([wb.section_properties(y, OPTION_3, HF_C, HR_C)['zbar'] for y in yy]),
                           'Izz':np.array([wb.section_properties(y, OPTION_3, HF_C, HR_C)['Izz'] for y in yy]),
                           'Ixx':np.array([wb.section_properties(y, OPTION_3, HF_C, HR_C)['Ixx'] for y in yy]),
                           'Ixz':np.array([wb.section_properties(y, OPTION_3, HF_C, HR_C)['Ixz'] for y in yy]),
                           'y':yy,
                           'moment':M}}
            
            #yy = np.array(bM.bending_results(sf.CASES)[n]['y'])
            #start walking through the span
            L=0
            y_0 = 0
            locations = []
            for y in yy:
                step = y-y_0
                L = L + step
                
                #print(f'L = {L}')
                #print(f'max_stress = {max_stress_compressive(n, design, y, yy, Properties)}')
                #print(f'crit_stress = {crit_stress(K, E, y, design, L)}')
                if L == 0:
                    pass
                else:                   
                    if saf_fact*marg_saf*max_stress_compressive(n, design, y, yy, Properties) < crit_stress(K, E, y, design, L):
                        print(f'Rib at = {y}[m]')
                        locations.append(y)
                        book1[f'Load Case n = {n}'] = locations
                        book[f'{design["name"]}'] = book1
                        #print(f'locations = {locations}')
                        #print(f'L = {L}')
                        L=0
                        #mx = max_stress_compressive(n, design, y, yy, Properties)
                        #print(f'mx = {mx}')
                y_0 = y
                
    print(f'Book = {book}')  
                    
                
            

def max_stress_compressive(n, design, y, yy, Properties): #n is a selector for the load cases beign n=0 or n=1 the possible options
      
    xbar = wb.section_properties(y, design, HF_C, HR_C)['xbar']
    zbar = wb.section_properties(y, design, HF_C, HR_C)['zbar']
    el = wb.build_elements(y,design,HF_C,HR_C)[1] #gets a matrix (array) with the positions of each stringer depending on the design and span y.
    A, x, z, ixx_own = el.T
    mx = 0
    for h in range(len(x)-4):
        #determine the stress in each stringer
        p = np.where(yy == y)[0]
        #print(p)
        sigma_y = ((Properties[design["name"]]['moment'][p]*Properties[design["name"]]['Izz'][p]*(z[h+4]-zbar)-Properties[design["name"]]['moment'][p]*Properties[design["name"]]['Ixz'][p]*(x[h+4]-xbar))/(Properties[design["name"]]['Ixx'][p]*Properties[design["name"]]['Izz'][p]-Properties[design["name"]]['Ixz'][p]**2))[0]
        #print(f'sigma_y = {sigma_y}')
        if sigma_y < 0 and sigma_y < mx:
            mx = sigma_y #maximum compressive stress in each slice of the span y.
  
    return mx


def crit_stress(K, E, y, design, L):
    Ixx = I_str(design,y) #Second moment of area of each stringer
    A = design['a_st'](y) #Area of each strigner
    sigma_crit = -(K*np.pi**2*E*Ixx)/(L**2*A) #Critical stress for column buckling 
    return sigma_crit

def I_str(design,y): #this function determines the second moment of area based on the desing.
    h = np.sqrt(design['a_st'](y)*20/3)
    t=h/10
    b = h/2 + t
    Ixx = b*t**3/3+t*b*(t/2)**2+t*h**3/3+h*t*(h/2)**2-t**4/3-t**2*(t/2)**2 #Ixx = Ixx_ver + Ixx_hor - Ixx_cor

    return Ixx
    

 
main(K,E, saf_fact, marg_saf)

