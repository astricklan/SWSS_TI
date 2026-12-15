"""
1D Coronal Loop Simulation with Heating and Cooling

This is a sandbox code simulating the evolution of a 1D 
solar coronal loop using staggered-grid finite volume 
methods. The simulation evolves:

    - Velocity as a nodal quantity
    - All other variables (`density`, `pressure`, `Terature`, `energy`, etc.)
      as zone-centered quantities

Authors: Amanda Stricklan
Institution: Los Alamos National Laboratory
Contact: astricklan@lanl.gov
Los Alamos National Laboratory

Copyright 2025 Los Alamos National Security, LLC.

"""
# imports
import matplotlib.pyplot as plt
import numpy as np

import coolfunc_master
from collections import defaultdict
from scipy.io import readsav
import h5py
import os

#####################################################################################

#							 some functions we will need 

#####################################################################################

def L_net(T, n, func_type, Qbkg=0, Q_footpoint=0, L=0, s=0, sch=0, lambda_tot=1):
    """
    Compute the net radiative loss function L_net(T, n) = Lambda(T) - Gamma(n).

    Parameters
    ----------
    T : float or np.ndarray
        Terature in Kelvin. Can be a scalar or array-like.
    n : float or np.ndarray
        Number density in cm^-3. Must be broadcast-compatible with T.
    func_type : str
        Choice of radiative loss function. Options:
        - 'KI02': Uses the analytical model from Koyama & Inutsuka (2002)
        - 'SPEX': Uses piecewise SPEX from Schure et al. (2009)
        - Any other type: uses 3 piece-wise from Klimchuk & Luna (2019)

    Returns
    -------
    L_net : float or np.ndarray
        The net cooling rate per unit emission measure in erg cm^3 s^-1,
        evaluated as Lambda(T) - Gamma(n). Same shape as input T and n.
    """
    if func_type == 'KI02':
        Lambda = 2e-26 * (
            1e7 * np.exp(-1.184e5 / (T + 1000.0)) +
            1.4e-2 * np.sqrt(T) * np.exp(-92.0 / T)
        )
        Gamma = 2e-26 / n

    elif func_type == 'SPEX':
        conditions = [
            np.logical_and(10 < T, T < 10**1.422),
            np.logical_and(10**1.422 < T, T < 10**2.806),
            np.logical_and(10**2.806 < T, T < 10**3.980),
            np.logical_and(10**3.980 < T, T < 10**4.177),
            np.logical_and(10**4.177 < T, T < 10**4.443),
            np.logical_and(10**4.443 < T, T < 10**4.832),
            np.logical_and(10**4.832 < T, T < 10**5.397),
            np.logical_and(10**5.397 < T, T < 10**5.570),
            np.logical_and(10**5.570 < T, T < 10**5.890),
            np.logical_and(10**5.890 < T, T < 10**6.323),
            np.logical_and(10**6.323 < T, T < 10**6.505),
            np.logical_and(10**6.505 < T, T < 10**6.941),
            np.logical_and(10**6.941 < T, T < 10**7.385),
            np.logical_and(10**7.385 < T, T < 10**8.160)
        ]

        func = [
            lambda T: 10**(-35.314) * T**5.452,
            lambda T: 10**(-29.195) * T**1.150,
            lambda T: 10**(-26.912) * T**0.337,
            lambda T: 10**(-108.273) * T**20.777,
            lambda T: 10**(-18.971) * T**(-0.602),
            lambda T: 10**(-32.19) * T**2.374,
            lambda T: 10**(-21.217) * T**0.102,
            lambda T: 10**(-0.247) * T**(-3.784),
            lambda T: 10**(-15.415) * T**(-1.061),
            lambda T: 10**(-19.275) * T**(-0.406),
            lambda T: 10**(-9.387) * T**(-1.992),
            lambda T: 10**(-22.476) * T**0.020,
            lambda T: 10**(-17.437) * T**(-0.706),
            lambda T: 10**(-25.026) * T**0.321
        ]

        Lambda = np.piecewise(T, conditions, func)
        Gamma = (n / 1e9)**(-2) * (10**-19.275 * (1e6)**-0.406)
    
    else:
        conds = [
            T >= 1e5,
            np.logical_and(T >= 3e4, T < 1e5),
            np.logical_and(T >= 2.9e4, T < 3e4)
        ]
        funcs = [
            lambda T: 10**(-18.75) * T**(-0.5),
            lambda T: 10**(-36.25) * T**3,
            lambda T: 10**(-25.518) * (T - 2.95e4)
        ]
        Lambda = np.piecewise(T, conds, funcs) / 4

        Gamma = (
                Q_footpoint * np.exp((sch - s) / lambda_tot)
                + Q_footpoint * np.exp((s - 2 * L - sch) / lambda_tot)
                + Qbkg
            ) / (n**2)

    return (Lambda - Gamma)

def FindTeq(n_input, T_guess_input, *, func_type,
                               T_min=1e3, T_max=1e8,
                               Qbkg=0, Q_footpoint=0, L=0, s=None, sch=0, lambda_tot=1):
    """
    Vectorized version of find_teq_branch. Applies branch logic to each (n, T_guess) pair.

    Parameters
    ----------
    n_array : array_like
        Array of densities [cm^-3]
    T_guess_array : array_like
        Array of Terature guesses [K]
    All other kwargs : passed to L_net

    Returns
    -------
    T_eq_array : np.ndarray
        Array of selected T_eq values [K]
    """
    # Step 1: Convert to at least 1D
    n_array = np.atleast_1d(n_input)
    T_guess_array = np.atleast_1d(T_guess_input)
    s_array = np.atleast_1d(s)

    # Step 2: Broadcast to common shape
    n_array, T_guess_array, s_array = np.broadcast_arrays(n_array, T_guess_array, s_array)
    shape_out = n_array.shape

    T_vals = np.logspace(4, 8, 1000)

    def compute_teq(n_val, T_guess_val, s_val):
        L_vals = L_net(T_vals, n_val, func_type=func_type,
                       Qbkg=Qbkg, Q_footpoint=Q_footpoint, L=L, s=s_val, sch=sch, lambda_tot=lambda_tot)
        L_guess = L_net(T_guess_val, n_val, func_type=func_type,
                        Qbkg=Qbkg, Q_footpoint=Q_footpoint, L=L, s=s_val, sch=sch, lambda_tot=lambda_tot)

        # Zero-crossings
        sign_change = L_vals[:-1] * L_vals[1:] < 0
        idx = np.where(sign_change)[0]

        if idx.size == 0:
            return T_max if L_guess < 0 else T_min

        Teq_list = []
        for i in idx:
            T1, T2 = T_vals[i], T_vals[i + 1]
            f1, f2 = L_vals[i], L_vals[i + 1]
            T_zero = T1 - f1 * (T2 - T1) / (f2 - f1)
            Teq_list.append(T_zero)

        Teq_array = np.array(Teq_list)

        if L_guess > 0:
            below = Teq_array[Teq_array < T_guess_val]
            return np.max(below) if below.size > 0 else T_min
        else:
            above = Teq_array[Teq_array > T_guess_val]
            return np.min(above) if above.size > 0 else T_max

    # Vectorize across arrays
    T_eq_array = np.fromiter((compute_teq(n_val, T_guess_val, s_val)
                              for n_val, T_guess_val, s_val in zip(n_array, T_guess_array, s_array)),
                             dtype=float, count=len(n_array))

    return T_eq_array

def save_full_fields_h5(file_path, cycle, x, T_full, time):#u_full, d_full, e_full, p_full):
    fname = os.path.join(file_path, f"output_cycle_{cycle:05d}.h5")
    with h5py.File(fname, 'w') as hf:
        hf.create_dataset('x', data=x)
        hf.create_dataset('time', data=np.array([time]))
        # hf.create_dataset('u', data=u_full)
        # hf.create_dataset('d', data=d_full)
        # hf.create_dataset('e', data=e_full)
        # hf.create_dataset('p', data=p_full)
        hf.create_dataset('T', data=T_full)
        
#####################################################################################

#							 simulation set up 

#####################################################################################

file_path = '/Users/astricklan/Desktop/sim_code_build/CC_test_files/'


# inpute initial values for first cycle from first TNE file

# Simulation parameters
N                      = 256 # resolution
boxsize                = 1.0 # box size in cm
CFL	   		   		   = 0.1 # cfl number
tEnd                   = 3.0
Ncycles 			   = -1 # break after this many cycles; if -1, don't break


# Physical constants
k_B 				   = 1.380649e-16  # erg/K
m_H 				   = 1.6726e-24    # g
mbar 				   = 0.6 * m_H
gamma                  = 5/3 # ideal gas gamma
cv 					   = 1/(gamma - 1)#(3 / 2) * k_B / mbar  # specific heat at constant volume [erg/g/K]



# Initial conditions
T_IC =  2999000.0
T_eq =  3000000.0
n_eq = 1946313386.59932
amplitude = 0
growth_rates = 2.22260451
Q0 = 3e-23
gfac = 1./(gamma*(gamma-1.))


# generate time and spatial mesh
time, cycle = 0.0, 0
dx = boxsize / N # mesh cell size
vol = dx**2 # mesh cell volume
k_pars = 2*np.pi/boxsize
x = np.linspace(-dx, boxsize+dx, N+3) # x coordinates
xc = 0.5*(x[1:] + x[:-1])
xc0_u = np.ones_like(x)*[x[-1]/2]
xc0 = np.ones_like(xc)*[x[-1]/2]  # cell centers
xmid = boxsize/2. # middle of the box


# Generate Initial Conditions
# u = np.zeros_like(x)
# d = np.zeros_like(xc)
# p = np.zeros_like(xc)
T = np.zeros_like(xc)
# d[:] = 1. 
# d0 = 1.
# p[:] = (T_IC/T_eq)*(1/gamma)
# p0 = (T_IC/T_eq)*(1/gamma)
# u_zone = 0.5 * (u[1:] + u[:-1])
# e = cv*T_IC/T_eq + 0.5 * d * u_zone**2 # energy in each cell
T[:] = T_IC/T_eq
# compute cell masses
# V = x[1:] - x[:-1] # cell volume
# M = d*V # mass in each cell
# M_nodal = np.ones_like(x)
# M_nodal[1:-1] = 0.5*(M[1:] + M[:-1])

# cs_cgs = np.sqrt(gamma * k_B * T_eq / mbar)
# lambda_th = 178508217558.87082 

# boundary conditions 
# M_nodal[0] = M[1]; M_nodal[-1] = M[-1]
# u[0] = -u[1]         # reflect at left
# u[-1] = -u[-2]       # reflect at right
# d[0] = d[1]
# d[-1] = d[-2]
# p[0] = p[1]
# p[-1] = p[-2]
T[0] = T[1]
T[-1] = T[-2]
# e[0] = e[1]
# e[-1] = e[-2]
#####################################################################################

#							 Hydro driver 

#####################################################################################
output_interval = 0.01
next_output_time = output_interval
while time < tEnd:
    # get time step (CFL) = dx / max signal speed
    # dxs = x[1:]-x[:-1] #dx size
    # u_avg = 0.5*(u[1:] + u[:-1]) # average velocity
    dt = 1e-3 
    print('t = {:.2f}, cycle = {}, dt = {:.6e}'.format(time, cycle, dt))

    # evaluate squared sound speed at t^n
    # cs2 = gamma*p/d

    # predictor step (half step update) for nodal quantities
    # u_half = u
    # x_half = x + 0.5*dt*u_half
    
    
    # calculate dT
    Ti_cgs = T_eq * T # convert to cgs
    n_cgs = n_eq  # true number density in cm^-3
    rho_cgs = n_cgs*mbar

    teq = FindTeq(
    n_input=n_cgs,
    T_guess_input=Ti_cgs,
    func_type='SPEX',
    T_min=1e3, T_max=1e8
    )
    i, dTemp = 0, 1e20
    Ti = T
    teq = teq/T_eq
    # while np.max(dTemp) >= 1e-6 and i <= 100:
    #     Tim1 = Ti
    #     Lnet = L_net((Ti_cgs), n_cgs, func_type='SPEX')
    #     cooling_cgs = Lnet            # [erg / cm^3 / s]
    #     scriptL = cooling_cgs * (1 / Q0) * gfac 
    #     epsilon = 1e-20  # or use a context-aware small number
    #     denominator = cv * (Tim1 - teq) + epsilon
    #     sigma = (dt*scriptL)/denominator
    #     sigma_over_2 = .5*sigma
    #     Ti = (Tim1 * (1 - sigma_over_2) + sigma * teq) / (1 + sigma_over_2)
    #     dTemp = np.abs(Ti - Tim1) 
    #     i = i+1
    print('Lnet = {:.8e}'.format(Lnet.max()))
    max_dT_frac = 0.01  # limit to 5% per timestep
    max_change = max_dT_frac * T
    
    deltaT = Ti - T
    deltaT = np.clip(deltaT, -max_change, max_change)
    print('T = {:.8e}'.format(Ti.max()*T_eq))
    
    
    # analytic TI perturbation (cell-centered for d, p; nodal for u)
    # amp_term = amplitude * np.exp(growth_rates * time)
    # n_over_k = growth_rates / k_pars
    # k_over_n = 1/n_over_k

    # coskx = np.cos(k_pars * (xc - xc0))
    # sinkx = np.sin(k_pars * (xc - xc0))  
    # sinkx_u = np.sin(k_pars * (x - xc0_u))


    # # Apply analytic perturbations
    # d += amp_term * d0 * coskx
    # u -= amp_term * n_over_k * sinkx_u
    # p -= amp_term * d0 * n_over_k**2 * coskx
    T += deltaT              # update T in code units
    # e += cv * deltaT         # energy update in code units

    # update boundary conditions:
    # d[0] = d[1]
    # d[-1] = d[-2]
    # p[0] = p[1]
    # p[-1] = p[-2]
    T[0] = T[1]
    T[-1] = T[-2]
    # e[0] = e[1]
    # e[-1] = e[-2]
    # u[0] = -u[1]         # reflect at left
    # u[-1] = -u[-2]       # reflect at right

        
    # save values in h5 file

    if time >= next_output_time:
        save_full_fields_h5(file_path, cycle, x, T, time)
        next_output_time += output_interval

    # update time
    time += dt
    cycle += 1

    if cycle==Ncycles:
        break
        

