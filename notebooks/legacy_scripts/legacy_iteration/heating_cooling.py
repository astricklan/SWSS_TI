"""
1D Coronal Loop Simulation with Heating and Cooling

This is a sandbox code simulating the evolution of a 1D 
solar coronal loop using staggered-grid finite volume 
methods. The simulation evolves:

    - Velocity as a nodal quantity
    - All other variables (`density`, `pressure`, `temperature`, `energy`, etc.)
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
        Temperature in Kelvin. Can be a scalar or array-like.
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

    return Lambda - Gamma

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
        Array of temperature guesses [K]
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

def save_full_fields_h5(file_path, cycle, x, u_full, d_full, e_full, p_full, temp_full):
    fname = os.path.join(file_path, f"sandbox_test/output_cycle_{cycle:05d}.h5")
    with h5py.File(fname, 'w') as hf:
        hf.create_dataset('x', data=x)
        hf.create_dataset('u_full', data=u_full)
        hf.create_dataset('d_full', data=d_full)
        hf.create_dataset('e_full', data=e_full)
        hf.create_dataset('p_full', data=p_full)
        hf.create_dataset('temp_full', data=temp_full)
        
#####################################################################################

#							 simulation set up 

#####################################################################################

file_path = '/Users/astricklan/Desktop/sim_code_build/'
data = readsav('/Users/astricklan/Desktop/mesh_data/klimchuk_TNE_files/TNE_data/cdip.00979.sav')

# inpute initial values for first cycle from first TNE file
data = readsav('/Users/astricklan/Desktop/mesh_data/klimchuk_TNE_files/TNE_data/cdip.00979.sav')
data['s'] = data['s']*1e8
data['n'] = data['n']*2
data['Q0'] = 3e-3
data['sch'] = 5.0e9
data['L'] = 4.0e9
data['lambda_q'] = 2.0e9
data['Qbkg'] = 0

# Simulation parameters
CFL	   		   		   = 0.4 # cfl number
tEnd                   = 1000.
Ncycles 			   = -1 # break after this many cycles; if -1, don't break

# Physical constants
k_B 				   = 1.380649e-16  # erg/K
m_H 				   = 1.6726e-24    # g
mbar 				   = 0.6 * m_H
cv 					   = (3 / 2) * k_B / mbar  # specific heat at constant volume [erg/g/K]
gamma                  = 1.4 # ideal gas gamma


# Generate Initial Conditions
t = 0. # initial time

x = data['s']  # nodal coordinates (N,)
u = data['v']  # nodal velocity (N,)

# Zone-centered quantities
x_zone = 0.5 * (x[1:] + x[:-1])  # (N-1,)
dx = x[1:] - x[:-1]              # zone widths

n_node = data['n']              # number density (N,)
T_node = data['t']              # temperature (N,)

n_zone = 0.5 * (n_node[1:] + n_node[:-1])  # zone-centered
T_zone = 0.5 * (T_node[1:] + T_node[:-1])

rho = n_zone * mbar
temp = T_zone
p = n_zone * k_B * T_zone

u_zone = 0.5 * (u[1:] + u[:-1])
e_int = p / (gamma - 1)
e_kin = 0.5 * rho * u_zone**2
e = e_int + e_kin
V = dx
M = rho * dx
M_nodal = np.zeros_like(x)
M_nodal[1:-1] = 0.5 * (M[:-1] + M[1:])
M_nodal[0] = M[0]
M_nodal[-1] = M[-1]

u_full = u  # first and last index are not updated!

cycle = 0


#####################################################################################

#							 Hydro driver 

#####################################################################################

while t < tEnd:
	rho = np.clip(rho, 1e-17, None)
	p = np.clip(p, 1e-6, None)
	cs = np.sqrt(np.abs(gamma * p / rho))  # Safe against negatives
	cs[~np.isfinite(cs)] = 0               # Guard against NaNs
	cs2 = cs**2
	cs2 = np.clip(cs2, 1e-2, None)
	denominator = cs + np.abs(u_zone)
	denominator = np.clip(denominator, 1e-8, None)
	dt = CFL * np.min(dx / denominator)
	dt = np.clip(dt, 1e-6, 1.0)  # prevents dt from exploding or collapsing
	print('t = {:.2f}, cycle = {}, dt = {:.6e}'.format(t, cycle, dt))



	# predictor step (half step update) for nodal quantities
	u_half = u
	x_half = x + 0.5*dt*u_half
		
	# predictor step (half step update) for zonal quantities
	x_half = x + 0.5 * dt * u

	# zone-centered at x_half
	V_half = x_half[1:] - x_half[:-1]
	V = np.clip(V, 1e-10, None)
	V_half = np.clip(V_half, 1e-10, None)
	d_half = M / V_half
	u_zone = 0.5 * (u[1:] + u[:-1])
	q_half = d_half * 2 * (u[1:] - u[:-1])**2
	q_half[u[1:] >= u[:-1]] = 0
     
	
	V = np.clip(V, 1e-10, None)
	V_half = np.clip(V_half, 1e-10, None)
	
	q_half = np.nan_to_num(q_half, nan=0.0, posinf=1e10, neginf=0.0)

	numerator = rho * cs2 * (V_half - V)
	denominator = V

	# Prevent division by zero or overflow
	numerator = np.nan_to_num(numerator, nan=0.0, posinf=1e10, neginf=-1e10)
	denominator = np.clip(denominator, 1e-10, None)

	p_half = p - numerator / denominator + q_half
	p_half = np.nan_to_num(p_half, nan=1e-6, posinf=1e2, neginf=1e-6)
	p_half = np.clip(p_half, 1e-6, 1e2)

     
	M_nodal = np.clip(M_nodal, 1e-16, None)
	u_full = np.copy(u)
	u_full[1:-1] = u[1:-1] - dt / M_nodal[1:-1] * (p_half[1:] - p_half[:-1])
	u_full = np.nan_to_num(u_full, nan=0.0, posinf=1e9, neginf=-1e9)
	u_full = np.clip(u_full, -1e9, 1e9)
	x_full = x + 0.5 * dt * (u + u_full)

	# calculate dT
	Ti = temp
	Ti = np.clip(Ti, 1e3, 1e8)

	dtemp = 1e20
		



	teq = FindTeq(
	n_input=rho/mbar,
	T_guess_input=temp,
	func_type='KL19',
	T_min=1e3, T_max=1e8,
	Qbkg=data['Qbkg'],
	Q_footpoint=data['Q0'],
	L=data['L'],
	s=x_zone,
	sch=data['sch'],
	lambda_tot=data['lambda_q']
	)

	i = 0
	while np.max(dtemp) >= 1e-6 and i <= 20:
		Tim1 = Ti
		scriptL = (rho)*L_net((Ti+Tim1)/2, rho/mbar, func_type='KL19', Qbkg=data['Qbkg'], Q_footpoint=data['Q0'], L=data['L'], s=x_zone, sch=data['sch'], lambda_tot=data['lambda_q'])
		epsilon = 1e-10  # or use a context-aware small number
		denominator = cv * (Ti - teq) + epsilon
		sigma = (dt*scriptL)// denominator
		sigma_over_2 = .5*sigma
		Ti = (temp * (1 - sigma_over_2) + sigma * teq) / (1 + sigma_over_2)
		dtemp = np.abs(Ti - Tim1) 
		i = i+1
	deltaT = Ti - temp


	# solutions
	V_full = x_full[1:] - x_full[:-1]
	rho_full = M/V_full
	e_full = e + cv * deltaT
	p_full = (gamma-1)*rho_full*e_full
	temp_full = temp + deltaT

	# reset values at t^n
	x = x_half
	u = u_full
	V = V_full
	rho = rho_full
	e = e_full
	p = p_full
		
	# save values in h5 file
	save_full_fields_h5(file_path, cycle, x_full, u_full, rho_full, e_full, p_full, temp_full)

	# update time
	t += dt
	cycle += 1




	if cycle==Ncycles:
		break
		

