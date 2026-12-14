"""
Introducing the Loopy code.

A PDE solver for 1D Solar Coronal Loop Simulation - iteration scheme

Authors: Amanda Stricklan
Institution: Los Alamos National Laboratory
Contact: astricklan@lanl.gov
Los Alamos National Laboratory

Copyright 2025 Los Alamos National Security, LLC.

"""
##############################################################################################################
#
#                               Imports and Functions
#
###############################################################################################################

import matplotlib.pyplot as plt
import numpy as np
import h5py
import os


def L_net(T, n, func_type = 'SPEX', Qbkg=0, Q_footpoint=0, L=0, s=0, sch=0, lambda_tot=1):
    T = np.asarray(T)
    n = np.asarray(n)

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

        #add a default fallback condition to avoid mask mismatch errors
        conditions.append(np.full_like(T, True, dtype=bool))
        func.append(lambda T: 0 * T)

        Lambda = np.piecewise(T, conditions, func)
        Gamma = (n / 1e9)**(-2) * (10**-19.275 * (1e6)**-0.406)

    else:
        # Klimchuk & Luna (2019) 3-piece
        conds = [T >= 1e5,
                 (T >= 3e4) & (T < 1e5),
                 (T >= 2.9e4) & (T < 3e4)]
        Lambda = np.select(conds,
                           [10**(-18.75) * T**(-0.5),
                            10**(-36.25) * T**3,
                            10**(-25.518) * (T - 2.95e4)],
                           default=0.0) / 4.0
        Gamma = (Q_footpoint * np.exp((sch - s) / lambda_tot)
                 + Q_footpoint * np.exp((s - 2 * L - sch) / lambda_tot)
                 + Qbkg) / (n**2)

    return Lambda - Gamma


def apply_all_bc(rho, u, p, T, e, bc="fixed", left_fixed=None, right_fixed=None):
    """
    Apply boundary conditions to all variables including ghost zones.
    
    Parameters:
    - rho, p, T, e: Arrays of size N+2 (including ghost cells)
    - u: Array of size N+3 (staggered grid with ghost nodes)
    - bc: "reflecting" or "fixed"
    - left_fixed/right_fixed: Dictionaries with boundary values
    """
    # LEFT ghost cell (index 0)
    if bc == "reflecting":
        rho[0] = rho[1]
        p[0] = p[1]
        T[0] = T[1]
        e[0] = e[1]
        u[0] = -u[1]  # Reflecting boundary for velocity
        u[1] = 0.0    # Zero velocity at boundary
    elif bc == "fixed":
        assert left_fixed is not None
        rho[0] = left_fixed.get("rho", rho[1])
        p[0] = left_fixed.get("p", p[1])
        T[0] = left_fixed.get("T", T[1])
        e[0] = left_fixed.get("e", e[1])
        u[0] = left_fixed.get("u", -u[1])  # Ghost velocity
        u[1] = left_fixed.get("u_boundary", 0.0)  # Boundary velocity
    
    # RIGHT ghost cell (index -1)
    if bc == "reflecting":
        rho[-1] = rho[-2]
        p[-1] = p[-2]
        T[-1] = T[-2]
        e[-1] = e[-2]
        u[-1] = -u[-2]  # Reflecting boundary for velocity
        u[-2] = 0.0     # Zero velocity at boundary
    elif bc == "fixed":
        assert right_fixed is not None
        rho[-1] = right_fixed.get("rho", rho[-2])
        p[-1] = right_fixed.get("p", p[-2])
        T[-1] = right_fixed.get("T", T[-2])
        e[-1] = right_fixed.get("e", e[-2])
        u[-1] = right_fixed.get("u", -u[-2])  # Ghost velocity
        u[-2] = right_fixed.get("u_boundary", 0.0)  # Boundary velocity

def apply_coronal_loop_bc(rho, u, p, T, e, T_chromosphere=20000/1e6):
    """
    Apply coronal loop boundary conditions.
    
    Parameters:
    - rho, p, T, e: Arrays of size N+2 (including ghost cells)
    - u: Array of size N+3 (staggered grid with ghost nodes)
    - T_chromosphere: Fixed temperature at the footpoints (in code units)
    """
    # LEFT footpoint (chromosphere)
    T[0] = T_chromosphere  # Fixed chromospheric temperature
    
    # For subsonic outflow/inflow, extrapolate density
    if u[1] <= 0:  # Inflow from left boundary
        rho[0] = rho[1]  # Copy density from adjacent cell
    else:  # Outflow to left boundary
        rho[0] = rho[1]  # Simple extrapolation
    
    # Update pressure based on fixed temperature and extrapolated density
    p[0] = rho[0] * T[0]
    e[0] = p[0] / ((gamma - 1.0) * rho[0])
    
    # RIGHT footpoint (chromosphere)
    T[-1] = T_chromosphere  # Fixed chromospheric temperature
    
    # For subsonic outflow/inflow, extrapolate density
    if u[-2] >= 0:  # Inflow from right boundary
        rho[-1] = rho[-2]  # Copy density from adjacent cell
    else:  # Outflow to right boundary
        rho[-1] = rho[-2]  # Simple extrapolation
    
    # Update pressure based on fixed temperature and extrapolated density
    p[-1] = rho[-1] * T[-1]
    e[-1] = p[-1] / ((gamma - 1.0) * rho[-1])
    
    # For velocity, use zero-gradient condition at boundaries
    u[0]  = 0.0
    u[-1] = 0.0 
def save_full_fields_h5(file_path, cycle, time, T, n, dt, Lnet, x_centers):
    fname = os.path.join(file_path, f"output_cycle_{cycle:05d}.h5")
    with h5py.File(fname, 'w') as hf:
        hf.create_dataset('time', data=np.array([time]))
        hf.create_dataset('T', data=T)
        hf.create_dataset('n', data=n)
        hf.create_dataset('dt', data=dt)
        hf.create_dataset('Lnet', data=Lnet)
        hf.create_dataset('x', data=x_centers)

##############################################################################################################
#
#                               Main Simulation Loop
#
###############################################################################################################
	
file_path = '/Users/astricklan/Desktop/steady_state_loop1/'


f = h5py.File('/Users/astricklan/Desktop/ODE_ICs.h5', 'r')
var_list = ['T', 'n']

N                      = len(np.array(f['T'])) # resolution
courant_fac	   		   = 0.2 # cfl number
tEnd                   = 1.
Ncycles 			   = -1# break after this many cycles; if -1, don't break

boxsize   = 1.0           # code units

L_box_cgs = 8e9          # cm (physical size)
L0        = L_box_cgs / boxsize   # cm per code unit

# Now you can convert:
x_cgs   = 8e9            # physical position in cm
x_code  = x_cgs / L0       # convert to code units


k_B 				   = 1.380649e-16  # erg/K
m_H 				   = 1.6726e-24    # g
mbar 				   = 0.6 * m_H
gamma                  = 5/3 # ideal gas gamma
cv = (3 / 2) * k_B / mbar  # specific heat at constant volume [erg/g/K]
V0   = np.sqrt((k_B/mbar)*1e6)   #
t0   = L0 / V0
n0   = 1e9          # cm^-3
T0   = 1e6          # K
rho0 = mbar * n0    # g cm^-3
P0   = n0 * k_B * T0 # dyn/cm^2


# # Mesh
dx = boxsize / N # mesh cell size
x = np.linspace(0, boxsize, N+3)  # N+2 cell centers (including ghost cells)
x_centers = np.linspace(0.5*dx, boxsize-0.5*dx, N)  # N real cell centers



# Initialize arrays with proper dimensions
rho = np.zeros(N+2)  # Density at cell centers (including ghosts)
p = np.zeros(N+2)    # Pressure at cell centers (including ghosts)
T = np.zeros(N+2)    # Temperature at cell centers (including ghosts)
e = np.zeros(N+2)    # Internal energy at cell centers (including ghosts)
u = np.zeros(N+3)    # Velocity at nodes (including ghosts)

# Fill the real cells with initial data
rho[1:-1] = (mbar * np.array(f['n'])) / rho0  # Real cells only
T[1:-1] = np.array(f['T']) / T0               # Real cells only
p[1:-1] = rho[1:-1] * T[1:-1]                 # Real cells only
e[1:-1] = p[1:-1] / ((gamma - 1.0) * rho[1:-1])  # Real cells only
xL0, xR0 = float(x[0]), float(x[-1])

# Apply boundary conditions to set ghost cells
# Define boundary values
left_fixed = {
    "rho": rho[1],
    "p": p[1],
    "T": T[1],
    "e": e[1],
    "u": 0.0,
    "u_boundary": 0.0
}

right_fixed = {
    "rho": rho[-2],
    "p": p[-2],
    "T": T[-2],
    "e": e[-2],
    "u": 0.0,
    "u_boundary": 0.0
}

# Apply boundary conditions to initialize ghost cells
apply_all_bc(rho, u, p, T, e, bc="fixed", left_fixed=left_fixed, right_fixed=right_fixed)

# compute cell masses
V = x[1:] - x[:-1] # cell volume
M = rho*V # mass in each cell
M_nodal = np.ones_like(x)
M_nodal[1:-1] = 0.5*(M[1:] + M[:-1])


# boundary conditions 
u_full = u.copy()
M_nodal[0] = M[1]; M_nodal[-1] = M[-1]


outputCount = 0
cycle, t = 0, 0. # initial time

output_interval = 500 # save file every t = x
next_output_time = output_interval
Lnet = np.zeros(N)  # Initialize Lnet array
dt_hydro = 1e-6    # initial time step
save_full_fields_h5(file_path, cycle, t, T*T0, rho*rho0/mbar, dt_hydro, Lnet, x_centers)
############################################################ Simulation loop ############################################################
while t < tEnd:
    u[0] = 0.0
    u[-1] = 0.0
    x[0] = xL0
    x[-1] = xR0

    dxs   = x[1:] - x[:-1]                 # (Nc,)
    cs2   = np.maximum(gamma * p/rho, 0.0)
    c_c   = np.sqrt(cs2)
    dt_ac = courant_fac * np.min(dxs / (c_c + 1e-30))

    du    = u[1:] - u[:-1]                 # relative nodal speeds
    closing = np.maximum(0.0, -du)         # only when right node moves left faster
    dt_geo  = 0.9 * courant_fac * np.min(dxs / (closing + 1e-30))

    dt_hydro = min(dt_ac, dt_geo)
   
    # predictor step (half step update) for nodal quantities
    u_half = u
    x_half = x + 0.5*dt_hydro*u_half

    # calculate Lnet term
    T_cgs  = T0 * T            
    n_cgs  = rho*rho0/mbar  
    xc_code = 0.5 * (x_half[1:] + x_half[:-1])   # code-units centers
    s_cgs   = xc_code * L0                       # physical cm
    L_half  = L_box_cgs / 2.0                    # half-loop length in cm
    dt_try = dt_hydro       
    dt_sub = dt_sub = 0.1 * dt_try * t0       
    Tim1   = T_cgs.copy()
    dTemp  = 1e20
    i = 0
    while np.any(dTemp) >= 1 and i < 30:
        Tavg    = 0.5*(Tim1 + T_cgs)
        Lnet = L_net(Tavg, n_cgs,
                    func_type='KL19',
                    Qbkg=0, Q_footpoint=3e-3,
                    L=L_half,           # so 2*L = full loop length
                    s=s_cgs,            # <-- position, not width
                    sch=0.0,            # 0 puts heating peaks at both footpoints
                    lambda_tot=2e9)

        scriptL = (n_cgs/mbar)*Lnet # convert from Lnet to \mathcal{L}
        Ti      = -dt_sub*scriptL/cv + T_cgs

        dTemp   = abs(Ti - Tim1) # comparing previous Ti with new Ti
        BIGdT   = abs(Ti - T_cgs)
        j       = 0
        while np.any(BIGdT > 0.01 * T_cgs):
            dt_sub = dt_sub*.5
            #print("substepping, dt_sub = ", dt_sub)
            Ti     = -dt_sub*scriptL/cv + T_cgs
            BIGdT  = abs(Ti - T_cgs)
            j      = j+1
            if j > 10:
                #print("WARNING: substep limit reached")
                break
        # update Tim1 to compare with the next time step
        Tim1    = Ti
        i       = i+1

    Lnet_term = dt_sub * (n_cgs * Lnet) / (k_B * T0 * gamma)

	# predictor step (half step update) for zonal quantities
    V_half    = x_half[1:] - x_half[:-1]
    rho_half  = M/V_half 
    p_half    = p - rho*cs2*(V_half - V)/V 
    e_half    = e - (p_half)*(V_half-V) - Lnet_term
    temp_half = gamma*p_half/rho_half
    
    # corrector step for nodal quantities 
    u_full[1:-1] = u[1:-1] - (p_half[1:] - p_half[:-1])*dt_hydro/M_nodal[1:-1]
    x_full       = x + 0.5*(u + u_full)*dt_hydro

    # corrector step for zonal quantities 
    V_full       = x_full[1:] - x_full[:-1]
    # V_full = np.maximum(V_full, 1e-30 * dx)
    accepted = False
    
    for _ in range(8):  # up to 8 halvings
        # predictor
        u_half = u.copy()
        x_half = x + 0.5*dt_try*u_half
        V_half = x_half[1:] - x_half[:-1]

        if not np.all(V_half > 0.0):
            dt_try *= 0.5
            continue  # retry smaller dt

        rho_half = M / V_half
        # ... your cooling and p_half, e_half ...

        # corrector
        u_full = u.copy()
        u_full[1:-1] = u[1:-1] - (p_half[1:] - p_half[:-1])*dt_try/M_nodal[1:-1]
        u_full[0] = 0.0; u_full[-1] = 0.0

        x_full = x + 0.5*(u + u_full)*dt_try
        x_full[0] = xL0; x_full[-1] = xR0
        V_full = x_full[1:] - x_full[:-1]

        if not np.all(V_full > 0.0) or not np.all(np.isfinite(V_full)):
            dt_try *= 0.5
            continue  # retry smaller dt

        # finalize state with dt_try
        rho_full = M / V_full
        e_full   = e - (p_half)*(V_full - V) / (M + 1e-30) - Lnet_term  # (or + Delta_e if you use the specific-energy cooling)
        p_full   = (gamma - 1.0) * rho_full * e_full
        T_full   = p_full / rho_full

        # commit
        x, u = x_full, u_full
        V, rho, e, p, T = V_full, rho_full, e_full, p_full, T_full

        accepted = True
        dt_hydro = dt_try
        break

    if not accepted:
        raise RuntimeError("Step could not be made monotone after 8 retries.")

    rho_full     = M/V_full
    e_full       = e - (p_half)*(V_full-V) - Lnet_term
    p_full       = ((gamma-1)*rho_full*e_full)
    temp_full    = gamma*p_full/rho_full

# --- commit ---
    x, u = x_full, u_full
    V, rho, e, p, T = V_full, rho_full, e_full, p_full, temp_full
    # Apply boundary conditions after each update
    apply_coronal_loop_bc(rho, u, p, T, e, T_chromosphere=30085/T0)

    # update time
    t     += dt_hydro
    cycle += 1

    if cycle >= next_output_time:
        print("time = {}, cycle = {}, n = {:.5e}, T = {:.8f}".format(t, cycle,rho[1]*rho0/mbar, T0*T[1]))
        save_full_fields_h5(file_path, cycle, t, T*T0, rho*rho0/mbar, dt_hydro, Lnet, x_centers)
        next_output_time += output_interval

    if cycle==Ncycles:
        break


