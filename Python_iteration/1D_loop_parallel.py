"""
1D coronal loop model, parallelized with Numba. Solves the hydrodynamic equations with radiative losses, using a subcycling/iteration approach for the cooling term. 
The code supports both fresh starts from initial conditions and restarts from saved states.

Note: This version includes Numba optimizations for performance.

Created by: Amanda Stricklan (astricklan@lanl.gov)
Last Modified by: Amanda Stricklan (astricklan@lanl.gov)
Last Updated: Feb. 17, 2026

Copyright 2025 Los Alamos National Security, LLC.
"""
##############################################################################################################
#
#                               Imports and Functions
#
###############################################################################################################
import numpy as np
import h5py
import os
import glob, re
from numba import jit, prange

@jit(nopython=True, parallel=False)
def L_net_numba(T, n, func_type, Qbkg, Q_footpoint, L, s, sch, lambda_tot):
    """Numba-optimized version of L_net function"""
    result = np.zeros_like(T)
    
    if func_type == 'KL19':
        for i in range(len(T)):
            if T[i] >= 1e5:
                Lambda = 10**(-18.75) * T[i]**(-0.5) / 4.0
            elif T[i] >= 3e4:
                Lambda = 10**(-36.25) * T[i]**3 / 4.0
            elif T[i] >= 2.9e4:
                Lambda = 10**(-25.518) * (T[i] - 2.95e4) / 4.0
            else:
                Lambda = 0.0
                
            Gamma = (Q_footpoint * np.exp((sch - s[i]) / lambda_tot) + 
                    Q_footpoint * np.exp((s[i] - 2 * L - sch) / lambda_tot) + 
                    Qbkg) / (n[i]**2)
                    
            result[i] = Lambda - Gamma
    
    elif func_type == 'KI02':
        for i in range(len(T)):
            Lambda = 2e-26 * (
                1e7 * np.exp(-1.184e5 / (T[i] + 1000.0)) +
                1.4e-2 * np.sqrt(T[i]) * np.exp(-92.0 / T[i])
            )
            Gamma = 2e-26 / n[i]
            result[i] = Lambda - Gamma
    
    elif func_type == 'SPEX':
        for i in range(len(T)):
            if 10 < T[i] < 10**1.422:
                Lambda = 10**(-35.314) * T[i]**5.452
            elif 10**1.422 < T[i] < 10**2.806:
                Lambda = 10**(-29.195) * T[i]**1.150
            elif 10**2.806 < T[i] < 10**3.980:
                Lambda = 10**(-26.912) * T[i]**0.337
            elif 10**3.980 < T[i] < 10**4.177:
                Lambda = 10**(-108.273) * T[i]**20.777
            elif 10**4.177 < T[i] < 10**4.443:
                Lambda = 10**(-18.971) * T[i]**(-0.602)
            elif 10**4.443 < T[i] < 10**4.832:
                Lambda = 10**(-32.19) * T[i]**2.374
            elif 10**4.832 < T[i] < 10**5.397:
                Lambda = 10**(-21.217) * T[i]**0.102
            elif 10**5.397 < T[i] < 10**5.570:
                Lambda = 10**(-0.247) * T[i]**(-3.784)
            elif 10**5.570 < T[i] < 10**5.890:
                Lambda = 10**(-15.415) * T[i]**(-1.061)
            elif 10**5.890 < T[i] < 10**6.323:
                Lambda = 10**(-19.275) * T[i]**(-0.406)
            elif 10**6.323 < T[i] < 10**6.505:
                Lambda = 10**(-9.387) * T[i]**(-1.992)
            elif 10**6.505 < T[i] < 10**6.941:
                Lambda = 10**(-22.476) * T[i]**0.020
            elif 10**6.941 < T[i] < 10**7.385:
                Lambda = 10**(-17.437) * T[i]**(-0.706)
            elif 10**7.385 < T[i] < 10**8.160:
                Lambda = 10**(-25.026) * T[i]**0.321
            else:
                Lambda = 0.0
                
            Gamma = (n[i] / 1e9)**(-2) * (10**-19.275 * (1e6)**-0.406)
            result[i] = Lambda - Gamma
    
    return result

@jit(nopython=True, parallel=False)
def cooling_step(T_cgs, n_cgs, s_cgs, L_half, dt_sub_initial, cv, mbar):
    # Initialize arrays
    Tim1 = T_cgs.copy()
    Ti = T_cgs.copy()
    final_Lnet = np.zeros_like(T_cgs)
    

    # Pre-compute constants
    dt_sub = dt_sub_initial
    
    # Early exit check - compute once outside the loop
    dTemp = np.ones_like(T_cgs) * 1e20
    
    for iter in range(30):
        if not np.any(dTemp >= 1):
            break
            
        # Compute average temperature
        Tavg = 0.5 * (Tim1 + T_cgs)
        
        # Get Lnet values
        Lnet = L_net_numba(Tavg, n_cgs, 'KL19',Qbkg=2.4e-4, Q_footpoint=2.66e-3,
                            L=L_half, s=s_cgs, sch=4.5e9, lambda_tot=8e8)
        final_Lnet = Lnet  # No need to copy, just assign
        
        # Compute script L and temperature change
        scriptL = (n_cgs/mbar) * Lnet
        Ti = -dt_sub * scriptL/cv + T_cgs
        
        # Check convergence
        dTemp = np.abs(Ti - Tim1)
        BIGdT = np.abs(Ti - T_cgs)
        
        # Adaptive time stepping if needed
        if np.any(BIGdT > 0.01 * T_cgs):
            dt_sub_local = dt_sub
            for j in range(10):
                if not np.any(BIGdT > 0.01 * T_cgs):
                    break
                dt_sub_local *= 0.5
                Ti = -dt_sub_local * scriptL/cv + T_cgs
                BIGdT = np.abs(Ti - T_cgs)
        
        # Update for next iteration
        Tim1 = Ti
    
    return Ti, final_Lnet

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
        u[0] = left_fixed.get("u", u[1])         # zero-gradient-ish
        u[1] = left_fixed.get("u_boundary", u[1])
    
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
        u[-1] = right_fixed.get("u", u[-2])
        u[-2] = right_fixed.get("u_boundary", u[-2])

def apply_coronal_loop_bc(rho, u, p, T, e,
                          gamma = 5/3,
                          T_chromosphere=3.090e+04/1e6,
                          p_base_left=None,
                          p_base_right=None,
                          store_total_energy=False):

    if p_base_left  is None:  p_base_left  = p[1]
    if p_base_right is None:  p_base_right = p[-2]

    # LEFT footpoint
    u[0] = u[1]
    T[0] = T_chromosphere
    p[0] = p_base_left
    # do NOT touch rho[0] here
    if store_total_energy:
        e[0] = p[0]/(gamma-1.0) + 0.5 * rho[0] * u[0]*u[0]
    else:
        e[0] = p[0]/((gamma-1.0)*rho[0])

    # RIGHT footpoint
    u[-1] = u[-2]
    T[-1] = T_chromosphere
    p[-1] = p_base_right
    # do NOT touch rho[-1] here
    if store_total_energy:
        e[-1] = p[-1]/(gamma-1.0) + 0.5 * rho[-1] * u[-1]*u[-1]
    else:
        e[-1] = p[-1]/((gamma-1.0)*rho[-1])

def save_full_fields_h5(file_path, cycle, time, T_cgs, n_cgs, dt, Lnet, x_centers, u):
    """Save (T, n) in CGS (your current convention), centers as 'x' (legacy)."""
    os.makedirs(file_path, exist_ok=True)
    fname = os.path.join(file_path, f"output_cycle_{cycle:05d}.h5")
    with h5py.File(fname, 'w') as hf:
        hf.create_dataset('time', data=np.array([time]))
        hf.create_dataset('cycle', data=np.array([cycle]))
        hf.create_dataset('T', data=T_cgs)      # CGS
        hf.create_dataset('n', data=n_cgs)      # CGS
        hf.create_dataset('dt', data=np.array([dt]))
        hf.create_dataset('Lnet', data=Lnet)    # interior length N
        hf.create_dataset('x', data=x_centers)  # centers (incl. ghosts), legacy name
        hf.create_dataset('u', data=u)          # nodes incl. ghosts

def find_latest_output(dirpath, pattern="output_cycle_*.h5"):
    files = glob.glob(os.path.join(dirpath, pattern))
    if not files:
        raise FileNotFoundError(f"No restart files found in {dirpath}")
    def cyc(f):
        m = re.search(r'output_cycle_(\d+)\.h5$', os.path.basename(f))
        return int(m.group(1)) if m else -1
    files_c = [f for f in files if cyc(f) >= 0]
    return max(files_c, key=cyc) if files_c else max(files, key=os.path.getmtime)

def load_restart_h5(fname):
    """Load your legacy save format (T_cgs, n_cgs, x=centers, u, optional cycle/dt)."""
    with h5py.File(fname, 'r') as hf:
        out = {}
        out['time']      = float(hf['time'][0]) if 'time' in hf else 0.0
        out['cycle']     = int(hf['cycle'][0])  if 'cycle' in hf else 0
        out['T_cgs']     = np.array(hf['T'][:])
        out['n_cgs']     = np.array(hf['n'][:])
        # centers were saved under 'x' in your writer
        out['x_centers'] = np.array(hf['x'][:]) if 'x' in hf else np.array(hf['x_centers'][:])
        out['u']         = np.array(hf['u'][:])
        out['dt']        = float(hf['dt'][0])   if 'dt' in hf else None
        out['Lnet']      = np.array(hf['Lnet'][:]) if 'Lnet' in hf else None
        return out

def build_mesh_from_edges(edges_code):
    """
    edges_code: (Ne,) strictly increasing edges in code units.
    Returns:
      x_nodes   : (Ne+2,) nodes incl. 2 ghost nodes
      x_centers : (Ne+1,) centers incl. 2 ghost centers
    """
    e = np.asarray(edges_code, float).ravel()
    if e.size < 2:
        raise ValueError("Need at least 2 edges.")
    if not np.all(np.diff(e) > 0):
        bad = np.where(np.diff(e) <= 0)[0][:10]
        raise ValueError(f"Non-increasing edges at indices: {bad.tolist()}")
    
    x_nodes = np.empty(e.size + 2, float)
    x_nodes[1:-1] = e
    x_nodes[0]    = 2*e[0]  - e[1]
    x_nodes[-1]   = 2*e[-1] - e[-2]
    
    x_centers = 0.5 * (x_nodes[1:] + x_nodes[:-1])
    return x_nodes, x_centers

def centers_to_nodes(xc):
    """Reconstruct nodes from centers (both include ghosts)."""
    x_nodes = np.zeros(xc.size + 1)
    x_nodes[1:-1] = 0.5 * (xc[:-1] + xc[1:])
    x_nodes[0]  = x_nodes[1]  - (x_nodes[2]  - x_nodes[1])
    x_nodes[-1] = x_nodes[-2] + (x_nodes[-2] - x_nodes[-3])
    return x_nodes

def load_mesh_and_ic_from_file(h5path, atol=1.0):
    """
    Load edges x (cgs), T, n from file. Handles both cell-centered (len=Ne-1)
    and edge/node-centered (len=Ne) T,n. Deduplicates near-equal edges and
    returns strictly increasing edges plus cell-centered T,n.
    """
    with h5py.File(h5path, 'r') as f:
        edges_cgs = np.asarray(f['x'], float).ravel()
        T_raw     = np.asarray(f['T'], float).ravel()
        n_raw     = np.asarray(f['n'], float).ravel()
    
    Ne = edges_cgs.size
    NT = T_raw.size
    if n_raw.size != NT:
        raise ValueError("T and n must have the same length.")
    
    # Case A: T,n are cell-centered (length = Ne-1)
    if NT == Ne - 1:
        widths = np.diff(edges_cgs)
        keep   = widths > atol  # keep only positive-width cells
        if keep.sum() != NT:
            # prune bad cells and corresponding interior edges
            T_cells = T_raw[keep]
            n_cells = n_raw[keep]
            new_edges = np.empty(keep.sum() + 1, float)
            new_edges[0]  = edges_cgs[0]
            new_edges[1:] = edges_cgs[1:][keep]
        else:
            T_cells  = T_raw
            n_cells  = n_raw
            new_edges = edges_cgs
    
    # Case B: T,n are edge-centered (length = Ne)
    elif NT == Ne:
        # Deduplicate edges (keep first of any duplicates/near-duplicates)
        step = np.diff(edges_cgs)
        keep_edge = np.concatenate(([True], step > atol))
        edges_cgs = edges_cgs[keep_edge]
        T_edge    = T_raw[keep_edge]
        n_edge    = n_raw[keep_edge]
        
        if not np.all(np.diff(edges_cgs) > 0):
            bad = np.where(np.diff(edges_cgs) <= 0)[0][:10]
            raise ValueError(f"edges must be strictly increasing after deduplication; bad at {bad.tolist()}")
        
        # Convert edge-based fields to cell-centered by averaging neighbors
        T_cells  = 0.5 * (T_edge[:-1] + T_edge[1:])
        n_cells  = 0.5 * (n_edge[:-1] + n_edge[1:])
        new_edges = edges_cgs
    
    else:
        raise ValueError(
            f"Unexpected sizes: len(x_edges)={Ne}, len(T)={NT}. "
            "Expected T,n length == Ne-1 (cells) or Ne (edges)."
        )
    
    return new_edges, T_cells, n_cells
	
##############################################################################################################
#
#                               Main Simulation Setup (+Restart Switch)
#
###############################################################################################################

# Files
folder_name = "steady_state_loop1"
os.makedirs(folder_name, exist_ok=True)
file_path = './steady_state_loop1/'
ic_file   = './ODE_output_ics.h5'

# Controls
courant_fac = 0.2
tEnd        = 1
Ncycles     = -1
boxsize     = 1.0  # code units
output_interval = 1e3

# Units/scales
k_B  = 1.380649e-16
m_H  = 1.6726e-24
mbar = 0.6 * m_H
gamma = 5.0/3.0
cv    = (3.0/2.0) * k_B / mbar
V0    = np.sqrt((k_B/mbar)*1e6)
n0    = 1e9
T0    = 1e6
rho0  = mbar * n0
P0    = n0 * k_B * T0

# --- Load IC mesh to define scales ---
x_edges_cgs, T_cgs_cells, n_cgs_cells = load_mesh_and_ic_from_file(ic_file, atol=1.0)
N = T_cgs_cells.size
L_box_cgs = x_edges_cgs[-1] - x_edges_cgs[0]
L0        = L_box_cgs / boxsize
t0        = L0 / V0


# -------------------- Restart switch --------------------
START_MODE   = "ic"          # "ic" or "restart"
RESTART_FILE = "latest"      # "latest" or explicit path to a saved .h5

if START_MODE == "ic":
    # Build solver mesh (code units, shift so left edge=0)
    x_edges_code = (x_edges_cgs - x_edges_cgs[0]) / L0
    x, x_centers = build_mesh_from_edges(x_edges_code)   # x: nodes (N+3), x_centers: (N+2)

    # Allocate state arrays (centers incl. ghosts)
    rho = np.zeros(N+2)   # code units
    p   = np.zeros(N+2)
    T   = np.zeros(N+2)
    e   = np.zeros(N+2)
    u   = np.zeros(N+3)   # nodes incl. ghosts

    # ICs in code units  (rho_code = n/n0 because rho0 = mbar*n0)
    rho[1:-1] = (mbar * n_cgs_cells) / rho0     # = n_cgs/n0
    T[1:-1]   = T_cgs_cells / T0
    p[1:-1]   = rho[1:-1] * T[1:-1]
    e[1:-1]   = p[1:-1] / ((gamma - 1.0) * rho[1:-1])

    # counters
    cycle = 0
    t     = 0.0
    dt_hydro = 1e-6
    next_output_time = 10

else:  # START_MODE == "restart"
    # pick file
    if RESTART_FILE == "latest":
        RESTART_FILE = find_latest_output(file_path)
    r = load_restart_h5(RESTART_FILE)

    # Mesh: centers saved as 'x' in your writer; reconstruct nodes if needed
    x_centers = r['x_centers'].copy()
    x = centers_to_nodes(x_centers)

    # Sizes
    N = x_centers.size - 2

    # State: convert from CGS back to code units
    T  = r['T_cgs'].copy() / T0
    n_cgs = r['n_cgs'].copy()
    rho = (mbar * n_cgs) / rho0            # = n_cgs / n0 (code)
    u   = r['u'].copy()

    p = rho * T
    e = p / ((gamma - 1.0) * rho)

    # counters
    t          = r['time']
    cycle      = r['cycle']
    dt_hydro   = r['dt'] if r['dt'] is not None else 1e-6
    next_output_time = cycle + output_interval

# Boundaries (initialize once; BCs will refresh each step)
left_fixed  = {"rho": rho[1],  "p": p[1],  "T": T[1],  "e": e[1],  "u": u[1],  "u_boundary": u[1]}
right_fixed = {"rho": rho[-2], "p": p[-2], "T": T[-2], "e": e[-2], "u": u[-2], "u_boundary": u[-2]}
apply_all_bc(rho, u, p, T, e, bc="fixed", left_fixed=left_fixed, right_fixed=right_fixed)

# Warm up Numba (optional)
_ = cooling_step(np.array([1.0]), np.array([1.0]), np.array([1.0]), 1.0, 1.0, cv, mbar)
Lnet = np.zeros(N)
##############################################################################################################
#
#                               Main Simulation Loop
#
##############################################################################################################

while t < tEnd:
    # CFL time step
    dxs   = x[1:] - x[:-1]
    u_avg = 0.5*(u[1:] + u[:-1])
    cs    = np.sqrt(gamma * p / rho)
    dt_hydro = courant_fac * np.min(dxs / (cs + np.abs(u_avg) + 1e-30))
    cs2 = gamma*p/rho

    # centers for heating/cooling (already centers incl. ghosts)
    xc_code = x_centers
    s_cgs   = xc_code * L0
    L_half  = L_box_cgs / 2.0

    # Convert to physical units for cooling calculation
    T_cgs = T0 * T
    n_cgs = rho * rho0 / mbar

    # Cooling step (subcycle)
    dt_sub = dt_hydro * 0.1
    Ti, Lnet_values = cooling_step(T_cgs, n_cgs, s_cgs, L_half, dt_sub, cv, mbar)

    # Update state from cooling
    T = Ti / T0                                # new T
    p = rho * T                                # EOS

    # let rho respond to new p,T
    rho[1:-1] = p[1:-1] / np.maximum(T[1:-1], 1e-20)
    rho[0]    = rho[1]
    rho[-1]   = rho[-2]

    e = p / ((gamma - 1.0) * rho)

    # Store interior Lnet only
    Lnet = Lnet_values[1:-1]

    # Apply boundary conditions (chromospheric reservoirs)
    apply_coronal_loop_bc(rho, u, p, T, e)

    # Advance time/cycle
    t += dt_hydro
    cycle += 1

    # Output (note:currently save CGS for T and n)
    if cycle >= next_output_time:
        mid_idx = N//2 + 1
        print("% time = {:.5e}/{}, T midpoint = {:.10e}".format(t, tEnd, T[mid_idx]*T0))
        save_full_fields_h5(file_path, cycle, t, T*T0, rho*rho0/mbar, dt_hydro, Lnet, x_centers, u)
        next_output_time += output_interval

    if cycle >= Ncycles and Ncycles > 0:
        break
