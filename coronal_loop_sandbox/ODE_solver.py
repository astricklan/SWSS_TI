import numpy as np
from matplotlib import pylab as plt
import h5py
from scipy.integrate import solve_bvp

# ----------------------------
# Required Functions
# ----------------------------

def L_net(T, n, func_type='SPEX', Qbkg=0, Q_footpoint=0, L=0, s=0, sch=0, lambda_tot=1):
    T = np.asarray(T)
    n = np.asarray(n)
    T = np.maximum(T, 1e-8)  # safety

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

    else:  # 'KL19' style 3-piece
        conditions = [
            (T >= 1e5),
            (T >= 3e4) & (T < 1e5),
            (T >= 2.9e4) & (T < 3e4)
        ]
        func = [
            lambda T: 10**(-18.75) * T**(-0.5) / 4.0,
            lambda T: 10**(-36.25) * T**3      / 4.0,
            lambda T: 10**(-25.518) * (T - 2.95e4) / 4.0
        ]
        # fallback (elsewhere)
        conditions.append(np.full_like(T, False, dtype=bool))
        func.append(lambda T: np.zeros_like(T))
        Lambda = np.piecewise(T, conditions, func)

        # heating / geometry
        s = np.asarray(s)  # allow array
        Gamma = (Q_footpoint * np.exp((sch - s) / lambda_tot)
                 + Q_footpoint * np.exp((s - 2 * L - sch) / lambda_tot)
                 + Qbkg) / (n**2)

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



#######################################################################################################
#
#                                   ODE solver for static loop profiles       
#
#######################################################################################################

loop = 'loop1'

# ----------------------------
# Physical constants (cgs)
# ----------------------------
chi = 6.8e-7
mu  = 0.6
mh  = 1.6726e-24    # g
kb  = 1.380649e-16  # erg/K
g0  = 2.74e4        # cm/s^2

# ----------------------------
# Problem setup
# ----------------------------
L_dom  = 8e9        # cm, HALF-loop length (we solve [0, L_dom])
N      = 500        # nodes for initial mesh (can increase after it works)
alpha  = 1.5        # >1 clusters toward x=0
n_foot = 1.0e11     # cm^-3
if loop == 'loop2':
    T_foot = FindTeq(n_foot, 5e4, func_type = 'KL19', Qbkg=2.4e-4, Q_footpoint=2.66e-3,
                            L=4e9, s=0, sch=4.5e9, lambda_tot=8e8)[0] + 100
else:   
    T_foot = FindTeq(n_foot, 5e4, func_type = 'KL19', Qbkg=0, Q_footpoint=3e-3,
                          L=4e9, s=0, sch=5e9, lambda_tot=2e9)[0] + 100

print("Footpoint BCs:", "\n", "T_foot = {:.2e} ".format(T_foot),"[K]","\n","n_foot = {:.2e} ".format(n_foot),"[cm^-3]")

T_min = 8.0e3
n_min = 1.0e7

# ----------------------------
# Smooth stretching toward x=0
# ----------------------------
def stretch_left(N, L, alpha=3.0):
    s = np.linspace(0.0, 1.0, N)
    return L * (s**alpha)

x = stretch_left(N, L_dom, alpha=alpha)

# ----------------------------
# Your radiative loss (wrap with floors to avoid NaNs/inf)
# ----------------------------
def L_net_safe(T, n, **kwargs):
    T = np.maximum(T, T_min)
    n = np.maximum(n, n_min)
    return L_net(T, n, **kwargs)  # uses your existing L_net in scope

# ----------------------------
# ODE system (half loop)
# y = [T, dT/dx, n]
# ----------------------------
USE_SIMPLE_LOSS_FIRST = True  # set False to go straight to your KL19

def fun(xloc, y, L_tot=L_dom):
    T    = y[0]
    dTdx = y[1]
    n    = y[2]

    # Guard against non-physical values inside the ODE
    Tph  = np.maximum(T, T_min)
    nph  = np.maximum(n, n_min)

    if USE_SIMPLE_LOSS_FIRST:
        # gentler to start: no position-dependent heating
        Lnet = L_net_safe(Tph, nph, func_type='SPEX')
    else:
        if loop == 'loop2':
                Lnet = L_net_safe(Tph, nph, func_type='KL19',
                                Qbkg=2.4e-4, Q_footpoint=2.66e-3,
                                L=4e9, s=xloc, sch=4.5e9, lambda_tot=8e8)
        else:
                Lnet = L_net_safe(Tph, nph, func_type='KL19',
                                    Qbkg=0, Q_footpoint=3e-3,
                                    L=4e9, s=xloc, sch=5e9, lambda_tot=2e9)

    g    = g0 * np.sin(np.pi * xloc / L_tot)

    dT   = dTdx
    ddT  = (nph**2 * Lnet / (chi * Tph**2.5)) - 2.5 * (dTdx**2) / Tph
    dn   = - (nph / Tph) * (dTdx + (mu * mh * g) / kb)

    return np.vstack((dT, ddT, dn))

# ----------------------------
# Boundary conditions
# Footpoint (x=0): T=T_foot, n=n_foot
# Apex (x=L): dT/dx = 0 (Neumann)
# ----------------------------
def bc(ya, yb):
    return np.array([
        ya[0] - T_foot,  # T(0) = T_foot
        yb[1],           # dT/dx(L) = 0
        ya[2] - n_foot   # n(0) = n_foot
    ])

# ----------------------------
# Direlect Boundary conditions
# ----------------------------
# def bc(ya, yb):
#     return np.array([
#         ya[0] - 1e4,  #T at footpoint
#         yb[0] - 1e6,  #T at apex
#         ya[2] - 1e11, #n at footpoint
#         yb[2] - 2e9   #n at apex
#     ])

# ----------------------------
# Initial guess (nearly isobaric)
# ----------------------------
T_apex_guess = 1.5e6  # try 1–2 MK
# smooth monotone ramp footpoint->apex on stretched x
s = x / L_dom
T_guess = T_foot + (T_apex_guess - T_foot) * s**0.8
# constant pressure guess
p0 = kb * n_foot * T_foot
n_guess = np.clip(p0/(kb*np.maximum(T_guess, T_min)), n_min, 1e12)
# derivative
dTdx_guess = np.gradient(T_guess, x, edge_order=2)

y_guess = np.vstack((T_guess, dTdx_guess, n_guess))

# ----------------------------
# Solve BVP on [0, L_dom]
# ----------------------------
sol = solve_bvp(fun, bc, x, y_guess, tol=3e-3, max_nodes=200000, verbose=2)

# If that worked, you can refine with your full KL19 heating:
if sol.success and USE_SIMPLE_LOSS_FIRST:
    USE_SIMPLE_LOSS_FIRST = False
    # use previous solution as a new initial guess on same mesh
    y_guess2 = sol.y.copy()
    sol = solve_bvp(fun, bc, sol.x, y_guess2, tol=1e-3, max_nodes=300000, verbose=2)

# ----------------------------
# Mirror to get full loop for plotting
# ----------------------------
if sol.success:
    x_half = sol.x
    T_half = sol.y[0]
    n_half = sol.y[2]

    x_tot = np.concatenate((x_half, 2*L_dom - x_half[::-1]))
    T_tot = np.concatenate((T_half, T_half[::-1]))
    n_tot = np.concatenate((n_half, n_half[::-1]))

    fig, ax = plt.subplots(1, 1, figsize=(9, 4.5), sharex=True)

    ax.plot(x_tot, T_tot, color='tab:red', marker='.', lw=1.2, label=r'$T(x)$')
    ax.set_ylabel(r'$T(x)$ [K]', color='tab:red')
    ax.set_yscale('log')
    ax.tick_params(axis='y', labelcolor='tab:red')

    ax2 = ax.twinx()
    ax2.plot(x_tot, n_tot, color='tab:blue', marker='.', lw=1.2, label=r'$n(x)$')
    ax2.set_ylabel(r'$n(x)$ [cm$^{-3}$]', color='tab:blue')
    ax2.set_yscale('log')
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    ax.set_xlabel(r'$x\ \mathrm{[cm]}$')
    ax.set_title('Temperature and Density Profiles (stretched mesh)')
    fig.tight_layout()
    plt.savefig('ODE_output_profile.png', dpi=300)

    hf = h5py.File('ODE_output_ics.h5', 'w')
    hf.create_dataset('T', data=T_tot)
    hf.create_dataset('n', data=n_tot) 
    hf.create_dataset('x', data=x_tot) 
    hf.close()
else:
    print("Solver failed:", sol.message)
