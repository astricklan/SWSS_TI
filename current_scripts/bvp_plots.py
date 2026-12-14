import numpy as np
from matplotlib import pylab as plt
from scipy.integrate import solve_bvp

plt.style.use('/Users/astricklan/Documents/figaxe.mplstyle')

#define constants
chi = 6.8e-7
const = 10**-19.275 * (1e6)**-0.406  

def L_net(T, n, func_type = 'SPEX'):
    #safety clamp
    T = np.asarray(T)
    T = np.maximum(T, 1e-8)

    if func_type == 'KI02':
        Lambda = 2e-26 * (
            1e7 * np.exp(-1.184e5 / (T + 1000.0)) +
            1.4e-2 * np.sqrt(T) * np.exp(-92.0 / T)
        )
        Gamma = 2e-26 / n

    else:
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

    return Lambda - Gamma

#ODEs: [T, T', n, n']
def fun(x, y):
    T = np.clip(y[0], 1e4, 1e8)
    dTdx = y[1]
    n = np.clip(y[2], 1e7, 1e12)
    Lnet = L_net(T, n)
    mu = 0.6
    mh = 1.67e-24  # g
    kb = 1.38e-16  # erg/K
    g0 = 27400.0    # cm/s^2
    g = g0 * np.sin(np.pi * x / x[-1])
    
    dT = dTdx
    ddT = (n**2 * Lnet / (chi * T**(5/2))) - (5/2) * (dTdx**2) / T
    dn = - (n / T) * (dTdx + (mu * mh * g) / kb)
    
    return np.vstack((dT, ddT, dn))

#boundary conditions: T and n at both ends
def bc(ya, yb):
    return np.array([
        ya[0] - 1e4,   # T at footpoint
        yb[1],         # dT/dx = 0 at apex - Neumann
        ya[2] - 1e11   # n at footpoint
    ])

# Domain and initial guess
N = 1000
x = np.linspace(0, 5e9, N)
T_guess = np.full_like(x, 1e5)
dTdx_guess = np.gradient(T_guess, x)
n_guess = np.full_like(x, 1e10)

dTdx_guess[-1] = 0 # Neumann

# Stack initial guess
y_guess = np.vstack((T_guess, dTdx_guess, n_guess))

# Solve BVP
sol = solve_bvp(fun, bc, x, y_guess, verbose=2, max_nodes=100000, tol=1e-3)




# Plot
if sol.success:
# Top panel: T and n
    fig, ax = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    # Top panel: T and n
    ax[0].plot(sol.x, sol.y[0], label=r'$T(x)$')
    ax[0].plot(sol.x, sol.y[2], label=r'$n(x)$')
    ax[0].set_ylabel('Value')
    ax[0].set_yscale('log')
    ax[0].legend()
    ax[0].set_title('Temperature and Density Profiles')

    # Bottom panel: dT/dx and dn/dx
    ax[1].plot(sol.x, sol.y[1], label=r'$\frac{dT}{dx}$')
    ax[1].plot(sol.x, np.gradient(sol.y[2], sol.x), label=r'$\frac{dn}{dx}$')
    ax[1].set_yscale('symlog')
    ax[1].set_xlabel('x [cm]')
    ax[1].set_ylabel('Gradient')
    ax[1].legend()

    plt.tight_layout()
    plt.show()

else:
    print("Solver failed:", sol.message)


######################################### COMPARISON ########################################

T = sol.y[0]
dTdx = sol.y[1]
n = sol.y[2]
x = sol.x

# numeric
d2Tdx2_numeric = np.gradient(dTdx, x)
dndx_numeric = np.gradient(n, x)

# Constants
chi = 6.8e-7
kb = 1.380649e-16
mh = 1.6726e-24
mu = 0.6
mbar = mu * mh
g0 = 27400.0

g = g0 * np.sin(np.pi * (x / x[-1]))
Lnet = L_net(T, n, func_type='SPEX')

# ODE
d2Tdx2 = ((n**2/chi) * Lnet - 2.5*T**1.5 * dTdx**2)/(T**2.5+1e-6)
dndx = -(n/T) * (dTdx + (mbar*g/kb))


fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

# --- Top panel: d²T/dx² comparison ---
ax1 = ax[0]
ax1.scatter(x, d2Tdx2_numeric, color='grey', alpha=0.5, s=10, label=r"Numerical $d^2T/dx^2$")
ax1.scatter(x, d2Tdx2, color='black', s=1, label=r"ODE $d^2T/dx^2$")
ax1.set_ylabel(r"$d^2T/dx^2$")
ax1.legend(loc="lower right")

# Twin y-axis for T(x)
ax1_twin = ax1.twinx()
ax1_twin.plot(x, T, color='red', label=r"$T(x)$", linewidth=1)
ax1_twin.set_ylabel(r"$T(x)$", color='red')
ax1_twin.tick_params(axis='y', labelcolor='red')
ax1_twin.set_yscale('symlog')

# --- Bottom panel: dn/dx comparison ---
ax2 = ax[1]
ax2.scatter(x, dndx_numeric, color='grey', alpha=0.5, s=10, label=r"Numerical $dn/dx$")
ax2.scatter(x, dndx, color='black', s=1, label=r"ODE $dn/dx$")
ax2.set_xlabel("x")
ax2.set_ylabel(r"$dn/dx$")
ax2.legend(loc="lower right")
ax2.set_yscale('symlog')

# Twin y-axis for n(x)
ax2_twin = ax2.twinx()
ax2_twin.plot(x, n, color='blue', label=r"$n(x)$", linewidth=1)
ax2_twin.set_ylabel(r"$n(x)$", color='blue')
ax2_twin.tick_params(axis='y', labelcolor='blue')
ax2_twin.set_yscale('symlog')

plt.tight_layout()
plt.show()

######################################### ERROR ########################################

T = sol.y[0]
dTdx = sol.y[1]
n = sol.y[2]
x = sol.x

# numeric
d2Tdx2_numeric = np.gradient(dTdx, x)
dndx_numeric = np.gradient(n, x)

# Constants
chi = 6.8e-7
kb = 1.380649e-16
mh = 1.6726e-24
mu = 0.6
mbar = mu * mh
g0 = 27400.0

g = g0 * np.sin(np.pi * (x / x[-1]))
Lnet = L_net(T, n, func_type='SPEX')

# ODE
d2Tdx2 = ((n**2/chi) * Lnet - 2.5*T**1.5 * dTdx**2)/(T**2.5+1e-6)
dndx = -(n/T) * (dTdx + (mbar*g/kb))



ode2_error = np.abs(d2Tdx2_numeric - d2Tdx2)
ode3_error = np.abs(dndx_numeric - dndx)

rel2_error = ode2_error / (np.abs(d2Tdx2) + 1e-20)
rel3_error = ode3_error / (np.abs(dndx) + 1e-20)

plt.figure(figsize=(7, 3))
plt.plot(x, rel2_error, label=r'error $d^2T/dx^2$')
plt.plot(x, rel3_error, label=r'error $dn/dx$')
plt.xlabel("x")
plt.ylabel("error")
plt.yscale("log")
plt.legend()
plt.tight_layout()
plt.show()




     