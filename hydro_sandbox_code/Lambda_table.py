import sympy as sym
import numpy as np
import astropy.units as u #d.decompose(bases=u.cgs.bases)
import astropy.constants as const
from matplotlib import pylab as plt, ticker as mticker
from scipy.optimize import brentq
import h5py
from scipy.interpolate import CubicSpline
from scipy.io import readsav
import glob
from collections import defaultdict
import matplotlib.patches as patches
from matplotlib.patches import ConnectionPatch
from scipy.integrate import solve_ivp
from matplotlib import animation
from collections import defaultdict

import sys
import os
sys.path.insert(0, os.path.abspath('/Users/astricklan/Desktop/Python_iteration/required_plotting_scripts/'))
import DRsolver
#import plasma_functions as pf
import coolfunc_master
import importlib
#importlib.reload(pf)
importlib.reload(DRsolver)
importlib.reload(coolfunc_master)


def getLambda(T, func_type='SPEX'):
    T = np.asarray(T)
    T = np.maximum(T, 1e-8)

    if func_type == 'KI02':
        Lambda = 2e-26 * (
            1e7 * np.exp(-1.184e5 / (T + 1000.0)) +
            1.4e-2 * np.sqrt(T) * np.exp(-92.0 / T)
        )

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


    return Lambda

N = 500  # e.g. 50x50 grid

T_arr = np.logspace(4, 7, N)     # 1e4 to 1e7 K
n_arr = np.logspace(8, 10, N)    # 1e8 to 1e10 cm^-3

Lambda = np.zeros((N))
for i, T in enumerate(T_arr):
    Lambda[i] = getLambda(T, func_type='SPEX')