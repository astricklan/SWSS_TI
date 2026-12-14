import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath('/Users/astricklan/Desktop/TI_stability/required_scripts/'))
import DRsolver
import plasma_functions as pf
import coolfunc_master
import importlib
importlib.reload(pf)
importlib.reload(DRsolver)
importlib.reload(coolfunc_master)
import importlib
importlib.reload(coolfunc_master)
import h5py
from collections import defaultdict

# ONLY THINGS THAT NEED CHANGING
func = 'KI02'
T0 = 1e4
n0 = 1
alpha = 1
filename = 'KI02_a1_noTC_res600'

# func = 'SPEX'
# T0 =  3000000.0
# n0 =  1946313386.59932
# alpha = 0
# filename = 'SPEX_a0_noTC_local_res700'


T_cgs = np.logspace(1,7,600)
n_cgs = np.logspace(-2,5,600)
# T_cgs = np.logspace(3,8,700)
# n_cgs = np.logspace(5,13,700)
n,T = np.meshgrid(n_cgs,T_cgs)

var_list = ['Lambda',  'Gamma', 'dLambda_dT',  'L_net',  'isobaric',  'isochoric', 'isobaric_LambdaC',  'isochoric_LambdaC', 'Np', 'Nrho',  
           'Np_prime', 'Nrho_prime', 'lambda_th',  'lambda_cool',  'lambda_F',  't_cool',  't_thermal', 'llambda_i', 'Emax', 'Emax_0', 'dGamma_dn']
for b, a in enumerate(var_list):
    locals()['{}'.format(a)] = np.zeros_like(n)
for i,n_ in enumerate(n_cgs):
    print(i)
    for j,T_ in enumerate(T_cgs):
        inputs = defaultdict(int)
        inputs['func'] = func
        inputs['n'] = n_
        inputs['T'] = T_
        inputs['a'] = alpha
        inputs['n0'] = n0
        inputs['T0'] = T0
        inputs['T_h'] = 1e6

        inputs['lambda_type'] = 'lambda_F'
        inputs['lambda_input'] = 1
        inputs['TC'] = False
        inputs['global']  = True
        COOL = coolfunc_master.COOL_FUNC(inputs)
        Lambda[j,i],  Gamma[j,i],  dLambda_dT[j,i],  dGamma_dn[j,i], L_net[j,i],  isobaric[j,i],  isochoric[j,i],  isobaric_LambdaC[j,i],  isochoric_LambdaC[j,i],  Np[j,i],  Nrho[j,i],  Np_prime[j,i],  Nrho_prime[j,i],  lambda_th[j,i],  lambda_cool[j,i],  lambda_F[j,i],  t_cool[j,i],  t_thermal[j,i], Emax[j,i], Emax_0[j,i] = COOL.returnmesh()

hf = h5py.File('/Users/astricklan/Desktop/mesh_data/{}.h5'.format(filename), 'w')
hf.create_dataset('Lambda', data=Lambda)
hf.create_dataset('Gamma', data=Gamma) 
hf.create_dataset('dLambda_dT', data=dLambda_dT)
hf.create_dataset('dGamma_dn', data=dGamma_dn)
hf.create_dataset('Lnet', data=L_net)
hf.create_dataset('isobaric', data=isobaric)
hf.create_dataset('isochoric', data=isochoric)
hf.create_dataset('isobaric_LambdaC', data=isobaric_LambdaC)
hf.create_dataset('isochoric_LambdaC', data=isochoric_LambdaC)
hf.create_dataset('Np', data=Np)
hf.create_dataset('Nrho', data=Nrho)
hf.create_dataset('Np_prime', data=Np_prime)
hf.create_dataset('Nrho_prime', data=Nrho_prime)
hf.create_dataset('lambda_th', data=lambda_th)
hf.create_dataset('lambda_cool', data=lambda_cool)
hf.create_dataset('lambda_F', data=lambda_F)
hf.create_dataset('tcool', data=t_cool)
hf.create_dataset('tthermal', data=t_thermal)
hf.create_dataset('Emax', data=Emax)
hf.create_dataset('Emax0', data=Emax_0)
hf.close()
