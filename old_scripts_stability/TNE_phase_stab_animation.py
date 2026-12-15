"""
Creating an animation of a phase diagram and stability panels for TNE loop, simulation data provided by James Klimchuk and Manual Luna.

Author: Amanda Stricklan
Institution: Los Alamos National Laboratory
Contact: astricklan@lanl.gov
Los Alamos National Laboratory

Copyright 2024 Los Alamos National Security, LLC.

"""



import numpy as np
import glob
import os
from scipy.io import readsav
import h5py
from scipy.interpolate import CubicSpline
from collections import defaultdict
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import matplotlib.ticker as mtick
from matplotlib.lines import Line2D
from matplotlib import pylab as plt
import matplotlib.patches as mpatches
from matplotlib import colors
import matplotlib.gridspec as gridspec
from matplotlib import rc, rcParams
from matplotlib import animation
from numpy.ma import masked_array
import cmasher as cmr
plt.style.use('/Users/astricklan/Documents/figaxe.mplstyle')
c_list = ['#006BA4', '#FF800E', '#ABABAB', '#595959', '#5F9ED1', '#C85200', '#898989', '#A2C8EC', '#FFBC79', '#CFCFCF']

import warnings
warnings.simplefilter("ignore", UserWarning)




# TNE files

files=sorted(glob.glob('/Users/astricklan/Desktop/klimchuk_data/files/TNE_data/cdip.*.sav'))

key_list = ('nmax', 'tsecs', 's', 'n', 't', 'v', 'grav', 'area', 'x', 'z', 'xg', 'yg', 'zg')

TNE_data = []
for file in files[:200]:
    data = readsav(file)
    data['s'] = data['s']*1e8
    data['n'] = data['n']*2
    
    result = np.diff(data['t'], axis = 0) 
    sch_idx = np.where(result > 10)[0][0]
    data['sch'] = 45e8

    cs_T = CubicSpline(data['s'], data['t'])
    dT_ds = cs_T.derivative(nu=1)
    data['lambda_T'] = data['t']/dT_ds(data['s'])
    data['Q0'] = 2.66e-3
    data['sch'] = 4.5e9
    data['L'] = 4.0e9
    data['lambda_q'] =8e8
    data['Qbkg'] = 2.4e-4
    data['apex'] = np.where(data['t'] == np.max(data['t']))[0][0]
    TNE_data.append(data)

# mesh at apex
T_cgs = np.logspace(4.47,8,100) #4.47
n_cgs = np.logspace(5,18,100)
n_mesh,T_mesh = np.meshgrid(n_cgs,T_cgs)

for apex in ('apex'):
    for t  in range(0,2):
        locals()['tne_mesh_{}_t{}'.format(apex,t)]=h5py.File('/Users/astricklan/Desktop/klimchuk_data/files/tne_mesh/{}/{}.h5'.format(apex,t), 'r')
        locals()['tne_mesh_{}_t{}_eq_x'.format(apex, t)] = []
        locals()['tne_mesh_{}_t{}_eq_y'.format(apex, t)] = []

        c = plt.contour(n_cgs,T_cgs, locals()['tne_mesh_{}_t{}'.format(apex,t)]['Lnet'],[0.])
        lines = []
        for line in c.collections[0].get_paths():
            lines.append(line.vertices)
        Lnet_pts = lines[0] 
        locals()['tne_mesh_{}_t{}_eq_x'.format(apex,t)].append(Lnet_pts[:,0])
        locals()['tne_mesh_{}_t{}_eq_y'.format(apex,t)].append(Lnet_pts[:,1])

for TC_bool in (True, False):
    if TC_bool == True:
        tc = 'TC'
    else:
        tc = 'TC'
    for t  in range(0,2):
        locals()['tne_mesh_{}_t{}'.format(tc,t)]=h5py.File('/Users/astricklan/Desktop/klimchuk_data/files/tne_loop/{}/{}.h5'.format(tc,t), 'r')



# array_list = [tne_mesh_noTC_apex, tne_mesh_noTC_apex600, tne_mesh_TC_apex, tne_mesh_TC_apex600]

# for name in name_list:
#     locals()['{}_eq_x'.format(name)] = []
#     locals()['{}_eq_y'.format(name)] = []
# for array, name in zip(array_list, name_list):
#     c = plt.contour(n_cgs,T_cgs, array['Lnet'],[0.])
#     lines = []
#     for line in c.collections[0].get_paths():
#         lines.append(line.vertices)
#     Lnet_pts = lines[0] 
#     locals()['{}_eq_x'.format(name)].append(Lnet_pts[:,0])
#     locals()['{}_eq_y'.format(name)].append(Lnet_pts[:,1])

# tne_loop_TC = h5py.File('/Users/astricklan/Desktop/klimchuk_data/files/loop_files/tne_loop_t0_TC.h5'.format(f), 'r')
# tne_loop_noTC = h5py.File('/Users/astricklan/Desktop/klimchuk_data/files/loop_files/tne_loop_t0_noTC.h5'.format(f), 'r')


# loop1 = tne_loop_TC
# loop2 = tne_loop_noTC
# mesh1 = tne_mesh_TC_apex
# mesh2 = tne_mesh_TC_apex600
# data_input = TNE_data[0]
# idx1 = data_input['apex']
# idx2 = data_input['apex'] + 600
# Lnet = np.copy(mesh1['Lnet'])
# color1 = c_list[0]
# color2 = c_list[1]
# color3 = c_list[2]
# color4 = c_list[3]


# Lambda_TC = np.copy(loop1['Lambda'])
# Lambda_bar_TC = np.copy(loop1['Lambda_isobaric'])
# Lambda_chor_TC = np.copy(loop1['Lambda_isochoric'])
# Lambda_both_TC = np.copy(loop1['Lambda_both'])

# Lambda_bar_TC[Lambda_bar_TC == 0] = np.nan
# Lambda_chor_TC[Lambda_chor_TC == 0] = np.nan
# Lambda_both_TC[Lambda_both_TC == 0] = np.nan

# Lambda_noTC = np.copy(loop2['Lambda'])
# Lambda_bar_noTC = np.copy(loop2['Lambda_isobaric'])
# Lambda_chor_noTC = np.copy(loop2['Lambda_isochoric'])
# Lambda_both_noTC = np.copy(loop2['Lambda_both'])

# Lambda_bar_noTC[Lambda_bar_noTC == 0] = np.nan
# Lambda_chor_noTC[Lambda_chor_noTC == 0] = np.nan
# Lambda_both_noTC[Lambda_both_noTC == 0] = np.nan

# #create plot
# fig = plt.figure(figsize =([17, 6]))

# gs = gridspec.GridSpec(2, 2, height_ratios= [1,1])
# gs.update(wspace = .3, hspace = 0.2)


# # HEATMAP
# ax1 = plt.subplot(gs[:, 0])

# ax1.contour(n_mesh, T_mesh, mesh1['Lnet'], [0.0], colors = 'red')
# ax1.contour(n_mesh, T_mesh, mesh2['Lnet'], [0.0], colors = 'dodgerblue')

# ax1.fill_betweenx(tne_mesh_TC_apex_eq_y[0], tne_mesh_TC_apex_eq_x[0], [1e18] * len(tne_mesh_TC_apex_eq_y), color = 'grey', alpha = .5)
# ax1.fill_betweenx(tne_mesh_TC_apex600_eq_y[0], tne_mesh_TC_apex600_eq_x[0], [1e18] * len(tne_mesh_TC_apex600_eq_y), color = 'white')

# ax1.plot(data_input['n'], data_input['t'], marker = 'o', markersize = 5, color = 'black', ls = ' ')
# ax1.plot(data_input['n'], data_input['t'], marker = 'o', markersize = 3, color = 'grey', ls = ' ')
# ax1.plot(data_input['n'][idx1], data_input['t'][idx1], marker = 'o', markersize = 7, color = 'black')
# ax1.plot(data_input['n'][idx1], data_input['t'][idx1], marker = 'o', markersize = 5, color = 'red')
# ax1.plot(data_input['n'][idx2], data_input['t'][idx2], marker = 'o', markersize = 7, color = 'black')
# ax1.plot(data_input['n'][idx2], data_input['t'][idx2], marker = 'o', markersize = 5, color = 'dodgerblue')


# ax1.set_xscale('log')
# ax1.set_yscale('log')
# ax1.set_ylabel(r'$T \; [\rm{K}]$')
# ax1.set_xlabel(r'$n \; [\rm{cm^{-3}}]$')
# ax1.set_xlim(5e8, 5e12)
# ax1.set_ylim(1e4, 1e8)



# handles = [Line2D([0], [0], label=r' $\mathcal{L}_{apex} = 0$', color='red'),
#            Line2D([0], [0], label=r' $\mathcal{L}_{apex + 4 \times 10^9 cm} = 0$', color='dodgerblue')]


# ax1.legend(handles=handles, loc='upper right', ncols = 1, fontsize = 15, frameon = False)


# # Lambda_eff no TC
# ax2 = plt.subplot(gs[0, 1])

# ax2.plot(data_input['s'], loop1['Lambda'][:], color = 'black', label = r'$\Lambda (T)$')
# ax2.plot(data_input['s'], loop1['Lambda'][:]*Lambda_both_TC, color = 'red', lw = 7, alpha = .5, label = r'both')
# ax2.plot(data_input['s'], loop1['Lambda'][:]*Lambda_bar_TC, color = 'grey', lw = 7, alpha = .5, label = r'isobaric')
# ax2.plot(data_input['s'], loop1['Lambda'][:]*Lambda_chor_TC, color = 'gold', lw = 7, alpha = .5, label = r'isochoric')

# ax2.annotate(r'TC', (1.5e10, 3e-26), color = 'black', fontsize = 15)

# # ax2.set_xlim(1e3,1e8)
# # ax2.set_ylim(1e-26,1e-18)
# ax2.set_ylabel(r'$\Lambda(T)$ [erg cm$^3$ s$^{-1}$]')

# handles = [Line2D([0], [0], label=r' $\Lambda (T)$', color='k'),
#            mpatches.Patch(color='grey', label=r" $N_p < 0$", alpha = .5), 
#            mpatches.Patch(color='red', label=r" $N_\rho,  N_p < 0$", alpha = .5)]

# ax2.legend(handles=handles, loc = 'upper left', ncols = 3, fontsize = 15, frameon = False)
 
# ax3 = plt.subplot(gs[1,1])
# ax3.plot(data_input['s'], loop2['Lambda'][:], color = 'black', label = r'$\Lambda (T)$')
# ax3.plot(data_input['s'], -loop2['Lambda'][:], color = 'black', ls = '--')
# ax3.plot(data_input['s'], loop2['Lambda'][:]*Lambda_both_noTC, color = 'red', lw = 7, alpha = .5, label = r'both')
# ax3.plot(data_input['s'], loop2['Lambda'][:]*Lambda_bar_noTC, color = 'grey', lw = 7, alpha = .5, label = r'isobaric')
# ax3.plot(data_input['s'], loop2['Lambda'][:]*Lambda_chor_noTC, color = 'gold', lw = 7, alpha = .5, label = r'isochoric')

# ax3.annotate(r'no TC', (1.5e10, 3e-26), color = 'black', fontsize = 15)

# # ax2.set_xlim(1e3,1e8)
# # ax2.set_ylim(1e-26,1e-18)
# ax3.set_xlabel(r'$s \; [\rm{cm}]$')

# for ax in (ax2,ax3):
#     ax.set_ylim(1e-26, 1e-20)
#     ax.set_ylabel(r'$\Lambda(T) \; [\rm{erg} \; \rm{cm^3} \; \rm{s^{-1}}]$')
# for ax in (ax1,ax2,ax3):
#     ax.set_yscale('log')
#     ax.minorticks_on()
#     ax.xaxis.set_ticks_position('both')
#     ax.yaxis.set_ticks_position('both')
#     ax.tick_params(axis='both', direction='in',width=0.5)
#     ax.tick_params(which='minor',axis='both',direction='in',width=0.5)

#     # hide axis tick labels
#     plt.setp(ax.get_xticklabels(), visible=True)
#     plt.setp(ax.get_yticklabels(), visible=True)
# plt.setp(ax2.get_xticklabels(), visible=False)


# #save to .png file
# # hn m                 ig.suptitle(title) 
# plt.tight_layout()
# plt.savefig('/Users/astricklan/Desktop/tne_loop.png', dpi = 200, bbox_inches='tight')
