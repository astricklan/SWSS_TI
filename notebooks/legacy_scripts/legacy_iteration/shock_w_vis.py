import matplotlib.pyplot as plt
import numpy as np

import coolfunc_master
from collections import defaultdict


"""
Single material SGH scheme without artificial viscosity
Algorithm presented in Eqns (1)-(10) of Francois et al. (2013):
https://ddw-confluence.lanl.gov/display/LAP/Closure+modeling+reading+list?preview=%2F80117792%2F81592349%2Fpressure_relaxation_methods_compfluid2013.pdf

To combine images into a movie, cd into folder with saved images and run:

ffmpeg -framerate 5 -i "%d.png" -vcodec libx264 -pix_fmt yuv420p movie.mp4
"""
	
file_path = '/Users/astricklan/Desktop/sim_code_build/Lnet_test/'
Lnet_switch = True
plot_title = 'Lnet'

# Simulation parameters
N                      = 64 # resolution
boxsize                = 10.
gamma                  = 1.4 # ideal gas gamma
courant_fac	   		   = 0.2 # cfl number
tEnd                   = 2.

# Plotting paramters
plotRealTime 		   = True # switch on for plotting as the simulation goes along
dtPlot                 = 0.1 # plot result every dtPlot 
dxZoom				   = 0   # set [xmin,xmax] to [xmid - dxZoom*dx, xmid + dxZoom*dx]
Ncycles 			   = 500# break after this many cycles; if -1, don't break
# dxZoom				   = 0   # set [xmin,xmax] to [xmid - dxZoom*dx, xmid + dxZoom*dx]
Ncycles 			   = -1 # break after this many cycles; if -1, don't break

# Mesh
dx = boxsize / N # mesh cell size
vol = dx**2 # mesh cell volume
#xc0 = np.linspace(0.5*dx, boxsize-0.5*dx, N)
x = np.linspace(-dx, boxsize+dx, N+3) # x coordinates
xc0 = 0.5*(x[1:] + x[:-1]) # cell centers
xmid = boxsize/2. # middle of the box
T_IC = 3e6
T_eq = 3e6
amp = 1e-4

# Generate Initial Conditions - shock tube
# t = 0. # initial time
# u = np.zeros_like(x)
# d = np.zeros_like(xc0)
# p = np.zeros_like(xc0)
# d[np.where(xc0<=xmid)] = 1. # density on left side of box (higher)
# d[np.where(xc0 >xmid)] = 0.125 # density on right side of box (lower)
# p[np.where(xc0<=xmid)] = 2. # pressure on left side of box (higher)
# p[np.where(xc0 >xmid)] = 0.1 # pressure on right side of box (lower)
# e = p/(gamma-1)/d # energy in each cell

t = 0. # initial time
u = np.zeros_like(x)
d = np.zeros_like(xc0)
p = np.zeros_like(xc0)
d[:] = 1. 
p[:] = (T_IC/T_eq)*(1/gamma)
e = p/(gamma-1)/d # energy in each cell

# compute cell masses
V = x[1:] - x[:-1] # cell volume
M = d*V # mass in each cell
M_nodal = np.ones_like(x)
M_nodal[1:-1] = 0.5*(M[1:] + M[:-1])

# boundary conditions 
M_nodal[0] = M[1]; M_nodal[-1] = M[-1]
u_full = np.zeros_like(u)  # first and last index are not updated!

# prep figure
fig = plt.figure(figsize=(8,4), dpi=80)
outputCount = 0
cycle = 0

# Simulation loop
while t < tEnd:
	
	# get time step (CFL) = dx / max signal speed
	dxs = x[1:]-x[:-1] #dx size
	u_avg = 0.5*(u[1:] + u[:-1]) # average velocity
	dt = courant_fac*np.min( dxs/(np.sqrt(gamma*p/d) + u_avg) ) 

	# evaluate squared sound speed at t^n
	cs2 = gamma*p/d

	# predictor step (half step update) for nodal quantities
	u_half = u
	x_half = x + 0.5*dt*u_half

	# calculate L

	if Lnet_switch == True:
		T = gamma*1e6*p/d
		n = d*1e9
		L_net = np.zeros_like(n)
		for i, n_,T_ in zip(range(0,len(T)), n, T):
			inputs = defaultdict(int)
			inputs['func'] = 'spex'
			inputs['T0'] = 1e6
			inputs['n0'] = 1e9
			inputs['Teq'] = 3
			inputs['n'] = n_
			inputs['T'] = T_
			inputs['a'] = 0
			COOL = coolfunc_master.COOL_FUNC(inputs)
			L_net[i] = COOL.getLnet()

		hc_norm = (1/7.384200879794867e-23) * (1./(gamma*(gamma-1.))) * (1/1e9**2)

		Lnet_term = n**2*L_net*hc_norm*dt
	else:
		Lnet_term = 0

	# predictor step (half step update) for zonal quantities
	# V_half = x_half[1:] - x_half[:-1] # volume
	# d_half = M/V_half # density
	# q_half = d_half*2*(u[1:] - u[:-1])**2 # velocity
	# q_half[np.where(u[1:] >= u[:-1])] = 0 # prevents invalid sqrt value
	# p_half = p - d*cs2*(V_half - V)/V + q_half # pressure
	# e_half = e - (p_half)*(V_half-V) - Lnet_term

	V_half = x_half[1:] - x_half[:-1] # volume
	d_half = M/V_half # density
	q_half = d_half*2*(u[1:] - u[:-1])**2 # velocity
	q_half[np.where(u[1:] >= u[:-1])] = 0 # prevents invalid sqrt value
	p_half = p - d*cs2*(V_half - V)/V + q_half # pressure
	e_half = e - (p_half)*(V_half-V) - Lnet_term

	# corrector step for nodal quantities 
	u_full[1:-1] = u[1:-1] - (p_half[1:] - p_half[:-1])*dt/M_nodal[1:-1]
	x_full = x + 0.5*(u + u_full)*dt

	# corrector step for zonal quantities 
	V_full = x_full[1:] - x_full[:-1]
	d_full = M/V_full
	e_full = e - (p_half)*(V_full-V) - Lnet_term
	p_full = ((gamma-1)*d_full*e_full)

	# reset values at t^n
	x = x_full
	u = u_full
	V = V_full
	d = d_full
	e = e_full
	p = p_full
	
	# update time
	t += dt
	cycle += 1

	plotThisCycle = False
	if t + dt > outputCount*dtPlot or (Ncycles>0):
		print("cycle = {}, t = {}, dt = {}".format(cycle,t,dt))
		#print("cycle = {}, p = {}, q_half = {}".format(cycle,p, q_half))
		plotThisCycle = True


	# plot in real time
	if (plotRealTime and plotThisCycle) or (t >= tEnd) or (Ncycles>0):
		plt.cla()
		x_avg = 0.5*(x_full[1:] + x_full[:-1])
		fig = plt.figure()
		plt.plot(x_avg,p_full,marker='.')
		ax = plt.gca()
		
		if dxZoom > 0:
		  xmin,xmax = xmid - dxZoom*dx, xmid + dxZoom*dx
		else:
		  xmin,xmax = xc0[0],xc0[-1]
		#print(xmin,xmax)
		ax.set_xlim(xmin,xmax)
		#ax.set_ylim(0.,4.)
		ax.set_title(plot_title)
		ax.grid(True)
		plt.savefig(file_path + '{}.png'.format(outputCount),dpi=240)

		
		#plt.plot([x[0],x[-1]],[0.,0.],'k--')  # line at zero
		plt.pause(0.05)
		outputCount += 1
	



	if cycle==Ncycles:
		break
		

# Save figure
# plt.savefig('sgh_0viscosity.png',dpi=240)
plt.show()

