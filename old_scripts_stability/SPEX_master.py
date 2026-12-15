import sympy as sym
from sympy import *
import numpy as np
import plasma_functions as pf
import DRsolver
import importlib
importlib.reload(pf)
importlib.reload(DRsolver)


import warnings
warnings.simplefilter("ignore", UserWarning)
warnings.simplefilter("ignore", category=Warning)

class SPEX:
	def __init__(self,inputs):
		self.n = inputs['n']
		self.T = inputs['T']
		self.Teq = inputs['T_eq']
		self.scaling = inputs['scaling']
		self.Npts = inputs['Npts']
		self.wave = inputs['wave']
		self.n0 = inputs['n0']
		self.T0 = inputs['T0']
		self.mbar = .6*1.67262178e-24
		self.kb = 1.3807e-16
		self.gamma = 5/3
	def heating_cooling(self):
		conditions = [(10<self.T)&(self.T<10**1.422),
                  (10**1.422<self.T)&(self.T<10**2.806),
                  (10**2.806<self.T)&(self.T<10**3.980),
                  (10**3.980<self.T)&(self.T<10**4.177),
                  (10**4.177<self.T)&(self.T<10**4.443),
                  (10**4.443<self.T)&(self.T<10**4.832),
                  (10**4.832<self.T)&(self.T<10**5.397),
                  (10**5.397<self.T)&(self.T<10**5.570),
                  (10**5.570<self.T)&(self.T<10**5.890),
                  (10**5.890<self.T)&(self.T<10**6.323),
                  (10**6.323<self.T)&(self.T<10**6.505),
                  (10**6.505<self.T)&(self.T<10**6.941),
                  (10**6.941<self.T)&(self.T<10**7.385),
                  (10**7.385<self.T)&(self.T<10**8.160)]
    
		func = [10**(-35.314)*self.T**5.452,
				10**(-29.195)*self.T**1.150,
				10**(-26.912)*self.T**0.337,
				10**(-108.273)*self.T**20.777,
				10**(-18.971)*self.T**(-0.602),
				10**(-32.19)*self.T**2.374,
				10**(-21.217)*self.T**0.102,
				10**(-0.247)*self.T**(-3.784),
				10**(-15.415)*self.T**(-1.061),
				10**(-19.275)*self.T**(-0.406),
				10**(-9.387)*self.T**(-1.992),
				10**(-22.476)*self.T**0.020,
				10**(-17.437)*self.T**(-0.706),
				10**(-25.026)*self.T**0.321]
		
		conditions_Teq = [(10<self.Teq)&(self.Teq<10**1.422),
                  (10**1.422<self.Teq)&(self.Teq<10**2.806),
                  (10**2.806<self.Teq)&(self.Teq<10**3.980),
                  (10**3.980<self.Teq)&(self.Teq<10**4.177),
                  (10**4.177<self.Teq)&(self.Teq<10**4.443),
                  (10**4.443<self.Teq)&(self.Teq<10**4.832),
                  (10**4.832<self.Teq)&(self.Teq<10**5.397),
                  (10**5.397<self.Teq)&(self.Teq<10**5.570),
                  (10**5.570<self.Teq)&(self.Teq<10**5.890),
                  (10**5.890<self.Teq)&(self.Teq<10**6.323),
                  (10**6.323<self.Teq)&(self.Teq<10**6.505),
                  (10**6.505<self.Teq)&(self.Teq<10**6.941),
                  (10**6.941<self.Teq)&(self.Teq<10**7.385),
                  (10**7.385<self.Teq)&(self.Teq<10**8.160)]
    
		func_Teq = [10**(-35.314)*self.Teq**5.452,
				10**(-29.195)*self.Teq**1.150,
				10**(-26.912)*self.Teq**0.337,
				10**(-108.273)*self.Teq**20.777,
				10**(-18.971)*self.Teq**(-0.602),
				10**(-32.19)*self.Teq**2.374,
				10**(-21.217)*self.Teq**0.102,
				10**(-0.247)*self.Teq**(-3.784),
				10**(-15.415)*self.Teq**(-1.061),
				10**(-19.275)*self.Teq**(-0.406),
				10**(-9.387)*self.Teq**(-1.992),
				10**(-22.476)*self.Teq**0.020,
				10**(-17.437)*self.Teq**(-0.706),
				10**(-25.026)*self.Teq**0.321]
		
		conditions_T0 = [(10<self.T0)&(self.T0<10**1.422),
                  (10**1.422<self.T0)&(self.T0<10**2.806),
                  (10**2.806<self.T0)&(self.T0<10**3.980),
                  (10**3.980<self.T0)&(self.T0<10**4.177),
                  (10**4.177<self.T0)&(self.T0<10**4.443),
                  (10**4.443<self.T0)&(self.T0<10**4.832),
                  (10**4.832<self.T0)&(self.T0<10**5.397),
                  (10**5.397<self.T0)&(self.T0<10**5.570),
                  (10**5.570<self.T0)&(self.T0<10**5.890),
                  (10**5.890<self.T0)&(self.T0<10**6.323),
                  (10**6.323<self.T0)&(self.T0<10**6.505),
                  (10**6.505<self.T0)&(self.T0<10**6.941),
                  (10**6.941<self.T0)&(self.T0<10**7.385),
                  (10**7.385<self.T0)&(self.T0<10**8.160)]
    
		func_T0 = [10**(-35.314)*self.T0**5.452,
				10**(-29.195)*self.T0**1.150,
				10**(-26.912)*self.T0**0.337,
				10**(-108.273)*self.T0**20.777,
				10**(-18.971)*self.T0**(-0.602),
				10**(-32.19)*self.T0**2.374,
				10**(-21.217)*self.T0**0.102,
				10**(-0.247)*self.T0**(-3.784),
				10**(-15.415)*self.T0**(-1.061),
				10**(-19.275)*self.T0**(-0.406),
				10**(-9.387)*self.T0**(-1.992),
				10**(-22.476)*self.T0**0.020,
				10**(-17.437)*self.T0**(-0.706),
				10**(-25.026)*self.T0**0.321]
		
		T_ = sym.symbols('T_')
		func_T_ = [10**(-35.314)*T_**5.452,
				10**(-29.195)*T_**1.150,
				10**(-26.912)*T_**0.337,
				10**(-108.273)*T_**20.777,
				10**(-18.971)*T_**(-0.602),
				10**(-32.19)*T_**2.374,
				10**(-21.217)*T_**0.102,
				10**(-0.247)*T_**(-3.784),
				10**(-15.415)*T_**(-1.061),
				10**(-19.275)*T_**(-0.406),
				10**(-9.387)*T_**(-1.992),
				10**(-22.476)*T_**0.020,
				10**(-17.437)*T_**(-0.706),
				10**(-25.026)*T_**0.321]
		
		self.Q = float(np.piecewise(self.T, conditions, func))
		self.Q0 = np.piecewise(self.Teq, conditions_Teq, func_Teq)
		self.A_h = np.piecewise(self.T0, conditions_T0, func_T0)
		self.H = (self.n0**self.scaling/self.n**self.scaling) * self.A_h 
		

		for i, c_ in enumerate(conditions):
			if c_:
				Q_ = func_T_[i]
				dQ_ = sym.diff(Q_, T_)
				self.dQ_dT =  dQ_.subs(T_,self.T)
				
				logQ_ = sym.log(Q_)
				dlogQ_ = sym.diff(logQ_, T_)
				self.dlogQ_dT =  dlogQ_.subs(T_,self.T)
				if self.dlogQ_dT == 0:
					self.dlogQ_dT = -1e-30
				else:
					self.dlogQ_dT = self.dlogQ_dT

		n_ = sym.symbols('n_')
		H_ = self.n0**self.scaling*self.A_h / n_**self.scaling
		dH = sym.diff(H_, n_)
		self.dH_drho = dH.subs(n_,self.n)

	def getQH(self):
		self.heating_cooling()
		return self.Q, self.H, self.dQ_dT
	
	def getQeff(self):
		self.heating_cooling()
		self.L_net = self.Q - self.H
		self.Q_chor = (self.L_net/self.T)/self.dlogQ_dT
		self.Q_bar = ((-self.n/self.T)*self.dH_drho + 2*self.L_net/self.T) / self.dlogQ_dT
		return self.Q_chor, self.Q_bar, self.dlogQ_dT
	
	def getextra(self):
		self.heating_cooling()
		self.Nrho_0 = (self.n/self.mbar)*(self.dQ_dT)
		self.Nrho_0_prime = (self.Teq/self.Q0)*(self.dQ_dT)
		return self.Nrho_0, self.Nrho_0_prime

	def getLnet(self):
		self.heating_cooling()
		self.L_net = self.Q - self.H
		return self.L_net
	
	def getLnetprime(self):
		self.heating_cooling()
		self.L_net_prime = (self.Q - self.H)/self.Q0
		return self.L_net_prime, self.dQ_dT
	
	def getbalbus(self):
		self.heating_cooling()
		self.getLnet()
		self.balbus = self.T*self.dQ_dT + self.n*self.dH_drho - 2*self.L_net
		return self.balbus
    
	def getisochoric(self):
		self.heating_cooling()
		self.getLnet()
		self.isochoric = self.dQ_dT -self.L_net/self.T
		return self.isochoric
	
	def brackets(self):
		self.heating_cooling()
		self.getLnet()
		self.Np_bracket = (self.n/(self.T*self.mbar))*(self.dQ_dT + (self.n/self.T)*self.dH_drho - 2*self.L_net/self.T)
		self.Nrho_bracket = (self.n/(self.T*self.mbar))*(self.dQ_dT - self.L_net/self.T)

	def getrates(self):
		self.heating_cooling()
		self.getLnet()
		self.brackets()
		self.Np = self.T*self.Np_bracket
		self.Nrho = self.T*self.Nrho_bracket
		return self.Np, self.Nrho
	
	def getprimes(self):
		self.heating_cooling()
		self.getLnet()
		self.brackets()
		self.Nrho_prime = (self.Teq/self.Q0)*(self.mbar/self.n)*(self.T*self.Nrho_bracket)
		self.Np_prime = (self.Teq/self.Q0)*(self.mbar/self.n)*(self.T*self.Np_bracket)
		self.R_prime = (1/self.gamma)*self.Np_prime/self.Nrho_prime
		return self.Np_prime, self.Nrho_prime, self.R_prime
	
	def getlambdas(self):
		self.heating_cooling()
		self.getLnet()
		dic = pf.plasma_params(self.n, self.T, self.Q, self.L_net, B = 12)
		self.lambda_th = dic['lambda_th'].value
		self.lambda_F = dic['lambda_F_para'].value
		self.tcool = dic['thermal_time'].value
		self.kappa_iso = 0.9*self.lambda_F/(2*np.pi*self.lambda_th)
		return self.lambda_th, self.lambda_F, self.kappa_iso, self.tcool
	

	def getmodes(self):
		self.getlambdas()
		self.getprimes()
		llambda = self.lambda_F/self.lambda_th
		lambda_axis = np.linspace(0.1, 1e3 , self.Npts)
		k_axis = 2*np.pi/lambda_axis
		entropy_modes = []
		overstable_modes = []
		damped_modes = []
		for i in range(0,self.Npts):
			params = {}
			params['gamma'] = 5./3.
			params['N_p'] = float(self.Np_prime)
			params['N_rho'] = float(self.Nrho_prime)
			params['k'] = k_axis[i]
			params['lambdaF'] = llambda


			SPEX_DR = DRsolver.TImodes(params)
			roots,errors = SPEX_DR.getRoots()
			# check 
			omodes = []
			for ele in roots:
				
				emodes = []
				dmodes = []
				if abs(ele.imag) < 1e-12: # select real roots
					omodes.append(np.nan)
					if ele.real > 0: # unstable
						emodes.append(ele.real)
						dmodes.append(np.nan)
					else: # damped
						dmodes.append(ele.real)
						emodes.append(np.nan)
				elif ele.real > 0: # overstable
					omodes.append(ele.real)
					emodes.append(np.nan)
					dmodes.append(np.nan)
				else:
					omodes.append(np.nan)
					emodes.append(np.nan)
					dmodes.append(np.nan)
				entropy_modes.append(emodes[0])
				overstable_modes.append(omodes[0])
				damped_modes.append(dmodes[0])
		dmodes1 = np.reshape(damped_modes, (self.Npts,3))
		emodes1 = np.reshape(entropy_modes, (self.Npts,3))
		omodes1 = np.reshape(overstable_modes, (self.Npts,3))

		for i in range(0,3):
			num = min(lambda_axis, key=lambda z:abs(z-self.wave))
			mode_idx = np.where(lambda_axis == min(lambda_axis, key=lambda z:abs(z-self.wave)))
			#print('lambda = ', lambda_axis[mode_idx][0], '      modes = ', emodes1[mode_idx][0])
		self.modes = emodes1[mode_idx][0]
		self.n_over_k = self.modes[2]/2*np.pi/self.wave
		return self.modes
	
	def returnmesh(self):
		self.heating_cooling()
		self.brackets()
		self.L_net = self.Q - self.H
		self.balbus = self.T*self.dQ_dT + self.n*self.dH_drho - 2*self.L_net
		self.isochoric = self.dQ_dT -self.L_net/self.T
		self.Np = self.T*self.Np_bracket
		self.Nrho = self.T*self.Nrho_bracket
		self.Nrho_prime = (self.Teq/self.Q0)*(self.mbar/self.n)*(self.T*self.Nrho_bracket)
		self.Np_prime = (self.Teq/self.Q0)*(self.mbar/self.n)*(self.T*self.Np_bracket)
		self.R_prime = (1/self.gamma)*self.Np_prime/self.Nrho_prime
		dic = pf.plasma_params(self.n, self.T, self.Q, self.L_net, B = 12)
		self.lambda_th = dic['lambda_th'].value
		self.lambda_F = dic['lambda_F_para'].value
		self.tcool = dic['thermal_time'].value
		return self.Q, self.H, self.L_net, self.balbus, self.isochoric, self.Np_prime, self.Nrho_prime, self.Nrho, self.Np, self.R_prime, self.lambda_th, self.lambda_F, self.tcool, self.dQ_dT
	
	def returnall(self):
		self.heating_cooling()
		self.brackets()
		self.getmodes()
		self.L_net = self.Q - self.H
		self.balbus = self.T*self.dQ_dT + self.n*self.dH_drho - 2*self.L_net
		self.isochoric = self.dQ_dT -self.L_net/self.T
		self.Np = self.T*self.Np_bracket
		self.Nrho = self.T*self.Nrho_bracket
		self.Nrho_prime = (self.Teq/self.Q0)*(self.mbar/self.n)*(self.T*self.Nrho_bracket)
		self.Np_prime = (self.Teq/self.Q0)*(self.mbar/self.n)*(self.T*self.Np_bracket)
		self.R = (1/self.gamma)*self.Np/self.Nrho
		dic = pf.plasma_params(self.n, self.T, self.Q, self.L_net, B = 12)
		self.lambda_th = dic['lambda_th'].value
		self.lambda_F = dic['lambda_F_para'].value
		self.modes
		self.n_over_k
		return self.Q, self.H, self.L_net, self.balbus, self.isochoric, self.Np_prime, self.Nrho_prime, self.Nrho, self.Np, self.R, self.lambda_th, self.lambda_F, self.tcool, self.kappa_iso, self.modes, self.n_over_k
