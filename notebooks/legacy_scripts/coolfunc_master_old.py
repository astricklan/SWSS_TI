"""
Class for calculating cooling functions and their rates/modes.  Includes SPEX (Schure et al.(2009)), Klimchuk (Klimchuk & Luna (2019)), Koyama (Koyama & Inutsuka(2002)), and Hildner (1974).

Author: Amanda Stricklan
Institution: Los Alamos National Laboratory
Contact: astricklan@lanl.gov
Los Alamos National Laboratory

Copyright 2024 Los Alamos National Security, LLC.

"""
import sympy as sym
# from sympy import *
import numpy as np
#import plasma_functions as pf
import DRsolver
import importlib
#importlib.reload(pf)
importlib.reload(DRsolver)
import astropy.units as u

from plasmapy.formulary import Coulomb_logarithm


import warnings
warnings.simplefilter("ignore", UserWarning)
warnings.simplefilter("ignore", category=Warning)


class COOL_FUNC:
    '''
    COOL_FUNC class first calls a specific cooling function, then uses the Lambda(T) and Gamma(n) values to calculate parameters such as Lnet, instability growth rates, etc. 

    '''
    def __init__(self,inputs):
        # constants
        self.mbar = .5*1.67262178e-24
        self.kb = 1.3807e-16
        self.gamma = 5/3
        self.Npts = 10000 #number of points to plot for modes

        # all functions
        self.func = inputs['func']# 'spex', 'klimchuk', 'koyama', 'klimchukTNE', 'hildner', FUNCTIONS STILL UNDER CONSTRUCTION: 'colgan', 'spex_spline'
        self.n = inputs['n']# mesh grid
        self.T = inputs['T']# mesh grid
        self.a = inputs['a']# density dependence
        self.T0 = inputs['T0']# for heating
        self.n0 = inputs['n0'] # for heating
        self.Teq = inputs['Teq']# temp on equilibrium curve 

        self.wave = 1#inputs['wave']# 10
        self.lambda_T = inputs['lambda_T'] # temperature scale height, lambda_T = T/(dT/ds)
        self.s_max = inputs['s_max'] # maximum length of loop
        self.TC = inputs['TC'] # True/False, turn on thermal conduction
        self.global_loop = inputs['global'] # True/False, turn on global or local simulation

        # for Klimchuk TNE loop
        self.lambda_tot = inputs['lambda_tot'] # to non-dimensionalize exponent in heating function  
        self.Q_footpoint = inputs['Q_footpoint'] # heating input for klimchuk TNE (footpoints)
        self.Qbkg = inputs['Qbkg'] # background heating
        self.L = inputs['L'] # intiial chromosphere to apex half length of the loop
        self.s = inputs['s'] # position along loop
        self.sch = inputs['sch'] # intitial footpoint position (top of the chromosphere)
        self.symmetry = inputs['sym'] # is the loop symmestric?  i.e., is the heating of both footpoints the same?
        
        # for Hildner
        self.sH = 1 # spatial decay length of the heating source

        
    
    def spex_spline(self):
        '''
        spex piecewise function, solar corona
        '''
        self.Q = 0
        self.dlogQ_dT = 0
        self.dQ_dT = 0
        self.H = 0

    def colgan(self):
        print('colgan')
        '''
        Colgan piecewise function, solar corona
        '''
        self.Q = 0
        self.dlogQ_dT = 0
        self.dQ_dT = 0
        self.H = 0

    def spex(self):
        '''
        SPEX piecewise function, solar corona, taken from Schure et al. 2009, which was later turned into a piecewise function by Hermans & Keppens 2021
        '''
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

        self.Lambda = float(np.piecewise(self.T, conditions, func))
        self.Lambda_0 = np.piecewise(self.Teq, conditions_Teq, func_Teq)
        self.C_H = np.piecewise(self.T0, conditions_T0, func_T0)
        self.Gamma = (self.n/self.n0)**(self.a-2) * self.C_H



        for i, c_ in enumerate(conditions):
            if c_:
                Lambda_ = func_T_[i]
                dLambda_ = sym.diff(Lambda_, T_)
                self.dLambda_dT =  dLambda_.subs(T_,self.T)
                
                logLambda_ = sym.log(Lambda_)
                dlogLambda_ = sym.diff(logLambda_, T_)
                self.dlogLambda_dT =  dlogLambda_.subs(T_,self.T)
                if self.dlogLambda_dT == 0:
                    self.dlogLambda_dT = -1e-30
                else:
                    self.dlogLambda_dT = self.dlogLambda_dT

        n_ = sym.symbols('n_')
        Gamma_ = (n_/self.n0)**(self.a-2) * self.C_H
        dGamma = sym.diff(Gamma_, n_)
        self.dGamma_dn = dGamma.subs(n_,self.n)

    def koyama(self):
        '''
        Koyama and Inutsuka analytical function, ISM, taken from Koyama & Inutsuka 2002, with correction provided by V´azquez-Semadeni et al. (2007) 
        '''
        self.C_H = 2e-26
        self.Gamma = (self.n/self.n0)**(self.a-2) * self.C_H
        self.Lambda = (1e7*np.exp(-118400/(self.T+1000)) + .014*np.sqrt(self.T)*np.exp(-92/self.T)) * self.C_H
        self.Lambda_0 = (1e7*np.exp(-118400/(self.T0+1000)) + .014*np.sqrt(self.T0)*np.exp(-92/self.T0)) * self.C_H

        T_ = sym.symbols('T_')
        Lambda_ = (1e7*sym.exp(-118400/(T_+1000)) + .014*sym.sqrt(T_)*sym.exp(-92/T_)) * self.C_H
        dLambda_ = sym.diff(Lambda_, T_)
        self.dLambda_dT =  dLambda_.subs(T_,self.T)

        logLambda_ = sym.log(Lambda_)
        dlogLambda_ = sym.diff(logLambda_, T_)
        self.dlogLambda_dT =  dlogLambda_.subs(T_,self.T)
        if self.dlogLambda_dT == 0:
            self.dlogLambda_dT = -1e-200
        else:
            self.dlogLambda_dT = self.dlogLambda_dT

        n_ = sym.symbols('n_')
        Gamma_ = (n_/self.n0)**(self.a-2) * self.C_H
        dGamma = sym.diff(Gamma_, n_)
        self.dGamma_dn = dGamma.subs(n_,self.n)

    def klimchuk(self):
        '''
        Cooling function taken from Klimchuk et al. 2008, for solar corona
        '''
        func = [1.09e-31*self.T**2, 8.87e-17*self.T**(-1),1.9e-22,
            3.53e-13*self.T**(-3/2),3.46e-25*self.T**(1/3),
            5.49e-16*self.T**(-1),1.96e-27*self.T**(1/2)]
        
        func_Teq = [1.09e-31*self.Teq**2, 8.87e-17*self.Teq**(-1),1.9e-22,
            3.53e-13*self.Teq**(-3/2),3.46e-25*self.Teq**(1/3),
            5.49e-16*self.Teq**(-1),1.96e-27*self.Teq**(1/2)]
        
        T_ = sym.symbols('T_')
        func_T_ = [1.09e-31*T_**2, 8.87e-17*T_**(-1),1.9e-22,
            3.53e-13*T_**(-3/2),3.46e-25*T_**(1/3),
            5.49e-16*T_**(-1),1.96e-27*T_**(1/2)]
    
    # array of conditions
        conditions= [((self.T>0.0)&(self.T<=10**(4.97))), 
            ((self.T>10**(4.97))&(self.T<=10**(5.67))),
            ((self.T>10**(5.67))&(self.T<=10**(6.18))),
            ((self.T>10**(6.18))&(self.T<=10**(6.55))),
            ((self.T>10**(6.55))&(self.T<=10**(6.90))),
            ((self.T>10**(6.90))&(self.T<=10**(7.63))),
            self.T>=10**(7.63)]
        
        conditions_Teq = [((self.Teq>0.0)&(self.Teq<=10**(4.97))), 
            ((self.Teq>10**(4.97))&(self.Teq<=10**(5.67))),
            ((self.Teq>10**(5.67))&(self.Teq<=10**(6.18))),
            ((self.Teq>10**(6.18))&(self.Teq<=10**(6.55))),
            ((self.Teq>10**(6.55))&(self.Teq<=10**(6.90))),
            ((self.Teq>10**(6.90))&(self.Teq<=10**(7.63))),
            self.Teq>=10**(7.63)]

        self.Lambda = float(np.piecewise(self.T, conditions, func))
        self.Lambda_0 = np.piecewise(self.Teq, conditions_Teq, func_Teq)
        self.C_H = 3.53e-13 * (1998150)**(-3/2)
        self.Gamma = (self.n/self.n0)**(self.a-2) * self.C_H



        for i, c_ in enumerate(conditions):
            if c_:
                Lambda_ = func_T_[i]
                dLambda_ = sym.diff(Lambda_, T_)
                self.dLambda_dT =  dLambda_.subs(T_,self.T)
                
                logLambda_ = sym.log(Lambda_)
                dlogLambda_ = sym.diff(logLambda_, T_)
                self.dlogLambda_dT =  dlogLambda_.subs(T_,self.T)
                if self.dlogLambda_dT == 0:
                    self.dlogLambda_dT = -1e-30
                else:
                    self.dlogLambda_dT = self.dlogLambda_dT

        n_ = sym.symbols('n_')
        Gamma_ = (n_/self.n0)**(self.a-2) * self.C_H
        dGamma = sym.diff(Gamma_, n_)
        self.dGamma_dn = dGamma.subs(n_,self.n)

    def klimchukTNE(self):
            '''
            Klimchuk piecewise function for a TNE loop, taken from Klimchuk & Luna (2019)
            '''
        
        # array of conditions
            conditions = [self.T>=10**5.0, 
                    ((self.T>=3*10**(4))&(self.T<10**(5.0))),
                    ((self.T>=2.9*10**(4))&(self.T<3*10**(4)))]
            
            conditions_Teq = [self.Teq>=10**5.0, 
                    ((self.Teq>=3*10**(4))&(self.Teq<10**(5.5))),
                    ((self.Teq>=2.9*10**(4))&(self.Teq<3*10**(4)))]
            
            func = [10**(-18.75)*self.T**(-1/2), 
                    10**(-36.25)*self.T**(3),
                    10**(-25.518)*(self.T - 2.95*10**4)]
            
            func_Teq = [10**(-18.75)*self.Teq**(-1/2), 
                    10**(-36.25)*self.Teq**(3),
                    10**(-25.518)*(self.Teq - 2.95*10**4)]
            
            T_ = sym.symbols('T_')
            func_T_ = [10**(-18.75)*T_**(-1/2), 
                    10**(-36.25)*T_**(3),
                    10**(-25.518)*(T_ - 2.95*10**4)]
        
            self.Lambda = np.piecewise(self.T, conditions, func)/4 # cooling
            self.Lambda_0 = np.piecewise(self.Teq, conditions_Teq, func_Teq)/4

            if self.Lambda < 0:
                self.Lambda = 1e-100
            else:
                self.Lambda = self.Lambda

            if self.symmetry == True:
                self.Qsi = self.Q_footpoint
                self.Qwi = self.Q_footpoint
                self.lambda_w = self.lambda_tot
                self.lambda_s = self.lambda_tot
            else:
                pass
            if self.Q_footpoint == 0:
                self.C_H = self.Qbkg
            else:
                self.C_H = self.Qsi*np.exp((self.sch-self.s)/self.lambda_s) + self.Qwi * np.exp((self.s - 2*self.L - self.sch)/self.lambda_w) + self.Qbkg
            self.Gamma = self.C_H/(self.n**2)
            for i, c_ in enumerate(conditions):
                if c_:
                    Lambda_ = func_T_[i]/4
                    dLambda_ = sym.diff(Lambda_, T_)
                    self.dLambda_dT =  dLambda_.subs(T_,self.T)
                    
                    logLambda_ = sym.log(Lambda_)
                    dlogLambda_ = sym.diff(logLambda_, T_)
                    self.dlogLambda_dT =  dlogLambda_.subs(T_,self.T)
                    if self.dlogLambda_dT == 0:
                        self.dlogLambda_dT = -1e-30
                    else:
                        self.dlogLambda_dT = self.dlogLambda_dT

            n_ = sym.symbols('n_')
            Gamma_ = self.C_H/(n_**2)
            dGamma = sym.diff(Gamma_, n_)
            self.dGamma_dn = dGamma.subs(n_,self.n)

    def hildner(self):
        '''
        Hildner piecewise function, solar corona, Hildner (1974)
        '''
        conditions = [(1.5e4>self.T),
                    (1.5e4<=self.T)&(self.T<8e4),
                    (8e4<=self.T)&(self.T<3e5),
                    (3e5<=self.T)&(self.T<8e5),
                    (8e5<=self.T)&(self.T<1e7)]

        func = [4.92e-54*self.T**7.4,
                1.2e-30*self.T**1.8,
                8e-22*self.T**0.0,
                3.94e-8*self.T**-2.5,
                5.51e-17*self.T**-1.0]

        conditions_Teq = [(1.5e4>self.Teq),
                    (1.5e4<=self.Teq)&(self.Teq<8e4),
                    (8e4<=self.Teq)&(self.Teq<3e5),
                    (3e5<=self.Teq)&(self.Teq<8e5),
                    (8e5<=self.Teq)&(self.Teq<1e7)]

        func_Teq = [4.92e-54*self.Teq**7.4,
                1.2e-30*self.Teq**1.8,
                8e-22*self.Teq**0.0,
                3.94e-8*self.Teq**-2.5,
                5.51e-17*self.Teq**-1.0]

        conditions_T0 = [(1.5e4>self.T0),
                    (1.5e4<=self.T0)&(self.T0<8e4),
                    (8e4<=self.T0)&(self.T0<3e5),
                    (3e5<=self.T0)&(self.T0<8e5),
                    (8e5<=self.T0)&(self.T0<1e7)]

        func_T0 = [4.92e-54*self.T0**7.4,
                1.2e-30*self.T0**1.8,
                8e-22*self.T0**0.0,
                3.94e-8*self.T0**-2.5,
                5.51e-17*self.T0**-1.0]

        T_ = sym.symbols('T_')
        func_T_ = [4.92e-54*T_**7.4,
                1.2e-30*T_**1.8,
                8e-22*T_**0.0,
                3.94e-8*T_**-2.5,
                5.51e-17*T_**-1.0]
        

        self.Lambda = float(np.piecewise(self.T, conditions, func))
        self.Lambda_0 = np.piecewise(self.Teq, conditions_Teq, func_Teq)


        self.C_H = 1e-3*(1 - np.exp(1/(self.sH/self.L)))
        self.Gamma = (self.n/self.n0)**(self.a-2) * self.C_H



        for i, c_ in enumerate(conditions):
            if c_:
                Lambda_ = func_T_[i]
                dLambda_ = sym.diff(Lambda_, T_)
                self.dLambda_dT =  dLambda_.subs(T_,self.T)
                
                logLambda_ = sym.log(Lambda_)
                dlogLambda_ = sym.diff(logLambda_, T_)
                self.dlogLambda_dT =  dlogLambda_.subs(T_,self.T)
                if self.dlogLambda_dT == 0:
                    self.dlogLambda_dT = -1e-30
                else:
                    self.dlogLambda_dT = self.dlogLambda_dT

        n_ = sym.symbols('n_')
        Gamma_ = (n_/self.n0)**(self.a-2) * self.C_H
        dGamma = sym.diff(Gamma_, n_)
        self.dGamma_dn = dGamma.subs(n_,self.n)

    def plasma_params(self):
        '''
        Returns plasmapy parameters
        '''
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        rho = self.mbar*self.n # set mass density
        self.L_net = self.Lambda - self.Gamma

        c_v = (self.kb/self.mbar)/(2/3) # calculate Cv
        E_th = self.T * c_v # calculate energy
        Qfactor = (self.n**2)/rho

        self.t_cool = E_th/(self.Lambda*Qfactor) #t_cool
        self.t_thermal = E_th/(abs(self.L_net)*Qfactor) #t_thermal
        cs = np.sqrt(self.kb*self.T /self.mbar) # sound speed
        
        #thermal length
        llambda_i = Coulomb_logarithm(self.T * 8.6173e-5 * u.eV, self.n, ('H+', 'H+')) #Coulomb logarithm for ions
        k_para = self.T**(5/2) * 1.84e-5/llambda_i # paralell thermal conductivity
        
        self.lambda_F = 2*np.pi*np.sqrt(k_para * self.T/(self.Lambda*self.n**2)) # Field length, parallel
        self.lambda_th = cs * self.t_thermal #thermal length
        self.lambda_cool = cs * self.t_cool #cooling length
        return self.t_cool, self.t_thermal, self.lambda_F, self.lambda_th, self.lambda_cool

    def getcoolheat(self): 
        '''
        Returns Lambda(T) and Gamma(n) directly from cooling functions, as well as dLambda(T)/dT.
        '''
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        return self.Lambda, self.Gamma#, self.dLambda_dT

    def getLnet(self):
        '''
        Returns Lnet = Lambda(T) - Gamma(n) 
        '''
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        
        self.L_net = self.Lambda - self.Gamma
        
        return self.L_net
    
    def getLnetprime(self):
        '''
        Returns dimensionless Lnet, divided by Lambda(T_0), primarily used for Euler calculation of cooling times. 
        '''
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        
        self.L_net_prime = (self.Lambda - self.Gamma)/self.Lambda_0
        
        return self.L_net_prime

    def getrates(self):
        '''
        Returns Nrho and Np instability growth rates.  Also provides dimensionless Nrho and Np, provided by Waters & Proga 2019.
        Option to calculate for global (T, Lambda) and local (T0, Lambda_) simulations, as well as turning on and off thermal conduction. 
        '''
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        
        self.L_net = self.Lambda - self.Gamma

        Np_bracket = (self.n/(self.T*self.mbar))*(self.dLambda_dT + (self.n/self.T)*self.dGamma_dn - 2*self.L_net/self.T)
        Nrho_bracket = (self.n/(self.T*self.mbar))*(self.dLambda_dT - self.L_net/self.T)
  
        self.plasma_params()
        llambda = np.min((0.1*self.s_max, 0.1*np.abs(self.lambda_T))) # denomenator in thermal conduction term, takes whichever value is smaller: loop size or thermal scale height


        # for global values, with thermal conduction
        if (self.global_loop == True) & (self.TC == True):
            self.Nrho_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Nrho_bracket) + (self.lambda_F/llambda)**2
            self.Np_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Np_bracket) + (self.lambda_F/llambda)**2
            self.Nrho = self.T*Nrho_bracket + (self.Lambda/self.T)*(self.n/self.mbar)*(self.lambda_F/llambda)**2
            self.Np = self.T*Np_bracket + (self.Lambda/self.T)*(self.n/self.mbar)*(self.lambda_F/llambda)**2
        
        # for global values, without thermal conduction
        elif (self.global_loop == True) & (self.TC == False):
            self.Nrho_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Nrho_bracket)
            self.Np_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Np_bracket)
            self.Nrho = self.T*Nrho_bracket
            self.Np = self.T*Np_bracket
        
        # for local values, with thermal conduction
        elif (self.global_loop == False) & (self.TC == True):
            self.Nrho_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Nrho_bracket)  + (self.lambda_F/llambda)**2
            self.Np_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Np_bracket)  + (self.lambda_F/llambda)**2
            self.Nrho = self.T*Nrho_bracket + (self.lambda_F/llambda)**2
            self.Np = self.T*Np_bracket + (self.lambda_F/llambda)**2
        
        # for local values, without thermal conduction
        else:
            self.Nrho_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Nrho_bracket)
            self.Np_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Np_bracket)
            self.Nrho = self.T*Nrho_bracket
            self.Np = self.T*Np_bracket

        return self.Np, self.Nrho, self.Np_prime, self.Nrho_prime
    
    def getLambdaeff(self):
        '''
        Returns Lambda_eff for both isobaric and isochoric instability.  Thermal conduction can be turned on or off.
        '''
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        
        # get required values for calculations
        self.L_net = self.Lambda - self.Gamma

        # use plasma class to find Field length
        self.plasma_params()
        llambda = np.min((0.1*self.s_max, 0.1*np.abs(self.lambda_T))) # denomenator in thermal conduction term, takes whichever value is smaller: loop size or thermal scale height
        
        # for thermal conduction
        if (self.TC == True):
            self.Lambda_chor = (self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2) / self.dlogLambda_dT
        
        # for without thermal conduction
        else:
            self.Lambda_chor = (self.L_net/self.T)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T) / self.dlogLambda_dT
        return self.Lambda_chor, self.Lambda_bar, self.dlogLambda_dT
    
    def Lambdaeff_mask(self):
        '''
        Returns boolean arrays for Lambda_eff for, isobaric and isochoric instability, as well as both.
        '''
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        
        self.getLambdaeff()
        self.getcoolheat()
    
        cond1 = ((self.dlogLambda_dT < 0) and (self.Lambda > self.Lambda_bar)) # isobaric
        cond2 = ((self.dlogLambda_dT > 0) and (self.Lambda < self.Lambda_bar)) # isobaric
        cond3 = ((self.dlogLambda_dT < 0) and (self.Lambda > self.Lambda_chor)) # isochoric
        cond4 = ((self.dlogLambda_dT > 0) and (self.Lambda < self.Lambda_chor)) # isochoric
        
        if (cond1 or cond2) and (cond3 or cond4):
            self.Lambdaeff_both = True
            self.Lambdaeff_isobaric = False
            self.Lambdaeff_isochoric = False
        elif (cond1 or cond2) and not (cond3 or cond4):
            self.Lambdaeff_both = False
            self.Lambdaeff_isobaric = True
            self.Lambdaeff_isochoric = False
        elif (cond3 or cond4) and not (cond1 or cond2):
            self.Lambdaeff_both = False
            self.Lambdaeff_isobaric = False
            self.Lambdaeff_isochoric = True
        else:
            self.Lambdaeff_both = False
            self.Lambdaeff_isobaric = False
            self.Lambdaeff_isochoric = False

        return self.Lambdaeff_isobaric, self.Lambdaeff_isochoric, self.Lambdaeff_both

    def getmodes(self):
        '''
        Returns instability modes, and n/k
        '''
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        
        self.plasma_params()
        self.getrates()

        llambda = self.lambda_F/self.lambda_th #thermal conduction 
        k_num = 2*np.pi/self.wave
        
        
        if self.TC == True:
            self.omodes = np.empty(3)
            self.emodes = np.empty(3)
            self.dmodes = np.empty(3)
            self.omodes.fill(np.NaN)
            self.emodes.fill(np.NaN)
            self.dmodes.fill(np.NaN)
        
            
            params = {}
            params['gamma'] = 5./3.
            params['N_p'] = float(self.Np_prime)
            params['N_rho'] = float(self.Nrho_prime)
            params['k'] = k_num
            params['lambdaF'] = llambda


            DR = DRsolver.TImodes(params)
            roots,errors = DR.getRoots()
            # check 
            for j, ele in enumerate(roots):
                if abs(ele.imag) < 1e-12: # select real roots
                    if ele.real > 0: # unstable
                        self.emodes[j] = ele.real
                    else: # damped
                        self.dmodes[j] = ele.real
                elif ele.real > 0: # overstable
                    self.omodes[j] = ele.real
                else:
                    pass
        
        else:
            self.omodes = np.empty(3)
            self.emodes = np.empty(3)
            self.dmodes = np.empty(3)
            self.omodes.fill(np.NaN)
            self.emodes.fill(np.NaN)
            self.dmodes.fill(np.NaN)
            
            for i in range(0,self.Npts):
                params = {}
                params['gamma'] = 5./3.
                params['N_p'] = float(self.Np_prime)
                params['N_rho'] = float(self.Nrho_prime)
                params['k'] = k_num
                params['lambdaF'] = 0


                DR = DRsolver.TImodes(params)
                roots,errors = DR.getRoots()
                # check 
                for j, ele in enumerate(roots):
                    if abs(ele.imag) < 1e-12: # select real roots
                        if ele.real > 0: # unstable
                            self.emodes[j] = ele.real
                        else: # damped
                            self.dmodes[j] = ele.real
                    elif ele.real > 0: # overstable
                        self.omodes[j] = ele.real
                    else:
                        pass

        for i in range(0,3):
            self.modes = self.emodes[i]
            self.n_over_k = self.modes/k_num
        return self.emodes, self.dmodes, self.omodes, self.modes, self.n_over_k

    def returnmesh(self):
        '''
        When creating a mesh of n, T, returns all values for every mesh point
        '''
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        
        # Lnet, isobaric, isochoric contours
        self.L_net = self.Lambda - self.Gamma
        self.isobaric = self.T*self.dLambda_dT + self.n*self.dGamma_dn - 2*self.L_net
        self.isochoric = self.dLambda_dT -self.L_net/self.T
        
        # lambda values
        self.plasma_params()
        self.kappa_iso = 0.9*self.lambda_F/(2*np.pi*self.lambda_th)
        
        # rates, Lambda_eff
        llambda = self.lambda_th#np.min((0.1*self.s_max, 0.1*np.abs(self.lambda_T)))

        Np_bracket = (self.n/(self.T*self.mbar))*(self.dLambda_dT + (self.n/self.T)*self.dGamma_dn - 2*self.L_net/self.T)
        Nrho_bracket = (self.n/(self.T*self.mbar))*(self.dLambda_dT - self.L_net/self.T)
        
        # for global values, with thermal conduction
        if (self.global_loop == True) & (self.TC == True):
            self.Nrho_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Nrho_bracket) + (self.lambda_F/llambda)**2
            self.Np_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Np_bracket) + (self.lambda_F/llambda)**2
            self.Nrho = self.T*Nrho_bracket + (self.Lambda/self.T)*(self.n/self.mbar)*(self.lambda_F/llambda)**2
            self.Np = self.T*Np_bracket + (self.Lambda/self.T)*(self.n/self.mbar)*(self.lambda_F/llambda)**2
            self.Lambda_chor = (self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2) / self.dlogLambda_dT
        
        # for global values, without thermal conduction
        elif (self.global_loop == True) & (self.TC == False):
            self.Nrho_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Nrho_bracket)
            self.Np_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Np_bracket)
            self.Nrho = self.T*Nrho_bracket
            self.Np = self.T*Np_bracket
            self.Lambda_chor = (self.L_net/self.T)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T) / self.dlogLambda_dT
        
        # for local values, with thermal conduction
        elif (self.global_loop == False) & (self.TC == True):
            self.Nrho_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Nrho_bracket)  + (self.lambda_F/llambda)**2
            self.Np_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Np_bracket)  + (self.lambda_F/llambda)**2
            self.Nrho = self.T*Nrho_bracket + (self.lambda_F/llambda)**2
            self.Np = self.T*Np_bracket + (self.lambda_F/llambda)**2
            self.Lambda_chor = (self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2) / self.dlogLambda_dT
        
        # for local values, without thermal conduction
        else:
            self.Nrho_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Nrho_bracket)
            self.Np_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Np_bracket)
            self.Nrho = self.T*Nrho_bracket
            self.Np = self.T*Np_bracket
            self.Lambda_chor = (self.L_net/self.T)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T) / self.dlogLambda_dT


        return self.Lambda, self.Gamma, self.dLambda_dT, self.L_net, self.isobaric, self.isochoric, self.Lambda_chor, self.Lambda_bar, self.dlogLambda_dT, self.Np, self.Nrho, self.Np_prime, self.Nrho_prime, self.lambda_th, self.lambda_cool, self.lambda_F, self.t_cool, self.t_thermal
    
    def returnsingle(self):
        if self.func == 'klimchuk':
            self.klimchuk()
        elif self.func == 'klimchukTNE':
            self.klimchukTNE()
        elif self.func == 'koyama':
            self.koyama()
        elif self.func == 'spex':
            self.spex()
        elif self.func == 'hildner':
            self.hildner()
        elif self.func == 'spex_spline':
            self.spex_spline()
        elif self.func == 'colgan':
            self.colgan()
        else:
            print ('Choose valid cooling function: klimchuk, klimchukTNE, koyama, spex, or hildner')
        
                # Lnet, isobaric, isochoric contours
        self.L_net = self.Lambda - self.Gamma
        self.isobaric = self.T*self.dLambda_dT + self.n*self.dGamma_dn - 2*self.L_net
        self.isochoric = self.dLambda_dT -self.L_net/self.T
        
        # lambda values
        self.plasma_params()
        self.kappa_iso = 0.9*self.lambda_F/(2*np.pi*self.lambda_th)
        
        # rates, Lambda_eff
        llambda = np.min((0.1*self.s_max, 0.1*np.abs(self.lambda_T)))

        Np_bracket = (self.n/(self.T*self.mbar))*(self.dLambda_dT + (self.n/self.T)*self.dGamma_dn - 2*self.L_net/self.T)
        Nrho_bracket = (self.n/(self.T*self.mbar))*(self.dLambda_dT - self.L_net/self.T)
        
        # for global values, with thermal conduction
        if (self.global_loop == True) & (self.TC == True):
            self.Nrho_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Nrho_bracket) + (self.lambda_F/llambda)**2
            self.Np_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Np_bracket) + (self.lambda_F/llambda)**2
            self.Nrho = self.T*Nrho_bracket + (self.lambda_F/llambda)**2
            self.Np = self.T*Np_bracket + (self.lambda_F/llambda)**2
            self.Lambda_chor = (self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2) / self.dlogLambda_dT
        
        # for global values, without thermal conduction
        elif (self.global_loop == True) & (self.TC == False):
            self.Nrho_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Nrho_bracket)
            self.Np_prime = (self.T/self.Lambda)*(self.mbar/self.n)*(self.T*Np_bracket)
            self.Nrho = self.T*Nrho_bracket
            self.Np = self.T*Np_bracket
            self.Lambda_chor = (self.L_net/self.T)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T) / self.dlogLambda_dT
        
        # for local values, with thermal conduction
        elif (self.global_loop == False) & (self.TC == True):
            self.Nrho_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Nrho_bracket)  + (self.lambda_F/llambda)**2
            self.Np_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Np_bracket)  + (self.lambda_F/llambda)**2
            self.Nrho = self.T*Nrho_bracket + (self.lambda_F/llambda)**2
            self.Np = self.T*Np_bracket + (self.lambda_F/llambda)**2
            self.Lambda_chor = (self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T - (self.Lambda/self.T)*(self.lambda_F/llambda)**2) / self.dlogLambda_dT
        
        # for local values, without thermal conduction
        else:
            self.Nrho_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Nrho_bracket)
            self.Np_prime = (self.Teq/self.Lambda_0)*(self.mbar/self.n)*(self.T*Np_bracket)
            self.Nrho = self.T*Nrho_bracket
            self.Np = self.T*Np_bracket
            self.Lambda_chor = (self.L_net/self.T)/self.dlogLambda_dT
            self.Lambda_bar = ((-self.n/self.T)*self.dGamma_dn + 2*self.L_net/self.T) / self.dlogLambda_dT

        # modes, for single point (n1)
        self.getmodes()
        self.modes
        self.n_over_k
        return self.Lambda, self.Gamma, self.dLambda_dT, self.L_net, self.isobaric, self.isochoric, self.Lambda_chor, self.Lambda_bar, self.dlogLambda_dT, self.Np, self.Nrho, self.Np_prime, self.Nrho_prime, self.lambda_th, self.lambda_cool, self.lambda_F, self.t_cool, self.t_thermal, self.kappa_iso, self.modes, self.n_over_k 
