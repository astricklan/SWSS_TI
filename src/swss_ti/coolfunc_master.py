"""
Class for calculating cooling functions and their rates/modes.

Most callers should construct a COOL_FUNC instance, then use:
* getcoolheat() to inspect the cooling/heating coefficients and derivatives;
* returnmesh() to generate a density/temperature grid mesh and populate it with cooling/heating rates and derivatives;
* getmodes() to solve the dispersion relation over a wavelength grid.

This module takes numeric cgs inputs, not unit-bearing quantities. Its
COOL_FUNC.plasma_params() method is distinct from the standalone function
of the same name in plasma_functions.py.

See Stricklan, Waters & Klimchuk (2025), Appendix A for the cooling curves
and Sections II - III for the stability criteria:
https://doi.org/10.3847/1538-4357/adf960

Author: Amanda Stricklan
Institution: Los Alamos National Laboratory
Contact: astricklan@lanl.gov
Los Alamos National Laboratory

Copyright 2024 Los Alamos National Security, LLC.
"""
import astropy.units as u
import numpy as np
import sympy as sym
from plasmapy.formulary import Coulomb_logarithm

import DRsolver

class COOL_FUNC:
    """Evaluate cooling, heating, and stability diagnostics for one (n, T).

    The supported prescriptions are "KI02" (interstellar gas), "SPEX"
    (optically thin plasma), and "KL19" (a coronal loop). Lambda is the
    radiative cooling coefficient and Gamma is the heating coefficient,
    both in erg cm^3 s^-1. Their difference, L_net, is positive for net
    cooling; multiply by n**2 to obtain the volumetric net loss rate.

    Methods populate attributes and also return values. Use a fresh instance
    for each mesh point. The example below uses the same zero defaults for
    unused keys as the mesh generator, and does not turn on conduction.

    Example
    -------
    >>> from collections import defaultdict
    >>> inputs = defaultdict(int, func="KI02", n=1.0, T=1e4, n0=1.0,
    ...                      T0=1e4, a=1, T_h=1e6, TC=False,
    ...                      lambda_type="lambda_F", lambda_input=1.0,
    ...                      **{"global": True})
    >>> model = COOL_FUNC(inputs)
    >>> cooling, heating, d_cooling_dT, d_heating_dn, net = model.getcoolheat()
    """
    def __init__(self, inputs):
        """Store the state and settings supplied in a mapping.

        Supply n and n0 (cm^-3), T, T0 and T_h (K), and a (the density
        exponent of volumetric heating where applicable). The legacy
        constructor reads every key shown below, even when a method does
        not use it. In particular, supply loop geometry in cm and KL19
        heating amplitudes in erg cm^-3 s^-1 when using footpoint heating.
        """
        # Gas constants in cgs and the number of samples for getmodes().
        self.mbar = .5*1.67262178e-24
        self.kb = 1.3807e-16
        self.gamma = 5/3
        self.Npts = 10000

        # Current state, reference state, and heating prescription.
        self.func = inputs['func']
        self.n = inputs['n']
        self.T = inputs['T']
        self.a = inputs['a']
        self.T_h = inputs['T_h']  # Temperature used to set SPEX heating.
        self.n0 = inputs['n0']
        self.T0 = inputs['T0']

        # Perturbation wavelength and choice of normalization.
        self.wave = inputs['wave']  # Retained for legacy callers.
        self.llambda_type = inputs['lambda_type']
        # Multiplier for "lambda_th"/"lambda_F", or length in cm for "custom".
        self.lambda_input = inputs['lambda_input']
        self.s_max = inputs['s_max']  # Legacy loop-size input.
        self.TC = inputs['TC']
        self.global_loop = inputs['global']  # True: use the current state.

        # KL19 footpoint and background heating.
        self.lambda_tot = inputs['lambda_tot']  # Heating scale length.
        self.Q_footpoint = inputs['Q_footpoint']
        self.Qbkg = inputs['Qbkg']
        self.L = inputs['L']  # Coronal half-length.
        self.s = inputs['s']  # Position along the loop.
        self.sch = inputs['sch']  # Position of the top of the chromosphere.
        self.symmetry = inputs['sym']  # Equal footpoint heating if True.

    # Cooling and heating prescriptions

    def SPEX(self):
        """Set SPEX rates and derivatives from piecewise power laws.

        The fit is from Schure et al. (2009) and Hermans & Keppens (2021).
        T_h selects the cooling coefficient used to normalize heating.
        """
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
        conditions_T_h = [(10<self.T_h)&(self.T_h<10**1.422),
                (10**1.422<self.T_h)&(self.T_h<10**2.806),
                (10**2.806<self.T_h)&(self.T_h<10**3.980),
                (10**3.980<self.T_h)&(self.T_h<10**4.177),
                (10**4.177<self.T_h)&(self.T_h<10**4.443),
                (10**4.443<self.T_h)&(self.T_h<10**4.832),
                (10**4.832<self.T_h)&(self.T_h<10**5.397),
                (10**5.397<self.T_h)&(self.T_h<10**5.570),
                (10**5.570<self.T_h)&(self.T_h<10**5.890),
                (10**5.890<self.T_h)&(self.T_h<10**6.323),
                (10**6.323<self.T_h)&(self.T_h<10**6.505),
                (10**6.505<self.T_h)&(self.T_h<10**6.941),
                (10**6.941<self.T_h)&(self.T_h<10**7.385),
                (10**7.385<self.T_h)&(self.T_h<10**8.160)]
        func_T_h = [10**(-35.314)*self.T_h**5.452,
                10**(-29.195)*self.T_h**1.150,
                10**(-26.912)*self.T_h**0.337,
                10**(-108.273)*self.T_h**20.777,
                10**(-18.971)*self.T_h**(-0.602),
                10**(-32.19)*self.T_h**2.374,
                10**(-21.217)*self.T_h**0.102,
                10**(-0.247)*self.T_h**(-3.784),
                10**(-15.415)*self.T_h**(-1.061),
                10**(-19.275)*self.T_h**(-0.406),
                10**(-9.387)*self.T_h**(-1.992),
                10**(-22.476)*self.T_h**0.020,
                10**(-17.437)*self.T_h**(-0.706),
                10**(-25.026)*self.T_h**0.321]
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
        self.Lambda_0 = np.piecewise(self.T0, conditions_T0, func_T0)
        self.Lambda_h = np.piecewise(self.T_h, conditions_T_h, func_T_h)
        self.Gamma = (self.n/1e9)**(self.a-2) * self.Lambda_h
        self.Gamma_0 = (self.n0/1e9)**(self.a-2) * self.Lambda_h
        for i, c_ in enumerate(conditions):
            if c_:
                Lambda_ = func_T_[i]
                dLambda_ = sym.diff(Lambda_, T_)
                self.dLambda_dT =  dLambda_.subs(T_,self.T)

        n_ = sym.symbols('n_')
        Gamma_ = (n_/1e9)**(self.a-2) * self.Lambda_h
        dGamma = sym.diff(Gamma_, n_)
        self.dGamma_dn = dGamma.subs(n_,self.n)

    def KI02(self):
        """Set rates and derivatives for the KI02 interstellar cooling fit.

        Uses Koyama & Inutsuka (2002) with the correction from
        Vázquez-Semadeni et al. (2007). The code retains the legacy
        symbolic heating derivative; verify it before varying n0.
        """
        self.Gamma_00 = 2e-26
        self.Gamma = (self.n)**(self.a-2) * self.Gamma_00
        self.Gamma_0 = (self.n0)**(self.a-2) * self.Gamma_00
        self.Lambda = (1e7*np.exp(-118400/(self.T+1000)) + .014*np.sqrt(self.T)*np.exp(-92/self.T)) * self.Gamma_00
        self.Lambda_0 = (1e7*np.exp(-118400/(self.T0+1000)) + .014*np.sqrt(self.T0)*np.exp(-92/self.T0)) * self.Gamma_00
        T_ = sym.symbols('T_')
        Lambda_ = (1e7*sym.exp(-118400/(T_+1000)) + .014*sym.sqrt(T_)*sym.exp(-92/T_)) * self.Gamma_00
        dLambda_ = sym.diff(Lambda_, T_)
        self.dLambda_dT =  dLambda_.subs(T_,self.T)

        n_ = sym.symbols('n_')
        Gamma_ = (n_)**(self.a-2) * self.Gamma_0
        dGamma = sym.diff(Gamma_, n_)
        self.dGamma_dn = dGamma.subs(n_,self.n)

    def KL19(self):
        """Set rates and derivatives for the KL19 coronal-loop prescription.

        Uses the piecewise cooling curve from Klimchuk & Luna (2019) and
        background heating plus optional exponential footpoint heating.
        The 1/4 converts the radiative fit to the total-density convention.
        The legacy T0 masks overlap above 1e5 K; verify this branch before
        using diagnostics that depend on Lambda_0.
        """

        # Select the piecewise branch at T and at the reference T0.
        conditions = [self.T>=10**5.0,
                ((self.T>=3*10**(4))&(self.T<10**(5.0))),
                ((self.T>=2.9*10**(4))&(self.T<3*10**(4)))]

        conditions_T0 = [self.T0>=10**5.0,
                ((self.T0>=3*10**(4))&(self.T0<10**(5.5))),
                ((self.T0>=2.9*10**(4))&(self.T0<3*10**(4)))]

        func = [10**(-18.75)*self.T**(-1/2),
                10**(-36.25)*self.T**(3),
                10**(-25.518)*(self.T - 2.95*10**4)]

        func_T0 = [10**(-18.75)*self.T0**(-1/2),
                10**(-36.25)*self.T0**(3),
                10**(-25.518)*(self.T0 - 2.95*10**4)]

        T_ = sym.symbols('T_')
        func_T_ = [10**(-18.75)*T_**(-1/2),
                10**(-36.25)*T_**(3),
                10**(-25.518)*(T_ - 2.95*10**4)]

        self.Lambda = np.piecewise(self.T, conditions, func)/4 # cooling
        self.Lambda_0 = np.piecewise(self.T0, conditions_T0, func_T0)/4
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
        n_ = sym.symbols('n_')
        if self.Q_footpoint == 0:
            self.Gamma = self.Qbkg/(self.n**2)
            self.Gamma_0 = self.Qbkg/(self.n0**2)
            Gamma_ = self.Qbkg/(n_**2)
        else:
            self.Gamma = (self.Qsi*np.exp((self.sch-self.s)/self.lambda_s) + self.Qwi * np.exp((self.s - 2*self.L - self.sch)/self.lambda_w) + self.Qbkg)*(self.n**-2)
            self.Gamma_0 = (self.Qsi*np.exp((self.sch-self.s)/self.lambda_s) + self.Qwi * np.exp((self.s - 2*self.L - self.sch)/self.lambda_w) + self.Qbkg)*(self.n0**-2)
            Gamma_ = (self.Qsi*np.exp((self.sch-self.s)/self.lambda_s) + self.Qwi * np.exp((self.s - 2*self.L - self.sch)/self.lambda_w) + self.Qbkg)/(n_**2)

        for i, c_ in enumerate(conditions):
            if c_:
                Lambda_ = func_T_[i]/4
                dLambda_ = sym.diff(Lambda_, T_)
                self.dLambda_dT =  dLambda_.subs(T_,self.T)

        dGamma = sym.diff(Gamma_, n_)
        self.dGamma_dn = dGamma.subs(n_,self.n)
    

    def plasma_params(self):
        """Compute the plasma scales used by the stability diagnostics.

        Returns the nine legacy values, in this order:
        Emax, Emax_0, t_cool, t_thermal, lambda_F, lambda_th,
        lambda_cool, llambda_i, cs.

        Emax is max(Lambda, Gamma); Emax_0 uses the reference rates.
        t_cool (s) uses radiative cooling and t_thermal (s) uses heating.
        lambda_F is the parallel Field length (cm). The legacy names
        lambda_th and lambda_cool mean cs*t_thermal and cs*t_cool,
        respectively, with cs in cm/s. llambda_i is the dimensionless
        ion Coulomb logarithm.
        """
        if self.func == 'KI02':
            self.KI02()
        elif self.func == 'SPEX':
            self.SPEX()
        elif self.func == 'KL19':
            self.KL19()
        else:
            print ('Choose valid cooling function: KI02, SPEX, or KL19')
        rho = self.mbar*self.n # set mass density
        self.L_net = self.Lambda - self.Gamma
        self.Emax = max(self.Lambda, self.Gamma)
        self.Emax_0 = max(self.Lambda_0, self.Gamma_0)
        c_v = (self.kb/self.mbar)/(2/3) # calculate Cv
        E_th = self.T * c_v # calculate energy
        Qfactor = (self.n**2)/rho
        self.t_cool = E_th/(self.Lambda*Qfactor) #t_cool
        self.t_thermal = E_th/(self.Gamma*Qfactor) #t_thermal
        self.cs = np.sqrt(self.gamma*self.kb*self.T/self.mbar) # sound speed

        #thermal length
        self.llambda_i = Coulomb_logarithm(self.T * 8.6173e-5 * u.eV, self.n, ('H+', 'H+')) #Coulomb logarithm for ions
        k_para = self.T**(5/2) * 1.84e-5/self.llambda_i # paralell thermal conductivity
        self.lambda_F = 2*np.pi*np.sqrt(k_para * self.T/(self.Emax*self.n**2)) # Field length, parallel
        self.lambda_th = self.cs * self.t_thermal #thermal length
        self.lambda_cool = self.cs * self.t_cool #cooling length
        return (
            self.Emax, self.Emax_0, self.t_cool,
            self.t_thermal, self.lambda_F, self.lambda_th,
            self.lambda_cool, self.llambda_i, self.cs,
        )

    def getcoolheat(self):
        """Return (Lambda, Gamma, dLambda_dT, dGamma_dn, L_net).

        Use this for one state without computing conduction or mode scales.
        Each derivative is taken with respect to the named cgs input.
        """
        if self.func == 'KI02':
            self.KI02()
        elif self.func == 'SPEX':
            self.SPEX()
        elif self.func == 'KL19':
            self.KL19()
        else:
            print ('Choose valid cooling function: KI02, SPEX, or KL19')

        self.L_net = self.Lambda - self.Gamma
        return self.Lambda, self.Gamma, self.dLambda_dT, self.dGamma_dn, self.L_net

    def getlnet(self):
        """Return the signed net loss coefficient Lambda - Gamma."""
        if self.func == 'KI02':
            self.KI02()
        elif self.func == 'SPEX':
            self.SPEX()
        elif self.func == 'KL19':
            self.KL19()
        else:
            print ('Choose valid cooling function: KI02, SPEX, or KL19')
        self.L_net = self.Lambda - self.Gamma

        return self.L_net

    def getrates(self):
        """Return (Np, Nrho, Np_prime, Nrho_prime).

        Np and Nrho are isobaric and isochoric stability derivatives;
        the prime quantities are dimensionless. TC adds a wavelength-
        dependent conduction term. The legacy reference-state branch
        (global=False) still needs validation before use.
        """
        if self.func == 'KI02':
            self.KI02()
        elif self.func == 'SPEX':
            self.SPEX()
        elif self.func == 'KL19':
            self.KL19()
        else:
            print ('Choose valid cooling function: KI02, SPEX, or KL19')
        self.plasma_params()
        self.L_net = self.Lambda - self.Gamma
        Np = (self.dLambda_dT + (self.n/self.T)*self.dGamma_dn - 2*self.L_net/self.T)
        Nrho = (self.dLambda_dT - (self.L_net/self.T))

        if self.llambda_type == 'lambda_th':
            llambda = self.lambda_th*self.lambda_input
        elif self.llambda_type == 'lambda_F':
            llambda = self.lambda_F*self.lambda_input
        elif self.llambda_type == 'custom':
            llambda = self.lambda_input
        else:
            pass

        # for global values, with thermal conduction
        if (self.global_loop == True) & (self.TC == True):
            self.Nrho_prime = (self.T/self.Emax)*Nrho + (self.lambda_F/llambda)**2
            self.Np_prime =(self.T/self.Emax)*Np + (self.lambda_F/llambda)**2
            self.Nrho = Nrho + (self.Emax/self.T)*(self.lambda_F/llambda)**2
            self.Np = Np + (self.Emax/self.T)*(self.lambda_F/llambda)**2

        # for global values, without thermal conduction
        elif (self.global_loop == True) & (self.TC == False):
            self.Nrho_prime = (self.T/self.Emax)*Nrho
            self.Np_prime = (self.T/self.Emax)*Np
            self.Nrho = Nrho
            self.Np = Np

        # for local values, with thermal conduction
        elif (self.global_loop == False) & (self.TC == True):
            self.Nrho_prime = (self.T_0/self.Emax_0)*Nrho + (self.lambda_F/llambda)**2
            self.Np_prime = (self.T_0/self.Emax_0)*Np + (self.lambda_F/llambda)**2
            self.Nrho = Nrho + (self.Emax_0/self.T_0)*(self.lambda_F/llambda)**2
            self.Np = Np + (self.Emax_0/self.T_0)*(self.lambda_F/llambda)**2


        # for local values, without thermal conduction
        else:
            self.Nrho_prime = (self.T_0/self.Emax_0)*Nrho
            self.Np_prime = (self.T_0/self.Emax_0)*Np
            self.Nrho = Nrho
            self.Np = Np
        return self.Np, self.Nrho, self.Np_prime, self.Nrho_prime

    def getLambdaC(self):
        """Return the isobaric and isochoric critical cooling coefficients.

        The conduction-on expression in this method differs from returnmesh().
        Check the intended expression before comparing those two results.
        """
        if self.func == 'KI02':
            self.KI02()
        elif self.func == 'SPEX':
            self.SPEX()
        elif self.func == 'KL19':
            self.KL19()
        else:
            print ('Choose valid cooling function: KI02, SPEX, or KL19')
        self.plasma_params()
        self.L_net = self.Lambda - self.Gamma
        self.Emax = max(self.Lambda, self.Gamma)
        self.Emax_0 = max(self.Lambda_0, self.Gamma_0)

        if self.llambda_type == 'lambda_th':
            llambda = self.lambda_th*self.lambda_input
        elif self.llambda_type == 'lambda_F':
            llambda = self.lambda_F*self.lambda_input
        elif self.llambda_type == 'custom':
            llambda = self.lambda_input
        else:
            pass

        if (self.global_loop == True) & (self.TC == True):
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn + (self.Emax/self.T)*(self.lambda_F/llambda)**2)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma + (self.Emax/self.T)*(self.lambda_F/llambda)**2)

        # for global values, without thermal conduction
        elif (self.global_loop == False) & (self.TC == True):
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn + ( self.Emax_0/self.T0)*(self.lambda_F/llambda)**2)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma + (self.Emax_0/self.T0)*(self.lambda_F/llambda)**2)

        else:
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma)
        return self.isobaric_LambdaC, self.isochoric_LambdaC


    def getmodes(self):
        """Return arrays of growing real, non-growing real, and growing
        oscillatory roots, in that order.

        Each array has shape (Npts, 3). Rows correspond to the internal
        log-spaced wavelength grid; columns are solver output slots, not
        tracked physical modes. The arrays hold real parts only, and NaN
        marks slots not assigned to a category. The wavelength grid and
        imaginary parts are not returned.
        """
        if self.func == 'KI02':
            self.KI02()
        elif self.func == 'SPEX':
            self.SPEX()
        elif self.func == 'KL19':
            self.KL19()
        else:
            print ('Choose valid cooling function: KI02, SPEX, or KL19')

        self.plasma_params()
        self.getrates()
        lambda_axis = np.logspace(-3, 3, self.Npts)
        k_axis = 2*np.pi/lambda_axis

        # Np_input = (self.T0/self.Emax_0)*(self.dLambda_dT + (self.n/self.T)*self.dGamma_dn - 2*self.L_net/self.T)
        # Nrho_input = (self.T0/self.Emax_0)*(self.dLambda_dT - self.L_net/self.T)

        self.omodes = np.empty((self.Npts,3))
        self.emodes = np.empty((self.Npts,3))
        self.dmodes = np.empty((self.Npts,3))
        self.omodes.fill(np.NaN)
        self.emodes.fill(np.NaN)
        self.dmodes.fill(np.NaN)

        for i in range(0,self.Npts):
            params = {}
            params['gamma'] = 5./3.
            params['N_p'] = float(self.Np_prime)
            params['N_rho'] = float(self.Nrho_prime)
            params['k'] = k_axis[i]
            params['lambdaF'] = self.lambda_F/self.lambda_th

            DR = DRsolver.TImodes(params)
            roots,errors = DR.getRoots()
            # check
            for j, ele in enumerate(roots):
                if abs(ele.imag) < 1e-12: # select real roots
                    if ele.real > 0: # unstable
                        self.emodes[i,j] = ele.real
                    else: # damped
                        self.dmodes[i,j] = ele.real
                elif ele.real > 0: # overstable
                    self.omodes[i,j] = ele.real
                else:
                    pass

        return self.emodes, self.dmodes, self.omodes

    def returnmesh(self):
        """Return the 20 diagnostics at one point, not an entire grid.

        The mesh runner calls this once per (T, n) pair. Keep the order
        below in sync with the mesh writer: existing notebooks depend on
        its field names and positions.
        """
        if self.func == 'KI02':
            self.KI02()
        elif self.func == 'SPEX':
            self.SPEX()
        elif self.func == 'KL19':
            self.KL19()
        else:
            print ('Choose valid cooling function: KI02, SPEX, or KL19')

        # Lnet, isobaric, isochoric contours
        self.L_net = self.Lambda - self.Gamma
        self.isobaric = self.T*self.dLambda_dT + self.n*self.dGamma_dn - 2*self.L_net
        self.isochoric = self.dLambda_dT -self.L_net/self.T

        # lambda values
        self.plasma_params()
        self.kappa_iso = 0.9*self.lambda_F/(2*np.pi*self.lambda_th)

        # rates, Lambda_eff
        Np = (self.dLambda_dT + (self.n/self.T)*self.dGamma_dn - 2*self.L_net/self.T)
        Nrho = (self.dLambda_dT - self.L_net/self.T)

        if self.llambda_type == 'lambda_th':
            llambda = self.lambda_th*self.lambda_input
        elif self.llambda_type == 'lambda_F':
            llambda = self.lambda_F*self.lambda_input
        elif self.llambda_type == 'custom':
            llambda = self.lambda_input
        else:
            pass
        #llambda = np.min((0.1*self.s_max, 0.1*np.abs(self.lambda))) # denomenator in thermal conduction term, takes whichever value is smaller: loop size or thermal scale height

        # for global values, with thermal conduction
        if (self.global_loop == True) & (self.TC == True):
            self.Nrho_prime = (self.T/self.Emax)*Nrho + (self.lambda_F/llambda)**2
            self.Np_prime =(self.T/self.Emax)*Np + (self.lambda_F/llambda)**2
            self.Nrho = Nrho + (self.Emax/self.T)*(self.lambda_F/llambda)**2
            self.Np = Np + (self.Emax/self.T)*(self.lambda_F/llambda)**2
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn + self.Emax*(self.lambda_F/llambda)**2)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma + self.Emax*(self.lambda_F/llambda)**2)

        # for global values, without thermal conduction
        elif (self.global_loop == True) & (self.TC == False):
            self.Nrho_prime = (self.T/self.Emax)*Nrho
            self.Np_prime = (self.T/self.Emax)*Np
            self.Nrho = Nrho
            self.Np = Np
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma)

        # for local values, with thermal conduction
        elif (self.global_loop == False) & (self.TC == True):
            self.Nrho_prime = (self.T_0/self.Emax_0)*Nrho + (self.lambda_F/llambda)**2
            self.Np_prime = (self.T_0/self.Emax_0)*Np + (self.lambda_F/llambda)**2
            self.Nrho = Nrho + (self.Emax_0/self.T_0)*(self.lambda_F/llambda)**2
            self.Np = Np + (self.Emax_0/self.T_0)*(self.lambda_F/llambda)**2
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn + self.Emax_0*(self.lambda_F/llambda)**2)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma + self.Emax_0*(self.lambda_F/llambda)**2)

        # for local values, without thermal conduction
        else:
            self.Nrho_prime = (self.T_0/self.Emax_0)*Nrho
            self.Np_prime = (self.T_0/self.Emax_0)*Np
            self.Nrho = Nrho
            self.Np = Np
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma)
        return (
            self.Lambda, self.Gamma, self.dLambda_dT,
            self.dGamma_dn, self.L_net, self.isobaric,
            self.isochoric, self.isobaric_LambdaC, self.isochoric_LambdaC,
            self.Np, self.Nrho, self.Np_prime,
            self.Nrho_prime, self.lambda_th, self.lambda_cool,
            self.lambda_F, self.t_cool, self.t_thermal,
            self.Emax, self.Emax_0,
        )

    def returnsingle(self):
        """Return the legacy single-state tuple used by older analyses.

        For a new caller who only needs rates and derivatives, use
        getcoolheat(). This tuple is not interchangeable with returnmesh().
        """
        if self.func == 'KI02':
            self.KI02()
        elif self.func == 'SPEX':
            self.SPEX()
        elif self.func == 'KL19':
            self.KL19()
        else:
            print ('Choose valid cooling function: KI02, SPEX, or KL19')

        # Lnet, isobaric, isochoric contours
        self.L_net = self.Lambda - self.Gamma
        self.isobaric = self.T*self.dLambda_dT + self.n*self.dGamma_dn - 2*self.L_net
        self.isochoric = self.dLambda_dT -self.L_net/self.T

        # lambda values
        self.plasma_params()
        self.kappa_iso = 0.9*self.lambda_F/(2*np.pi*self.lambda_th)
        # Stability derivatives.
        Np = (self.dLambda_dT + (self.n/self.T)*self.dGamma_dn - 2*self.L_net/self.T)
        Nrho = (self.dLambda_dT - self.L_net/self.T)
        self.Emax = max(self.Lambda, self.Gamma)
        self.Emax_0 = max(self.Lambda_0, self.Gamma_0)

        if self.llambda_type == 'lambda_th':
            llambda = self.lambda_th*self.lambda_input
        elif self.llambda_type == 'lambda_F':
            llambda = self.lambda_F*self.lambda_input
        elif self.llambda_type == 'custom':
            llambda = self.lambda_input
        else:
            pass
        #llambda = np.min((0.1*self.s_max, 0.1*np.abs(self.lambda))) # denomenator in thermal conduction term, takes whichever value is smaller: loop size or thermal scale height

        # for global values, with thermal conduction
        if (self.global_loop == True) & (self.TC == True):
            self.Nrho_prime = (self.T/self.Emax)*Nrho + (self.lambda_F/llambda)**2
            self.Np_prime =(self.T/self.Emax)*Np + (self.lambda_F/llambda)**2
            self.Nrho = Nrho + (self.Emax/self.T)*(self.lambda_F/llambda)**2
            self.Np = Np + (self.Emax/self.T)*(self.lambda_F/llambda)**2
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn + self.Emax*(self.lambda_F/llambda)**2)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma + self.Emax*(self.lambda_F/llambda)**2)

        # for global values, without thermal conduction
        elif (self.global_loop == True) & (self.TC == False):
            self.Nrho_prime = (self.T/self.Emax)*Nrho
            self.Np_prime = (self.T/self.Emax)*Np
            self.Nrho = Nrho
            self.Np = Np
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma)

        # for local values, with thermal conduction
        elif (self.global_loop == False) & (self.TC == True):
            self.Nrho_prime = (self.T_0/self.Emax_0)*Nrho + (self.lambda_F/llambda)**2
            self.Np_prime = (self.T_0/self.Emax_0)*Np + (self.lambda_F/llambda)**2
            self.Nrho = Nrho + (self.Emax_0/self.T_0)*(self.lambda_F/llambda)**2
            self.Np = Np + (self.Emax_0/self.T_0)*(self.lambda_F/llambda)**2
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn + self.Emax_0*(self.lambda_F/llambda)**2)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma + self.Emax_0*(self.lambda_F/llambda)**2)

        # for local values, without thermal conduction
        else:
            self.Nrho_prime = (self.T_0/self.Emax_0)*Nrho
            self.Np_prime = (self.T_0/self.Emax_0)*Np
            self.Nrho = Nrho
            self.Np = Np
            self.isobaric_LambdaC = .5*(self.T*self.dLambda_dT + 2*self.Gamma + self.n*self.dGamma_dn)
            self.isochoric_LambdaC = (self.T*self.dLambda_dT + self.Gamma)

        # for single point (n1)
        return (
            self.Lambda, self.Gamma, self.L_net,
            self.isobaric, self.isochoric, self.isobaric_LambdaC,
            self.isochoric_LambdaC, self.Np, self.Nrho,
            self.Np_prime, self.Nrho_prime, self.lambda_th,
            self.lambda_cool, self.lambda_F, self.t_cool,
            self.t_thermal, self.kappa_iso, self.llambda_i,
        )
