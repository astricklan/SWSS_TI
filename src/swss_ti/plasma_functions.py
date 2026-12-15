"""
Calculates plasma parameters for a given set of inputs.  All quantities are returned in cgs units.  Equations taken from the Naval Research Laboratory Plasma Formulary, 2013 edition, 
and from Kunz et al. 2012, "Thermal Instability and the Feedback Regulation of Hot Halos in Clusters, Groups, and Galaxies", MNRAS, 427, 1339.

Author: Amanda Stricklan
Institution: Los Alamos National Laboratory
Contact: astricklan@lanl.gov
Los Alamos National Laboratory

Copyright 2024 Los Alamos National Security, LLC.

"""



import numpy as np
import astropy.units as u
import astropy.constants as const
from scipy.constants import e
from plasmapy.formulary import Coulomb_logarithm, beta, mass_density, ion_sound_speed, Alfven_speed, gyroradius, Debye_length, gyrofrequency, collision_frequency, ClassicalTransport, Spitzer_resistivity
from plasmapy.particles import charge_number, particle_mass
mbar = .6*1.67262178e-24 * u.g


def MHD_parameters(Q, Ti, Te, B, n_i, n_e, v_flow):
    d = dict()
    # conversions and contants
    Ti_ev = Ti.value * 8.6173e-5 * u.eV
    Te_ev = Te.value * 8.6173e-5 * u.eV
    charge = 4.8032*10**-10 *(u.cm**1.5 * u.g**.5 * u.s**-1)
    g_p = 5.6
    g_e = 2.002318

    # length
    d['lambda_D'] = Debye_length(Te,n_e) #Debye length
    d['gyroradius_i'] = gyroradius(B,'H+',T = Ti) #gyroradius of ions
    d['gyroradius_e'] = gyroradius(B,'e-',T = Te) #gyroradius of electrons
    
    # frequency
    d['gyrofrequency_i'] = gyrofrequency(B,'H+') #gyrofrequency of ions
    d['gyrofrequency_e'] = gyrofrequency(B,'e-') #gyrofrequency of electrons
    
    # velocity
    d['Cs'] = ion_sound_speed(Te, Ti, 'H+') # sound speed in plasma
    d['Va'] = Alfven_speed(B,n_i,'H+') #Alfven speed of ions
    d['v_i'] = (2*Ti_ev/particle_mass('H+'))**.5 #thermal speed of ions
    d['v_e'] = (2*Te_ev/particle_mass('e-'))**.5 #thermal speed of electrons
    
    # dimensionless
    d['beta'] = beta(Ti,n_i,B) #plasma beta
    d['Ma'] = (v_flow/d['Va']).decompose() #Alfven Mach number
    d['llambda_i'] = Coulomb_logarithm(Ti_ev, n_i, ('H+', 'H+')) #Coulomb logarithm for ions
    d['llambda_e'] = Coulomb_logarithm(Te_ev, n_e, ('e-', 'e-')) #Coulomb logarithm for electrons
    d['ND'] = (1.38*10**6*((Te**3/2)/(n_e**.5))).value #number of particles in a Debye sphere
    
    #time
    d['tau_e'] = (particle_mass('e-')/(4*np.pi*n_e*(charge)**2)).value * u.s
    d['tau_ei'] = (((3.4*10**5)*(Te_ev**1.5))/(n_e*d['llambda_e'])).value * u.s #Kunz, collision rate of protons and electrons
    d['tau_ee'] = (1/(2.91*10**-6*(n_e*d['llambda_e']*(Te_ev**-1.5)))).value * u.s #NRL, collision rate of electrons
    d['tau_ii'] = (1/(4.80*10**-8*n_i*d['llambda_i']*(Ti_ev**-1.5))).value * u.s #NRL, collision rate of ions
    
    # Radius and mean free path
    d['rho_i'] = (d['v_i']/((-(-charge*g_p)/(2*particle_mass('H+')))*B)).decompose() #Larmor radius of ions
    d['rho_e'] = (d['v_e']/((-(-charge*g_e)/(2*particle_mass('e-')))*B)).decompose() #Larmor radius of electrons
    d['llambda_mfp_i'] = (d['v_i']*d['tau_ii']).decompose() #mean free path of ions
    d['llambda_mfp_e'] = (d['v_e']*d['tau_ee']).decompose() #mean free path of electrons
    
    #resistivity and conductivity
    t = ClassicalTransport(Te_ev, n_e, Ti_ev, n_i, 'H+') #call plasmapy 
    d['resistivity'] = t.resistivity.to(u.ohm*u.cm) #plasmapy resistivity 
    d['thermoelectric_conductivity'] = t.thermoelectric_conductivity #plasmapy conductivity
    d['diffusivity'] = (const.c**2)/(4*np.pi*d['thermoelectric_conductivity']) #Spruit magnetic diffusivity
    
    
    # d['Spitzer_transverse'] = ((1.03*10**-2)*d['llambda_e']*(Te_ev**-1.5)).value * (u.ohm*u.cm) #NRL Spitzer perpendicular resistivity 
    # d['Spitzer_parallel'] = d['Spitzer_transverse']*.5
    # d['Spitzer_conductivity_trans'] = 1/d['Spitzer_transverse']
    # d['Spitzer_conductivity_para'] = 1/d['Spitzer_parallel']

   
    
    return d

def plasma_params(n, T, Q, Lnet, B = 1):
    d = dict()
    n = n * u.cm**-3
    Q = Q * u.erg * u.cm**3 * u.s**-1
    T = T * u.K
    Lnet = Lnet * u.erg * u.cm**3 * u.s**-1
    B = B * u.G
    #coolong/heating
    
    d['rho'] = mbar*n
    T_ev = T.value * 8.6173e-5 * u.eV

    d['L_script'] = (n**2/d['rho'])*Lnet
    d['c_v'] = (const.k_B/mbar)/(2/3)
    d['c_v'] = d['c_v'].to(u.erg*u.g**-1*u.K**-1)
    d['E_th'] = T*u.K * (d['c_v'])
    # #d['thermal_time'] = d['E_th']/((n**2/rho)*Q)  #thermal time
    Qfactor = (n**2)/d['rho']
    d['thermal_cool'] = d['E_th']/(Q*Qfactor) #t_cool
    d['thermal_thermal'] = d['E_th']/(abs(Lnet)*Qfactor) #t_thermal
    d['cs'] = np.sqrt(const.k_B*T /mbar) # sound speed
    d['cs'] = d['cs'].to(u.cm/u.s)
     #thermal length

    d['llambda_i'] = Coulomb_logarithm(T_ev, n, ('H+', 'H+')) #Coulomb logarithm for ions
    k_para = T**(5/2) * 1.84e-5/d['llambda_i'] # paralell thermal conductivity
    d['k_para'] = k_para.value * u.erg * u.s**-1 * u.K**-1 * u.cm**-1
    k_perp = (5.4e-16 * d['rho']**2)/(B**2*T*1/2)
    d['k_perp'] = k_perp.value * u.erg * u.s**-1 * u.K**-1 * u.cm**-1
    
    d['lambda_F_perp'] = 2*np.pi*np.sqrt(d['k_perp'] * T/(Q*n**2)) # Field length
    d['lambda_F_para'] = 2*np.pi*np.sqrt(d['k_para'] * T/(Q*n**2)) # Field length
    d['lambda_th'] = d['cs'] * d['thermal_thermal'] #thermal length

    species = ("e", "p")
    d['spitzer_n'] = Spitzer_resistivity(T, n, species) # Spitzer resitivity


    return d
