"""
Plasma diagnostics for the coronal-loop analysis.

Start with `plasma_params` for a loop snapshot specified by numeric cgs
inputs. Use `MHD_parameters` when you already have unit-bearing inputs
for ions, electrons, and the magnetic field.

The functions return dictionaries. Most values are astropy quantities, but
some are plain numbers and some use the units returned by PlasmaPy or
astropy. Inspect a quantity's unit before taking its `.value`.

References
----------
Naval Research Laboratory Plasma Formulary (2013).

Author: Amanda Stricklan
Institution: Los Alamos National Laboratory
Contact: astricklan@lanl.gov
Los Alamos National Laboratory

Copyright 2024 Los Alamos National Security, LLC.
"""

import astropy.constants as const
import astropy.units as u
import numpy as np
from plasmapy.formulary import (
    Alfven_speed,
    beta,
    ClassicalTransport,
    Coulomb_logarithm,
    Debye_length,
    gyrofrequency,
    gyroradius,
    ion_sound_speed,
    Spitzer_resistivity,
)
from plasmapy.particles import particle_mass

# Mean particle mass used by the legacy loop calculation (mu = 0.6).
mbar = 0.6 * 1.67262178e-24 * u.g


def MHD_parameters(Ti, Te, B, n_i, n_e, v_flow):
    """Calculate diagnostics for a hydrogen plasma from unit-bearing inputs.

    Parameters
    ----------
    Ti, Te : astropy.units.Quantity
        Ion and electron temperatures. Pass these in kelvin: the legacy
        thermal-speed formulas convert the numeric kelvin values to eV.
    B : astropy.units.Quantity
        Magnetic field strength. Use gauss for the legacy cgs expressions.
    n_i, n_e : astropy.units.Quantity
        Ion and electron number densities. Use cm^-3 for the legacy formulas.
    v_flow : astropy.units.Quantity
        Bulk flow speed, used to calculate the Alfvén Mach number.

    Returns
    -------
    data_dict : dict
        Lengths, frequencies, speeds, dimensionless diagnostics, collision
        times, and transport quantities. The legacy key names are retained.
    """
    data_dic = {}
    # Convert temperatures to energy for the legacy formulas.
    Ti_ev = Ti.value * 8.6173e-5 * u.eV
    Te_ev = Te.value * 8.6173e-5 * u.eV
    charge = 4.8032*10**-10 *(u.cm**1.5 * u.g**.5 * u.s**-1)
    g_p = 5.6
    g_e = 2.002318

    # Electrostatic screening and gyration length scales.
    data_dic['lambda_D'] = Debye_length(Te,n_e)
    data_dic['gyroradius_i'] = gyroradius(B,'H+',T = Ti)
    data_dic['gyroradius_e'] = gyroradius(B,'e-',T = Te)

    # Gyrofrequencies for protons and electrons.
    data_dic['gyrofrequency_i'] = gyrofrequency(B,'H+')
    data_dic['gyrofrequency_e'] = gyrofrequency(B,'e-')

    # Characteristic wave speeds and particle thermal speeds.
    data_dic['Cs'] = ion_sound_speed(Te, Ti, 'H+')
    data_dic['Va'] = Alfven_speed(B,n_i,'H+')
    data_dic['v_i'] = (2*Ti_ev/particle_mass('H+'))**.5
    data_dic['v_e'] = (2*Te_ev/particle_mass('e-'))**.5

    # Dimensionless plasma diagnostics and Coulomb logarithms.
    data_dic['beta'] = beta(Ti,n_i,B)
    data_dic['Ma'] = (v_flow/data_dic['Va']).decompose()
    data_dic['llambda_i'] = Coulomb_logarithm(Ti_ev, n_i, ('H+', 'H+'))
    data_dic['llambda_e'] = Coulomb_logarithm(Te_ev, n_e, ('e-', 'e-'))
    # Preserve the legacy exponent: this is (Te**3) / 2, not Te**(3/2).
    data_dic['ND'] = (1.38 * 10**6 * ((Te**3 / 2) / n_e**0.5)).value

    # Timescales from the legacy collision expressions.
    data_dic['tau_e'] = (particle_mass('e-')/(4*np.pi*n_e*(charge)**2)).value * u.s
    # Electron-ion timescale expression from Kunz et al.
    data_dic['tau_ei'] = (((3.4*10**5)*(Te_ev**1.5))/(n_e*data_dic['llambda_e'])).value * u.s
    # Electron-electron and ion-ion expressions from the NRL formulary.
    data_dic['tau_ee'] = (
        1 / (2.91 * 10**-6 * (n_e * data_dic['llambda_e'] * Te_ev**-1.5))
    ).value * u.s
    data_dic['tau_ii'] = (
        1 / (4.80 * 10**-8 * n_i * data_dic['llambda_i'] * Ti_ev**-1.5)
    ).value * u.s

    # Legacy gyroradius estimates and collisional mean free paths.
    data_dic['rho_i'] = (data_dic['v_i']/((-(-charge*g_p)/(2*particle_mass('H+')))*B)).decompose()
    data_dic['rho_e'] = (data_dic['v_e']/((-(-charge*g_e)/(2*particle_mass('e-')))*B)).decompose()
    data_dic['llambda_mfp_i'] = (data_dic['v_i']*data_dic['tau_ii']).decompose()
    data_dic['llambda_mfp_e'] = (data_dic['v_e']*data_dic['tau_ee']).decompose()

    # Transport diagnostics; retain the existing expressions and keys.
    transport = ClassicalTransport(Te_ev, n_e, Ti_ev, n_i, 'H+')
    data_dic['resistivity'] = transport.resistivity.to(u.ohm*u.cm)
    data_dic['thermoelectric_conductivity'] = transport.thermoelectric_conductivity
    # Legacy diffusivity estimate (Spruit).
    data_dic['diffusivity'] = (const.c**2)/(4*np.pi*data_dic['thermoelectric_conductivity'])

    return data_dic


def plasma_params(n, T, Q, Lnet, B=1):
    """Calculate cooling, conduction, and length-scale diagnostics.

    Parameters
    ----------
    n : float
        Number density in cm^-3.
    T : float
        Temperature in K.
    Q : float
        Rate coefficient in erg cm^3 s^-1 used by the cooling time and
        Field-length expressions. Pass a coefficient, not a volumetric rate.
    Lnet : float
        Signed net cooling coefficient in erg cm^3 s^-1. The sign is kept
        in `L_script`; the thermal-time expression uses its magnitude.
    B : float, default 1
        Magnetic field strength in gauss.

    Returns
    -------
    data_dic : dict
        Legacy keys include `rho`, `L_script`, the cooling and thermal time
        estimates, and the Field lengths parallel and perpendicular to B.
        Check the returned units before using the time estimates.
    """
    data_dic = {}
    
    # Attach and validate cgs units with error handling
    try:
        n = u.Quantity(n, u.cm**-3, copy=False)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Parameter 'n' must be a number or convertible to cm^-3, got {type(n).__name__}") from e
    
    try:
        T = u.Quantity(T, u.K, copy=False)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Parameter 'T' must be a number or convertible to K, got {type(T).__name__}") from e
    
    try:
        Q = u.Quantity(Q, u.erg * u.cm**3 * u.s**-1, copy=False)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Parameter 'Q' must be a number or convertible to erg cm^3 s^-1, got {type(Q).__name__}") from e
    
    try:
        Lnet = u.Quantity(Lnet, u.erg * u.cm**3 * u.s**-1, copy=False)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Parameter 'Lnet' must be a number or convertible to erg cm^3 s^-1, got {type(Lnet).__name__}") from e
    
    try:
        B = u.Quantity(B, u.G, copy=False)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Parameter 'B' must be a number or convertible to gauss, got {type(B).__name__}") from e

    # Density and thermal diagnostics.
    data_dic['rho'] = mbar*n
    T_ev = T.value * 8.6173e-5 * u.eV

    data_dic['L_script'] = (n**2/data_dic['rho'])*Lnet
    data_dic['c_v'] = (const.k_B/mbar)/(2/3)
    data_dic['c_v'] = data_dic['c_v'].to(u.erg*u.g**-1*u.K**-1)
    # Legacy expression: T already carries kelvin. Check units before
    # using this energy and its derived time and length scales.
    data_dic['E_th'] = T * u.K * data_dic['c_v']
    Qfactor = (n**2)/data_dic['rho']
    data_dic['thermal_cool'] = data_dic['E_th']/(Q*Qfactor)
    data_dic['thermal_thermal'] = data_dic['E_th']/(abs(Lnet)*Qfactor)
    data_dic['cs'] = np.sqrt(const.k_B*T /mbar)
    data_dic['cs'] = data_dic['cs'].to(u.cm/u.s)

    # Parallel and perpendicular conduction diagnostics.
    data_dic['llambda_i'] = Coulomb_logarithm(T_ev, n, ('H+', 'H+'))
    k_para = T**(5/2) * 1.84e-5/data_dic['llambda_i']
    data_dic['k_para'] = k_para.value * u.erg * u.s**-1 * u.K**-1 * u.cm**-1
    k_perp = (5.4e-16 * data_dic['rho']**2)/(B**2*T*1/2)
    data_dic['k_perp'] = k_perp.value * u.erg * u.s**-1 * u.K**-1 * u.cm**-1

    # Compare conduction and sound-crossing scales.
    data_dic['lambda_F_perp'] = 2*np.pi*np.sqrt(data_dic['k_perp'] * T/(Q*n**2))
    data_dic['lambda_F_para'] = 2*np.pi*np.sqrt(data_dic['k_para'] * T/(Q*n**2))
    data_dic['lambda_th'] = data_dic['cs'] * data_dic['thermal_thermal']

    species = ("e", "p")
    data_dic['spitzer_n'] = Spitzer_resistivity(T, n, species)

    return data_dic