//========================================================================================

// General coronal loop with implicit magnetic field without a vector field

//========================================================================================



//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file field_loop.cpp
//! \brief Problem generator for advection of a field loop test.
//!
//! Can only be run in 2D or 3D.  Input parameters are:
//!  -  problem/rad   = radius of field loop
//!  -  problem/amp   = amplitude of vector potential (and therefore B)
//!  -  problem/vflow = flow velocity
//!  -  problem/drat  = density ratio in loop, to test density advection and conduction
//! The flow is automatically set to run along the diagonal.
//!
//! Various test cases are possible:
//!  - (iprob=1): field loop in x1-x2 plane (cylinder in 3D)
//!  - (iprob=2): field loop in x2-x3 plane (cylinder in 3D)
//!  - (iprob=3): field loop in x3-x1 plane (cylinder in 3D)
//!  - (iprob=4): rotated cylindrical field loop in 3D.
//!  - (iprob=5): spherical field loop in rotated plane
//!
//! REFERENCE: T. Gardiner & J.M. Stone, "An unsplit Godunov method for ideal MHD via
//! constrined transport", JCP, 205, 509 (2005)
//========================================================================================


// C headers

// C++ headers
// C++ headers
#include <algorithm>
#include <cmath>
#include <cstdio>     // fopen(), fprintf(), freopen()
#include <cstring>    // strcmp()
#include <sstream>
#include <stdexcept>
#include <string>
#include <iomanip> 


// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"
using namespace std;

// #if !MAGNETIC_FIELDS_ENABLED
// #error "This problem generator requires magnetic fields"
// #endif

//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//! \brief field loop advection problem generator for 2D/3D problems.
//========================================================================================

// constants
Real kb = 1.3807e-16;
Real mh = 1.6735575e-24;
Real mu = .6;
Real mbar = mh*mu;
Real r0 = 6.925e10;
Real Gamma = 5./3.;
Real gfac = 1./(Gamma*(Gamma-1.));
Real gm1 = 2./3.;
Real g0, L, T0;
Real threshold, kappa, kappa_iso, n_eq, T_eq, T_IC, Q0, delta_T;
bool use_implicit = false;

int RefinementCondition(MeshBlock *pmb);
Real GlobalTemp(MeshBlock *pmb, int iout);
Real Globaldens(MeshBlock *pmb, int iout);
void EnrollUserHistoryOutput(int i, HistoryOutputFunc my_func, const char *name, UserHistoryOperation op=UserHistoryOperation::sum);

void explicit_sourceterm(MeshBlock *pmb, const Real time, const Real dt,
  const AthenaArray<Real> &prim, const AthenaArray<Real> &bcc, AthenaArray<Real> &cons);
void implicit_sourceterm(MeshBlock *pmb, const Real time, const Real dt,
    const AthenaArray<Real> &prim, const AthenaArray<Real> &bcc, AthenaArray<Real> &cons);

// implementation of the brentz scheme found in numerical recipes to find the root of myHeatingFunc
Real zbrent(const Real dt, const Real rho_code, const Real T_cgs,
            const Real T_lower, const Real T_upper);

void bracketRoot(Real &a, Real &b, const Real T_cgs, const Real rho_code,
                 const Real dt);

void MySrcTerm(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
              const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
              AthenaArray<Real> &cons_scalar);

void kappaSpitzer(HydroDiffusion* pdiff, MeshBlock* pmb, const AthenaArray<double>&, const AthenaArray<double>&, int, int, int, int, int, int);


void Mesh::InitUserMeshData(ParameterInput *pin) 
{
    // pressure pgen inputs
  Q0 = pin->GetOrAddReal("problem","Q0",1e-23);
  n_eq = pin->GetOrAddReal("problem","n_eq",1e9);
  T_eq = pin->GetOrAddReal("problem","T_eq",1e6);
  T_IC = pin->GetOrAddReal("problem","T_IC",1e6);
  L = pin->GetOrAddReal("problem","L", 5e9);
  g0 = pin->GetOrAddReal("problem","g0", 27400);
  int implicit_flag = pin->GetOrAddInteger("problem", "use_implicit", 0);
  use_implicit = (implicit_flag > 0);

  EnrollUserExplicitSourceFunction(MySrcTerm);


  // conduction parameters
  kappa = pin->GetOrAddReal("problem","kappa", 0.0);
  kappa_iso = pin->GetOrAddReal("problem","kappa_iso", 0.0);
  //Tpow = pin->GetOrAddReal("problem","Tpow",0.);
  if (kappa_iso > 0.)
    EnrollConductionCoefficient(kappaSpitzer);

  if (adaptive) {
    EnrollUserRefinementCondition(RefinementCondition);
    // threshold = pin->GetReal("problem","thr");
  }
  AllocateUserHistoryOutput(2);
  EnrollUserHistoryOutput(0, GlobalTemp, "T");
  EnrollUserHistoryOutput(1, Globaldens, "n");
  return;
}

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) 
{
  // user arrays
  AllocateRealUserMeshBlockDataField(4);
  AllocateUserOutputVariables(4);

 ruser_meshblock_data[0].NewAthenaArray((ke-ks)+2*NGHOST,(je-js)+2*NGHOST,(ie-is)+2*NGHOST); // Lambda
 ruser_meshblock_data[1].NewAthenaArray((ke-ks)+2*NGHOST,(je-js)+2*NGHOST,(ie-is)+2*NGHOST); // Gamma
 ruser_meshblock_data[2].NewAthenaArray((ke-ks)+2*NGHOST,(je-js)+2*NGHOST,(ie-is)+2*NGHOST); // Lnet
 ruser_meshblock_data[3].NewAthenaArray((ke-ks)+2*NGHOST,(je-js)+2*NGHOST,(ie-is)+2*NGHOST); // rho_L
 

  return;
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) 
{
  
  //Real gm1 = peos->GetGamma() - 1.0;
  Real iso_cs =peos->GetIsoSoundSpeed();
  Real gamma = peos->GetGamma();
  int Field = pin->GetOrAddInteger("problem","Field",1);
  AthenaArray<Real> ax, ay, az;
  // nxN != ncellsN, in general. Allocate to extend through 2*ghost, regardless # dim
  int nx1 = block_size.nx1 + 2*NGHOST;
  int nx2 = block_size.nx2 + 2*NGHOST;
  int nx3 = block_size.nx3 + 2*NGHOST;
  ax.NewAthenaArray(nx3, nx2, nx1);
  ay.NewAthenaArray(nx3, nx2, nx1);
  az.NewAthenaArray(nx3, nx2, nx1);


  // Use vector potential to initialize field loop
  // the origin of the initial loop
  Real x0 = pin->GetOrAddReal("problem","x0",0.0);
  Real y0 = pin->GetOrAddReal("problem","y0",0.0);
  Real z0 = pin->GetOrAddReal("problem","z0",0.0);

  Real x1size = pmy_mesh->mesh_size.x1max - pmy_mesh->mesh_size.x1min;
  Real x2size = pmy_mesh->mesh_size.x2max - pmy_mesh->mesh_size.x2min;
  Real x3size = pmy_mesh->mesh_size.x3max - pmy_mesh->mesh_size.x3min;
  Real diag = std::sqrt(x1size*x1size + x2size*x2size + x3size*x3size);

  Real xc,yc,d,vx,p,cs0,b0,cs2,amp,coskx,sinkx;
  int Nmodes = pin->GetOrAddInteger("problem","Nmodes",1);
  Real* k_pars;
  Real* growth_rates;
  Real* amplitudes;
  Real* centers;
  Real wavelength;
  k_pars = new Real[Nmodes];
  growth_rates = new Real[Nmodes];
  amplitudes = new Real[Nmodes];
  centers = new Real[Nmodes];

  string n_string, l_string, a_string, p_string, c_string;
  for (int n=0; n< Nmodes; n++)
  {
    n_string = string("n") + to_string(n+1);
    a_string = string("a") + to_string(n+1);
    l_string = string("l") + to_string(n+1);
    c_string = string("c") + to_string(n+1);
    growth_rates[n] = pin->GetReal("problem",n_string);
    amplitudes[n] = pin->GetReal("problem",a_string);
    wavelength = pin->GetReal("problem",l_string);
    centers[n] = pin->GetOrAddReal("problem",c_string,0.5*wavelength);
    k_pars[n] = 2.*PI/wavelength;
  }
  Real n_over_k;
  Real p0 = (T_IC/T_eq)*(1/Gamma);
  
//Initialize pressure and density

  // cs2 = Gamma*p0/n_eq;
  // cs0 = sqrt(cs2);
  for (int k=ks; k<=ke; k++) {
    Real z = pcoord->x3v(k);
    for (int j=js; j<=je; j++) {
      Real y = pcoord->x2v(j);
      for (int i=is-2; i<=ie+2; i++) {
        Real x = pcoord->x1v(i);
        Real r = sqrt(SQR(z) + SQR(y));

        // start with a uniform, stationary box of gas
        d = 1.;
        vx = 0.;
        p = p0;

        // add TI modes
        // Field
        if (Field == 1){
          for (int n=0; n<Nmodes; n++)
          {
            xc = centers[n];
            coskx = cos(k_pars[n]*(x-xc));
            sinkx = sin(k_pars[n]*(x-xc));
            amp = amplitudes[n];
            n_over_k = growth_rates[n]/k_pars[n];

            // analytic TI solution
            d  += amp*coskx;
            vx -= amp*n_over_k*sinkx;
            p  -= amp*n_over_k*n_over_k*coskx;
          }
        }
        //Parker solution
        else if (Field == 0)
        {
          for (int n=0; n<Nmodes; n++)
          {
            xc = centers[n];
            coskx = cos(k_pars[n]*(x-xc));
            sinkx = sin(k_pars[n]*(x-xc));
            amp = amplitudes[n];

            d  += 0;
            vx -= 0;
            p  += d*(amp*(p0)*coskx + (p0 - 1/Gamma));
          }
        }
        

        // actual assignment of ICs
        phydro->u(IDN,k,j,i) = d;
        phydro->u(IM1,k,j,i) = d*vx;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
        

        if (NON_BAROTROPIC_EOS) {
        phydro->u(IEN,k,j,i) = p/gm1 + 0.5*(SQR(phydro->u(IM1,k,j,i)) +
          SQR(phydro->u(IM2,k,j,i)))/phydro->u(IDN,k,j,i);
        }
      }
    }
  }

  for (int k=ks; k<=ke+1; k++) {
    for (int j=js; j<=je+1; j++) {
      Real y = pcoord->x2v(j);
      Real z = pcoord->x3v(k);
      for (int i=is-2; i<=ie+2; i++) {
        Real x = pcoord->x1v(i);
        Real r = sqrt(SQR(z) + SQR(y));
        #if MAGNETIC_FIELDS_ENABLED
          pfield->b.x1f(k,j,i) = Bbk+B0*(SQR(sigma)/(SQR(sigma) + SQR(r)));
          Real Bsqd = SQR(pfield->b.x1f(k,j,i));
          phydro->u(IEN,k,j,i) += 0.5*Bsqd;
        #endif
      }
    }
  }

  
  return;
}

// refinement condition: check the maximum pressure gradient
int RefinementCondition(MeshBlock *pmb) {
  AthenaArray<Real> &w = pmb->phydro->w;
  Real maxeps = 0.0;
  if (pmb->pmy_mesh->f3) {
    for (int k=pmb->ks-1; k<=pmb->ke+1; k++) {
      for (int j=pmb->js-1; j<=pmb->je+1; j++) {
        for (int i=pmb->is-1; i<=pmb->ie+1; i++) {
          Real eps = std::sqrt(SQR(0.5*(w(IDN,k,j,i+1) - w(IDN,k,j,i-1)))
                               +SQR(0.5*(w(IDN,k,j+1,i) - w(IDN,k,j-1,i)))
                               +SQR(0.5*(w(IDN,k+1,j,i) - w(IDN,k-1,j,i))))/w(IDN,k,j,i);
          maxeps = std::max(maxeps, eps);
        }
      }
    }
  } else if (pmb->pmy_mesh->f2) {
    int k = pmb->ks;
    for (int j=pmb->js-1; j<=pmb->je+1; j++) {
      for (int i=pmb->is-1; i<=pmb->ie+1; i++) {
        Real eps = std::sqrt(SQR(0.5*(w(IDN,k,j,i+1) - w(IDN,k,j,i-1)))
                             + SQR(0.5*(w(IDN,k,j+1,i) - w(IDN,k,j-1,i))))/w(IDN,k,j,i);
        maxeps = std::max(maxeps, eps);
      }
    }
  } else  {
    int k = pmb->ks;
    int j = pmb->js;
    for (int i=pmb->is-1; i<=pmb->ie+1; i++) {
        Real Ti = T0*Gamma*w(IPR,k,j,i)/w(IDN,k,j,i); // temperature in code units
        Real Tip1 = T0*Gamma*w(IPR,k,j,i+1)/w(IDN,k,j,i+1); // temperature in code units
        Real Tim1 = T0*Gamma*w(IPR,k,j,i-1)/w(IDN,k,j,i-1); // temperature in code units
        Real dlogTp = log10(Tip1) - log10(Ti);
        Real dlogTm = log10(Ti) - log10(Tim1);
        Real eps = std::max(fabs(dlogTp),fabs(dlogTm));
      maxeps = std::max(maxeps, eps);

    }
  }

  if (maxeps > 0.1) return 1;
  if (maxeps < 0.05) return -1;
  return 0;
}
Real CoolingFunction_LambdaT(Real T) {
  if (T <= pow(10.0, 1.422)) {
    return pow(10.0, -35.314) * pow(T, 5.452);
  } else if (T <= pow(10.0, 2.806)) {
    return pow(10.0, -29.195) * pow(T, 1.150);
  } else if (T <= pow(10.0, 3.980)) {
    return pow(10.0, -26.912) * pow(T, 0.337);
  } else if (T <= pow(10.0, 4.177)) {
    return pow(10.0, -108.27) * pow(T, 20.777);
  } else if (T <= pow(10.0, 4.443)) {
    return pow(10.0, -18.971) * pow(T, -0.602);
  } else if (T <= pow(10.0, 4.832)) {
    return pow(10.0, -32.195) * pow(T, 2.374);
  } else if (T <= pow(10.0, 5.397)) {
    return pow(10.0, -21.217) * pow(T, 0.102);
  } else if (T <= pow(10.0, 5.570)) {
    return pow(10.0, -0.247) * pow(T, -3.784);
  } else if (T <= pow(10.0, 5.890)) {
    return pow(10.0, -15.415) * pow(T, -1.061);
  } else if (T <= pow(10.0, 6.323)) {
    return pow(10.0, -19.275) * pow(T, -0.406);
  } else if (T <= pow(10.0, 6.505)) {
    return pow(10.0, -9.387) * pow(T, -1.992);
  } else if (T <= pow(10.0, 6.941)) {
    return pow(10.0, -22.476) * pow(T, 0.020);
  } else if (T <= pow(10.0, 7.385)) {
    return pow(10.0, -17.437) * pow(T, -0.706);
  } else if (T <= pow(10.0, 8.160)) {
    return pow(10.0, -25.026) * pow(T, 0.321);
  } else {
    return 0.0;  // Out of tabulated range — safe fallback
  }
}


void MySrcTerm(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
              const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
              AthenaArray<Real> &cons_scalar)
{

  // 7/17/2019 changed ordering for line force and h-c
  if (use_implicit) {
    implicit_sourceterm(pmb, time, dt, prim, bcc, cons);
  } else {
    explicit_sourceterm(pmb, time, dt, prim, bcc, cons);
  }

  /* Update Momentum & Energy */
  // std::cout << "========================================" << std::endl;
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        Real rho_code = prim(IDN,k,j,i);
        Real p_code = prim(IPR,k,j,i);
        Real T = Gamma*T_eq*p_code/rho_code; //cgs
        Real n = rho_code*n_eq; //cgs

        //std::cout << "called";

     // cooling 

        
        // heating
        Real Lambda_0 = pow(10.00,-19.275) * pow(1e6,-0.406); // constant
        Real Gamma_n = (pow(1e9,2.00)/pow(n,2.00)) * Lambda_0; // density dependant
        Real Lambda_T = CoolingFunction_LambdaT(T);
        
        
        // update total energy -> rho*mathcalL = n^2*L_net
        //cons(IEN,k,j,i) -= dt*pmb->ruser_meshblock_data[3](j,i);

      }
    }
  }

}



void explicit_sourceterm(MeshBlock *pmb, const Real time, const Real dt,
  const AthenaArray<Real> &prim, const AthenaArray<Real> &bcc, AthenaArray<Real> &cons)
{
  std::cout << std::setprecision(7)
   << "NUMERIC METHOD -----> EXPLICIT"
   << std::endl;
for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        
        // get pressure and density in code units
        Real rho_code = prim(IDN,k,j,i);
        Real p_code = prim(IPR,k,j,i);

       // switching from code units to cgs units
        Real T = Gamma*T_eq*p_code/rho_code; //cgs
        Real n = rho_code*n_eq; //cgs

        //std::cout << "called";

     // cooling 

        
        // heating
        Real Lambda_0 = pow(10.00,-19.275) * pow(1e6,-0.406); // constant
        Real Gamma_n = (pow(1e9,2.00)/pow(n,2.00)) * Lambda_0; // density dependant
        Real Lambda_T = CoolingFunction_LambdaT(T);
        

        // evaluate net H/C rate
        Real L_net = Lambda_T - Gamma_n;
 
        Real hc_norm = abs(1/Q0) * gfac * (1/pow(n_eq,2.00));

        Real rho_L = n*n*L_net*hc_norm;

        cons(IEN,k,j,i) += dt * (-rho_L); // update energy equation
        // std::cout << std::setprecision(7)
        //     << "T = " << T
        //     << "   Lambda_T = " <<  CoolingFunction_LambdaT(T)
        //     << std::endl;

        // store net H/C rate in Athena Array
        pmb->ruser_meshblock_data[0](k,j,i) = Lambda_T;
        pmb->ruser_meshblock_data[1](k,j,i) = Gamma_n;
        pmb->ruser_meshblock_data[2](k,j,i) = L_net;
        pmb->ruser_meshblock_data[3](k,j,i) = rho_L;
         }
      }
    }
  return;
}

void implicit_sourceterm(MeshBlock *pmb, const Real time, const Real dt,
                const AthenaArray<Real> &prim, const AthenaArray<Real> &bcc, AthenaArray<Real> &cons)
{
  std::cout << std::setprecision(7)
   << "NUMERIC METHOD -----> IMPLICIT"
   << std::endl;
  /* Update Momentum & Energy */
  int debug = 0;
  Real T_new;
  // cout << "[implicit_sourceterm]: T_r = " << T_r << ", f_h = " << f_h << ", T_C = " << T_C << ", T_Ceff = " << T_Ceff << endl;

  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
#pragma omp simd
      for (int i=pmb->is; i<=pmb->ie; ++i) {
        // Hydro Variables
        Real net_rho_L;
        Real rho = cons(IDN,k,j,i);
        Real rho_cgs = n_eq*rho;
        Real e_kin = 0.5*(SQR(cons(IM1,k,j,i)) + SQR(cons(IM2,k,j,i)) + SQR(cons(IM3,k,j,i)))/cons(IDN,k,j,i);
        Real e_gas = cons(IEN,k,j,i) - e_kin;
        Real P = e_gas*gm1;
        Real T_cgs = T_eq*Gamma*P/rho;

        Real Lambda_0 = pow(10.00,-19.275) * pow(1e6,-0.406); // constant
        Real Gamma_n = (pow(1e9,2.00)/pow(rho_cgs,2.00)) * Lambda_0; // density dependant
        Real Lambda_T = CoolingFunction_LambdaT(T_cgs);
        

        // evaluate net H/C rate
        Real L_net = Lambda_T - Gamma_n;


        // Real T_lower, T_upper, ratio=0.15;

        // T_lower  = (1. - ratio)*T_cgs;
        // T_upper  = (1. + ratio)*T_cgs;

        Real logT = log10(T_cgs);
        Real delta = (L_net > 0) ? 0.3 : 0.1;

        Real logT_lower = logT - delta;
        Real logT_upper = logT + delta;

        Real T_lower = pow(10.0, logT_lower);
        Real T_upper = pow(10.0, logT_upper);

        bracketRoot(T_lower,T_upper,T_cgs,rho_cgs,dt);

        T_new = zbrent(dt,rho_cgs,T_cgs,T_lower,T_upper);


        Lambda_T = CoolingFunction_LambdaT(T_new);

        // evaluate net H/C rate
        L_net = Lambda_T - Gamma_n;
 
        Real hc_norm = abs(1/Q0) * gfac * (1/pow(n_eq,2.00));

        Real rho_L = rho_cgs*rho_cgs*L_net*hc_norm;

        Real delta_e = -dt * rho_L;  // this should be negative for cooling

        std::cout << std::setprecision(7)
          << "T_old = " << T_cgs
          << "    T_new = " << T_new
          << "    Lnet = " << L_net
          << "    delta_e = " << delta_e
          << std::endl;
        cons(IEN,k,j,i) += delta_e;

        // std::cout << std::setprecision(7)
        //     << "T = " << T_new
        //     << "   Lnet= " <<  L_net
        //     << std::endl;

        
        pmb->ruser_meshblock_data[0](k,j,i) = Lambda_T;
        pmb->ruser_meshblock_data[1](k,j,i) = Gamma_n;
        pmb->ruser_meshblock_data[2](k,j,i) = L_net;
        pmb->ruser_meshblock_data[3](k,j,i) = rho_L;

        // if (i==pmb->is) {
        //   cout << "rho = " << rho << ", T = " << T_cgs << ", T_new = " << T_new << ", T_Ceff = " << T_Ceff
        //        << ", C = " << proga_c(n_cgs,T_new) << ", H = " << proga_h(n_cgs,T_new,T_Ceff)
        //        << ", HC = " << L_net << ", rho_L = " << rho_L << endl;
        // }

      }
    }
  }


}

//////////////////////////////////////////////////////////////////////
// zbrent root finder from numerical recipes, used in the heating
// and cooling subroutine when determining temperature.  Orignally
// implemented by S. Dyda 2016, updated by R. Dannen 2019.  Some
// comments are simply commenting the C code from Numerical recipes
// and replacing it with the C++ equivalant.
//////////////////////////////////////////////////////////////////////
Real zbrent(const Real dt, const Real rho, const Real T,
            const Real T_lower, const Real T_upper) {

  const int ITMAX = 1000;       // Max number of iterations to find roots
  const Real  EPS = 1e-15;      // Small number for convergence detections
  const Real  TOL = 1e-2; //T*1e-4;         // Tolerance of temperature root finder

  // Real Teq = eqc1.getEqTemperature(log10(xi));
  Real a=T_lower, b=T_upper, c=T_upper;
  Real d, e, min1, min2;

  Real Lambda_0 = pow(10.00,-19.275) * pow(1e6,-0.406); // constant
  Real Gamma_n = (pow(1e9,2.00)/pow(rho,2.00)) * Lambda_0; // density dependant

  Real L_net_a = CoolingFunction_LambdaT(T_lower) - Gamma_n;
  Real L_net_b = CoolingFunction_LambdaT(T_upper) - Gamma_n;


  //   Real edota = -rho*proga_hc(rho,T_lower,T_C,xi)*dt;
  Real edota = -rho * rho * L_net_a * dt;
  Real edotb = -rho * rho * L_net_b * dt;

  // now chack the change in energy
  Real fa = a - T - gm1*edota / rho * mbar / kb;
  Real fb = b - T - gm1*edotb / rho * mbar / kb;

  Real fc,p,q,r,s,tol1,xm;

  if ((fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0)){
    std::cout <<"ERROR in zbrent: root must be bracketed." << std::endl;
    // printf("%e\t %e\t %e\t %e\t %e\n",a,b,fa,fb);
    // printf("%e\t %e\t %e\n",fa,a,T);
    // printf("%e\t %e\t %e\n",fb,b,T);
    return 0.; //exit
  }


  fc = fb;
  for (int iter=1; iter<=ITMAX; ++iter) {
    // printf("%i  %e\t %e\t %e\t %e\t %e\t %e\t %e\t %e\n",iter,a,b,c,fa,fb,fc,a-b,xi);
    if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) {
      c  = a;
      fc = fa;
      e  = d = b-a;
    }
    if (abs(fc) < abs(fb)) {
      a  = b;
      b  = c;
      c  = a;
      fa = fb;
      fb = fc;
      fc = fa;
    }
    tol1 = 2.0*EPS*abs(b) + 0.5*TOL;
    xm   = 0.5*(c-b);

    if (abs(xm) <= tol1 || fb == 0.0)
      return b;

    if (abs(e) >= tol1 && abs(fa) > abs(fb)) {
      s = fb/fa;
      if (a == c) {
          p = 2.0*xm*s;
          q = 1.0-s;
      }
      else {
          q = fa/fc;
          r = fb/fc;
          p = s*(2.0*xm*q*(q-r)-(b-a)*(r-1.0));
          q = (q-1.0)*(r-1.0)*(s-1.0);
      }
      if (p > 0.0) {
        q = -q;
      }

      p    = abs(p);
      min1 = 3.0*xm*q - abs(tol1*q);
      min2 = abs(e*q);
      if (2.0*p < (min1 < min2 ? min1 : min2)) { //this is bad readability
        e = d;
        d = p/q;
      } else {
        d = xm;
        e = d;
      }
    } else {
      d = xm;
      e = d;
    }
    a  = b;
    fa = fb;
    if (abs(d) > tol1){
      b += d;
    } else {
      b += copysign(tol1,xm);
    }
  L_net_b = CoolingFunction_LambdaT(b) - Gamma_n;
  edotb = -rho*rho*L_net_b*dt;  
  fb    = b - T - gm1 * edotb / rho * mbar / kb;
  }
#ifdef DEBUG
    printf("Maximum number of iterations exceeded in zbrent\n");
#endif
  return 0.;


}

//////////////////////////////////////////////////////////////
// Function that ensures that the lower and upper limits of
// our bracket contains a root.
void bracketRoot(Real &a, Real &b,const Real T,const Real rho,
                 const Real dt) {

  bool  bracketed = false;
  int          ii = 0;
  const int ITMAX = 1000;
  Real Lambda_0 = pow(10.00,-19.275) * pow(1e6,-0.406); // constant
  Real Gamma_n = (pow(1e9,2.00)/pow(rho,2.00)) * Lambda_0; // density dependant

  Real L_net_a = CoolingFunction_LambdaT(a) - Gamma_n;
  Real L_net_b = CoolingFunction_LambdaT(b) - Gamma_n;


  //   Real edota = -rho*proga_hc(rho,T_lower,T_C,xi)*dt;
  Real edota = -rho*rho*L_net_a*dt;
  Real edotb = -rho*rho*L_net_b*dt;

  // now chack the change in energy
  Real fa = a - T - gm1*edota / rho * mbar / kb;
  Real fb = b - T - gm1*edotb / rho * mbar / kb;

  while(!bracketed && ii < ITMAX){
    // if (debug==1)
    //   printf("%e\t %e\t %e\t %e\t %e\t %e\n",a,b,fa,fb,T,xi);
    if (fa*fb < 0.){
      bracketed = true;
      return;
    }
    else if (fa < 0. && fb < 0.){
      a  = b;
      fa = fb;
      b  = a*1.02;
      L_net_b = CoolingFunction_LambdaT(b) - Gamma_n;
      edotb = -rho*rho*L_net_b*dt;
      fb    = b - T - gm1*edotb / rho * mbar / kb;
    }
    else {
      b  = a;
      fb = fa;
      a  = b*0.98;
      L_net_a = CoolingFunction_LambdaT(a) - Gamma_n;
      edota = -rho*rho*L_net_a*dt;
      fa    = a - T - gm1*edota / rho * mbar / kb;
    }
    ++ii;
  }
  // if we fail return a bracket around the current temperature
#ifdef DEBUG
  if (!bracketed){
    // b = 0.;
    printf("ERROR::bracketRoot: ROOT NOT BRACKETED\n");
  }
#endif
}



void MeshBlock::UserWorkBeforeOutput(ParameterInput *pin)
{
  for(int k=ks; k<=ke; k++) {
    for(int j=js; j<=je; j++) {
      for(int i=is-2; i<=ie+2; i++) {
        user_out_var(0,k,j,i) = ruser_meshblock_data[0](k,j,i);
        user_out_var(1,k,j,i) = ruser_meshblock_data[1](k,j,i);
        user_out_var(2,k,j,i) = ruser_meshblock_data[2](k,j,i);

      }
    }
  }
}


void kappaSpitzer(HydroDiffusion* pdiff, MeshBlock* pmb, const AthenaArray<Real> &prim, const AthenaArray<Real> &bc, int is, int ie, int js, int je, int ks, int ke)
{
  Real alpha;  // diffusivity corresponding to Spitzer conductivity
  Real T;      // Temperature in code units
  Real n_cgs;

  for (int k=pmb->ks; k<=pmb->ke; ++k)
    for (int j=pmb->js; j<=pmb->je; ++j)
      for (int i=pmb->is; i<=pmb->ie; ++i)
      {

        T = T_eq*Gamma*prim(IEN,k,j,i)/prim(IDN,k,j,i);
        n_cgs = prim(IDN,k,j,i)*n_eq;

        Real Lambda_T;
        if (T>pow(10.00,1.00) && T<=pow(10.00,1.422)) {
           Lambda_T= pow(10.00,-35.314) * pow(T,5.452);
        }
        else if (T>pow(10.00,1.422) && T<=pow(10.00,2.806)) {
           Lambda_T= pow(10.00,-29.195) * pow(T,1.150);
        }
        else if (T>pow(10.00,2.806) && T<=pow(10.00,3.980)) {
           Lambda_T= pow(10.00,-26.912) * pow(T,0.337);
        }
        else if (T>pow(10.00,3.980) && T<=pow(10.00,4.177)) {
           Lambda_T= pow(10.00,-108.27) * pow(T,20.777);
        }
        else if (T>pow(10.00,4.177) && T<=pow(10.00,4.443)) {
           Lambda_T= pow(10.00,-18.971) * pow(T,-0.602);
        }
        else if (T>pow(10.00,4.443) && T<=pow(10.00,4.832)) {
           Lambda_T= pow(10.00,-32.195) * pow(T,2.374);
        }
        else if (T>pow(10.00,4.832) && T<=pow(10.00,5.397)) {
           Lambda_T= pow(10.00,-21.217) * pow(T,0.102);
        }
        else if (T>pow(10.00,5.397) && T<=pow(10.00,5.570)) {
           Lambda_T= pow(10.00,-0.247) * pow(T,-3.784);
        }
        else if (T>pow(10.00,5.570) && T<=pow(10.00,5.890)) {
           Lambda_T= pow(10.00,-15.415) * pow(T,-1.061);
        }
        else if (T>pow(10.00,5.890) && T<=pow(10.00,6.323)) {
           Lambda_T= pow(10.00,-19.275) * pow(T,-0.406);
        }
        else if (T>pow(10.00,6.323) && T<=pow(10.00,6.505)) {
           Lambda_T= pow(10.00,-9.387) * pow(T,-1.992);
        }
        else if (T>pow(10.00,6.505) && T<=pow(10.00,6.941)) {
           Lambda_T= pow(10.00,-22.476) * pow(T,0.020);
        }
        else if (T>pow(10.00,6.941) && T<=pow(10.00,7.385)) {
           Lambda_T= pow(10.00,-17.437) * pow(T,-0.706);
        }
        else if (T>pow(10.00,7.385) && T<=pow(10.00,8.160)) {
           Lambda_T= pow(10.00,-25.026) * pow(T,0.321);}


          Real lambdath = pow((kb*T/mbar), 3/2) * 1/(Gamma - 1);
          Real kappa_fac = (1/(Gamma-1))*(1/(2*PI*lambdath))*(1/(2*PI*lambdath));
          Real kappa_spitz = 1.84e-5*pow(T,5/2)/20;
          Real lambdaF = 2*PI*sqrt(kappa_spitz*T/(n_cgs*n_cgs * Lambda_T));
          Real kappa_code = kappa_fac*(lambdaF)*(lambdaF);
          
          alpha = kappa_code*kappa_iso*pow(T,-2.5)/prim(IDN,k,j,i);
          pdiff->kappa(0,k,j,i) = alpha; // the 0 specifies isotropic conduction
      // //std::cout << T << std::endl;
    }
}

Real GlobalTemp(MeshBlock *pmb, int iout)
{
  Real T_glob;
  int is=pmb->is, ie=pmb->ie, js=pmb->js, je=pmb->je, ks=pmb->ks, ke=pmb->ke;

  for (int k=pmb->ks; k<=pmb->ke; ++k) { 
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {

        Real rho_code = pmb->phydro->w(IDN,k,j,i);
        Real p_code = pmb->phydro->w(IPR,k,j,i);
        //std::cout << p_code << std::endl;
        T_glob = Gamma*T_eq*p_code/rho_code; 
        //T_glob = T_eq;
      }
    }
  }

  return T_glob;
}
Real Globaldens(MeshBlock *pmb, int iout)
{
  Real n_glob;
  int is=pmb->is, ie=pmb->ie, js=pmb->js, je=pmb->je, ks=pmb->ks, ke=pmb->ke;

  for (int k=pmb->ks; k<=pmb->ke; ++k) { 
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {

        Real rho_code = pmb->phydro->w(IDN,k,j,i);
        n_glob = rho_code*n_eq;
        //T_glob = T_eq;
      }
    }
  }

  return n_glob;
}

