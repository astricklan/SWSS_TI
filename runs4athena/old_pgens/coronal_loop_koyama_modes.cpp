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
Real threshold, kappa, kappa_iso, n_eq, T_eq, T_IC, delta_T;

int RefinementCondition(MeshBlock *pmb);
Real GlobalTemp(MeshBlock *pmb, int iout);
Real Globaldens(MeshBlock *pmb, int iout);
void EnrollUserHistoryOutput(int i, HistoryOutputFunc my_func, const char *name, UserHistoryOperation op=UserHistoryOperation::sum);


void MySrcTerm(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
              const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
              AthenaArray<Real> &cons_scalar);

void kappaSpitzer(HydroDiffusion* pdiff, MeshBlock* pmb, const AthenaArray<double>&, const AthenaArray<double>&, int, int, int, int, int, int);


void Mesh::InitUserMeshData(ParameterInput *pin) 
{
    // pressure pgen inputs
  n_eq = pin->GetOrAddReal("problem","n_eq",1e9);
  T_eq = pin->GetOrAddReal("problem","T_eq",1e6);
  T_IC = pin->GetOrAddReal("problem","T_IC",1e6);
  L = pin->GetOrAddReal("problem","L", 5e9);
  g0 = pin->GetOrAddReal("problem","g0", 27400);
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
  AllocateRealUserMeshBlockDataField(3);
  AllocateUserOutputVariables(3);

 ruser_meshblock_data[0].NewAthenaArray((ke-ks)+2*NGHOST,(je-js)+2*NGHOST,(ie-is)+2*NGHOST);
 ruser_meshblock_data[1].NewAthenaArray((ke-ks)+2*NGHOST,(je-js)+2*NGHOST,(ie-is)+2*NGHOST);
 ruser_meshblock_data[2].NewAthenaArray((ke-ks)+2*NGHOST,(je-js)+2*NGHOST,(ie-is)+2*NGHOST);
 

  return;
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) 
{
  
  //Real gm1 = peos->GetGamma() - 1.0;
  Real iso_cs =peos->GetIsoSoundSpeed();
  Real gamma = peos->GetGamma();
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


void MySrcTerm(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
              const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
              AthenaArray<Real> &cons_scalar) {
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {

        Real x = pmb->pcoord->x1v(i);
        Real rho_code = prim(IDN,k,j,i);
        Real p_code = prim(IPR,k,j,i);
  

       // switching from code units to cgs units

        // Real rho_fac = n_eq*mbar;
        // Real rho_cgs = rho_code*rho_fac;
        Real T = Gamma*T_eq*p_code/rho_code; //cgs
        Real n = rho_code*n_eq; //cgs

        //std::cout << "called";

     // cooling 
        Real A_h = 2e-26; // constant
        Real H = A_h/n; // density dependant

        Real Q = ((1e7*exp(-118400/(T+1000))) + .014*sqrt(T)*exp(-92/T)) * A_h;
        Real Q0 = ((1e7*exp(-118400/(T_eq+1000))) + .014*sqrt(T0)*exp(-92/T_eq)) * A_h;
        
        // heating
        
          
        // evaluate net H/C rate
        Real L_net = Q - H;
        Real hc_norm = (1/Q0) * gfac * (1/powf(n_eq,2.00));

        // update total energy -> rho*mathcalL = n^2*L_net
        cons(IEN,k,j,i) -= dt*n*n*L_net*hc_norm;

  //       // store net H/C rate in Athena Array
        pmb->ruser_meshblock_data[0](k,j,i) = T;
        pmb->ruser_meshblock_data[1](k,j,i) = L_net;
        pmb->ruser_meshblock_data[2](k,j,i) = n;
         }
      }
    }
  return;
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

  for (int k=pmb->ks; k<=pmb->ke; ++k)
  for (int j=pmb->js; j<=pmb->je; ++j)
    for (int i=pmb->is; i<=pmb->ie; ++i)
    {
      T = Gamma*prim(IEN,k,j,i)/prim(IDN,k,j,i);
      alpha = kappa_iso*pow(T,-2.5)/prim(IDN,k,j,i);
      pdiff->kappa(0,k,j,i) = alpha; // the 0 specifies isotropic conduction
      //std::cout << T << std::endl;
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

