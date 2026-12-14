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
#include <cmath>      // sqrt()
#include <iostream>   // endl
#include <sstream>    // stringstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()
#include <iomanip>      // std::setprecision
#include <time.h>     //time of script run
#include <stdio.h>


// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../orbital_advection/orbital_advection.hpp"
#include "../parameter_input.hpp"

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
Real mbar = 1.673e-24;
Real g0 = 27400;
Real L = 5e9;
Real R = L/PI;
Real mu = 1.27;
Real P0 = 0.0807;
Real Tcr = 1e4;
Real Tco = 8e5;
Real gm1 = 2./3.;
Real r0 = 6.925e10;
Real sigma = 2.5e7;
Real Bbk = 15;
Real B0 = 300;
Real Pb_inner = (1/49612.5);
Real cutoff = 1.875e9;
Real gamma = 1.66666667;


void MySrcTerm(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
              const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
              AthenaArray<Real> &cons_scalar);
              
// void HeatingCoolingSrcTerm(MeshBlock *pmb, const Real time, const Real dt,
//                           const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
//                           const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
//                           AthenaArray<Real> &cons_scalar);

void Mesh::InitUserMeshData(ParameterInput *pin) 
{
  EnrollUserExplicitSourceFunction(MySrcTerm);
  //EnrollUserExplicitSourceFunction(HeatingCoolingSrcTerm);
  return;
}

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) 
{
  // user arrays
  AllocateRealUserMeshBlockDataField(2);
  AllocateUserOutputVariables(2); 

 ruser_meshblock_data[0].NewAthenaArray((ke-ks)+2*NGHOST,(je-js)+2*NGHOST,(ie-is)+2*NGHOST);
 ruser_meshblock_data[1].NewAthenaArray((ke-ks)+2*NGHOST,(je-js)+2*NGHOST,(ie-is)+2*NGHOST);

  return;
}

void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  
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

  // Read initial conditions, diffusion coefficients (if needed)
  // length units
  //Real sigma = pin->GetOrAddReal("problem","sigma", 2.5e7);
  
  // temperature units
  //Real Tcr = pin->GetOrAddReal("problem","Tcr",1e4);
  //Real Tco = pin->GetOrAddReal("problem","Tco",8e5);
  
  // magnetic field units
  //Real Bbk = pin->GetOrAddReal("problem","Bbk",15);
  //Real B0 = pin->GetOrAddReal("problem","B0",300);

  // misc
  //Real E0 = pin->GetOrAddReal("problem","E0",4.3e-5);
  //int iprob = pin->GetInteger("problem","iprob");
  //Real Lpow = pow(L,5/6);
  //Real P0_pow = (E0*Lpow)/9.8e4;
  

  //Rmax = pin->GetOrAddReal("problem","Rmax",rad);
  //vmax = pin->GetOrAddReal("problem","vmax",cs0*0.02);

  // Use vector potential to initialize field loop
  // the origin of the initial loop
  Real x0 = pin->GetOrAddReal("problem","x0",0.0);
  Real y0 = pin->GetOrAddReal("problem","y0",0.0);
  Real z0 = pin->GetOrAddReal("problem","z0",0.0);

Real x1size = pmy_mesh->mesh_size.x1max - pmy_mesh->mesh_size.x1min;
Real x2size = pmy_mesh->mesh_size.x2max - pmy_mesh->mesh_size.x2min;
Real x3size = pmy_mesh->mesh_size.x3max - pmy_mesh->mesh_size.x3min;
Real diag = std::sqrt(x1size*x1size + x2size*x2size + x3size*x3size);
//Initialize pressure and density
  for (int k=ks; k<=ke; k++) {
    Real z = pcoord->x3v(k);
    for (int j=js; j<=je; j++) {
      Real y = pcoord->x2v(j);
      for (int i=is-2; i<=ie+2; i++) {
        Real x = pcoord->x1v(i);
        Real r = sqrt(SQR(z) + SQR(y));

        if (abs(x) >= cutoff){
          Real C = (mh*mu*g0)/(kb*Tcr);
          //Real Pb = Pb_inner*0.5*SQR(Bbk+B0*(SQR(sigma)/(SQR(sigma) + SQR(r))));
          Real P = P0*exp(-C*R*cos(PI*x/L));//Pb;
          //Real P = P0*exp(C*(abs(x)-(L/2)));
        
          phydro->u(IDN,k,j,i) = (P*mh*mu)/(kb*Tcr); 
          phydro->u(IM1,k,j,i) = 0.;
          phydro->u(IM2,k,j,i) = 0.;
          phydro->u(IM3,k,j,i) = 0.;
          phydro->u(IVX,k,j,i) = 0.;
          phydro->u(IVY,k,j,i) = 0.;
          phydro->u(IVZ,k,j,i) = 0.;
            
          Real e_kin = (0.5)*(SQR(phydro->u(IM1,k,j,i)) + SQR(phydro->u(IM2,k,j,i))
                + SQR(phydro->u(IM3,k,j,i)))/phydro->u(IDN,k,j,i);

          phydro->u(IEN,k,j,i) = P/gm1 + e_kin;
        }
        else if (abs(x) < cutoff){
          Real C = (mh*mu*g0)/(kb*Tco);
          //Real Pb = Pb_inner*0.5*SQR(Bbk+B0*(SQR(sigma)/(SQR(sigma) + SQR(r))));
          Real P = P0*exp(-C*R*cos(PI*x/L));//Pb;

          phydro->u(IDN,k,j,i) = (P*mh*mu)/(kb*Tco); 
          phydro->u(IM1,k,j,i) = 0.;
          phydro->u(IM2,k,j,i) = 0.;
          phydro->u(IM3,k,j,i) = 0.;
          phydro->u(IVX,k,j,i) = 0.;
          phydro->u(IVY,k,j,i) = 0.;
          phydro->u(IVZ,k,j,i) = 0.;
            
          Real e_kin = (0.5)*(SQR(phydro->u(IM1,k,j,i)) + SQR(phydro->u(IM2,k,j,i))
                + SQR(phydro->u(IM3,k,j,i)))/phydro->u(IDN,k,j,i);

          phydro->u(IEN,k,j,i) = P/gm1 + e_kin;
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


//  //print values 
//   int k_mid = 0; // block_size.nx2/2;
//   int j_mid = 0;
//   std::cout << gamma;
//   Real z = pcoord->x3v(k_mid);
//   Real y = pcoord->x2v(j_mid);
//   for (int i=is-2; i<=ie+2; i++) {
//         Real x = pcoord->x1v(i);
//         Real rho = phydro->u(IDN,k_mid,j_mid,i);

//         Real Fg = -rho*g0*sin(PI*x/L);

//         std::cout << std::setprecision(7)
//             << "x = " << i
//             << ", rho = " << rho
//             // << ", E = " << e_kin
//             // << ", rho = " << phydro->u(IDN,k_mid,j_mid,i)
//             // << ", B = " << pfield->b.x3f(k_mid,j_mid,i)
//             // << ", p_tot = " << P
//             << std::endl;
//         }

  
  return;
}


void MySrcTerm(MeshBlock *pmb, const Real time, const Real dt,
              const AthenaArray<Real> &prim, const AthenaArray<Real> &prim_scalar,
              const AthenaArray<Real> &bcc, AthenaArray<Real> &cons,
              AthenaArray<Real> &cons_scalar) {
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      for (int i=pmb->is; i<=pmb->ie; ++i) {

        Real x = pmb->pcoord->x1v(i);
        Real rho = cons(IDN,k,j,i);
        Real p = prim(IPR,k,j,i);
        Real n00 = 1.2e10;

        // // gravity
        Real f_grav = 0;//g0*sin(PI*x/L);
      
        cons(IM1,k,j,i) += dt*rho*f_grav;

        Real mass_flux = 0.5 * pmb->pcoord->x1v(i)
                             * (pmb->phydro->flux[X1DIR](IDN,k,j,i)/pmb->pcoord->x1f(i)
                             + pmb->phydro->flux[X1DIR](IDN,k,j,i+1)/pmb->pcoord->x1f(i+1));

        // heating/cooling
        Real n_cgs = rho/mbar;
        Real T_cgs = (mbar/kb)*p/rho;

        Real T_0 = Tcr;
        Real Q;

        if (T_cgs < powf(10.00,4.97)) {
            Q = 1.09e-31*powf(T_cgs,2);
        }
        else if (T_cgs<=powf(10.00,5.67) && T_cgs>powf(10.00,4.97)) {
            Q = 8.87e-17*powf(T_cgs,-(Real)1);
        }
        else if (T_cgs<=powf(10.00,6.18) && T_cgs>powf(10.00,5.67)) {
            Q = 1.9e-22;
        }
        else if (T_cgs<=powf(10.00,6.55) && T_cgs>powf(10.00,6.18)) {
            Q = 3.5300e-13*powf(T_cgs, -3/(Real)2);
            std::cout << Q << "\n";
        }
        else if (T_cgs<=powf(10.00,6.90) && T_cgs>powf(10.00,6.55)) {
            Q = 3.46e-25*powf(T_cgs,1/(Real)3);
        }
        else if (T_cgs<=powf(10,7.63) && T_cgs>powf(10,6.90)) {
            Q = 5.49e-16*powf(T_cgs,-(Real)1);
        }
        else if (T_cgs>powf(10,7.63)) {
            Q = 1.96e-27*powf(T_cgs,1/(Real)2);
        }

        Real A_h = 3.53e-13*powf(T_0,-3.00/2.00);
        Real H = (n00*A_h)/n_cgs;
        Real L_net = Q - H;

        // update total energy
        cons(IEN,k,j,i) -= dt*n_cgs*n_cgs*L_net;

        // store net H/C rate in Athena Array
        pmb->ruser_meshblock_data[1](k,j,i) = p;//L_net;

        Real con = (mh*mu)/kb;
        pmb->ruser_meshblock_data[0](k,j,i) = con*p/rho;
         }
      }
    }
  return;
}

void MeshBlock::UserWorkInLoop(void){
  for(int k=ks; k<=ke; k++) {
    Real z = pcoord->x3v(k);
    for(int j=js; j<=je; j++) {
      Real y = pcoord->x2v(j);
      for(int i=is-2; i<=is-1; i++) {
        Real x = pcoord->x1v(i);
        Real r = sqrt(SQR(z) + SQR(y));

        phydro->w(IVX,k,j,i) = 0.;
        phydro->w(IVY,k,j,i) = 0.;
        phydro->w(IVZ,k,j,i) = 0.;
        phydro->w(IM1,k,j,i) = 0.;
        phydro->w(IM2,k,j,i) = 0.;
        phydro->w(IM3,k,j,i) = 0.;

        #if MAGNETIC_FIELDS_ENABLED
          pfield->b.x2f(k,j,i) = 0;
          pfield->b.x3f(k,j,i) = 0;
          pfield->b.x1f(k,j,i) = Bbk+B0*(SQR(sigma)/(SQR(sigma) + SQR(r)));
          Real Bsqd = SQR(pfield->b.x1f(k,j,i));
          phydro->u(IEN,k,j,i) += 0.5*Bsqd;
        #endif
      }
      for(int i=ie+1; i<=ie+2; i++) {
        Real x = pcoord->x1v(i);
        Real r = sqrt(SQR(z) + SQR(y));

        phydro->w(IVX,k,j,i) = 0.;
        phydro->w(IVY,k,j,i) = 0.;
        phydro->w(IVZ,k,j,i) = 0.;
        phydro->w(IM1,k,j,i) = 0.;
        phydro->w(IM2,k,j,i) = 0.;
        phydro->w(IM3,k,j,i) = 0.;
        
        #if MAGNETIC_FIELDS_ENABLED
          pfield->b.x2f(k,j,i) = 0;
          pfield->b.x3f(k,j,i) = 0;
          pfield->b.x1f(k,j,i) = Bbk+B0*(SQR(sigma)/(SQR(sigma) + SQR(r)));
          Real Bsqd = SQR(pfield->b.x1f(k,j,i));
          phydro->u(IEN,k,j,i) += 0.5*Bsqd;
        #endif

      
      }
    }
  }
  return;
}

void MeshBlock::UserWorkBeforeOutput(ParameterInput *pin)
{
  for(int k=ks; k<=ke; k++) {
    for(int j=js; j<=je; j++) {
      for(int i=is; i<=ie; i++) {
        user_out_var(0,k,j,i) = ruser_meshblock_data[0](k,j,i);
        user_out_var(1,k,j,i) = ruser_meshblock_data[1](k,j,i);

      }
    }
  }
}