# Coronal Loop Sandbox

**Author:** Amanda Stricklan  
**Institution:** Los Alamos National Laboratory  
**Contact:** astricklan@lanl.gov  
**Copyright:** © 2025 Los Alamos National Security, LLC

---

## Overview

**Coronal Loop Sandbox** is a one-dimensional simulation framework developed to model **coronal loop dynamics** in solar plasma environments.  
It provides tools for solving radiative and conductive energy balance equations in magnetized plasma loops, with support for adaptive boundary conditions, restart capability, and physical parameter scaling.

This repository includes:
- A script for generating and inspecting initial/boundary conditions.
- A Numba-optimized solver for hydrodynamic evolution.

---

## Repository Contents

### `ODE_solver`
A python script for computing and saving **initial (IC)** and **boundary condition (BC)** data used by the PDE solver.

**Features:**
- Defines mesh geometry and plasma parameters.
- Generates `.h5` files containing initial temperature, density, and spatial distributions.
- Generates plot of temperature and density profiles.

**Output:**  
`ODE_output_ics.h5` — the main input for solver.

---

### `1D_loop_parallel.py`
A **Numba-optimized and restart-capable** version of the PDE solver.

**Enhancements:**
- Accelerated cooling and heating routines using **Numba JIT**.
- **Restart mode** for continuing runs from previous output files.
- Adaptive subcycling for temperature-dependent radiative losses.
- Modular boundary condition system with chromospheric reservoirs.

**Use cases:**
- Long-duration coronal loop simulations.
- Benchmarking and parametric studies.
- Performance-sensitive runs on HPC environments.

---

## Dependencies

Python ≥ 3.9  
Required packages:
```bash
numpy
matplotlib
h5py
numba
```

Install via:
```bash
pip install numpy matplotlib h5py numba
```

---

## Usage

### 1. Generate Initial Conditions
Run the notebook to produce the initial condition file:

```bash
python ODE_solver.py
```

This generates `ODE_output_ics.h5` and `ODE_output_profile.h5` in your working directory.

---

### 2. Run the 1D Simulation
```bash
python iD_loop_parallel.py
```
Output HDF5 files are saved periodically as `output_cycle_XXXXX.h5`.

Modify the following parameters as needed:
- `START_MODE` — `"ic"` (start fresh) or `"restart"` (resume run)
- `func_type` — choose between `"SPEX"`, `"KI02"`, or `"KL19"`

---

## Notes

- All internal quantities are expressed in **CGS units**.  
- Ghost zones are included for hydrodynamic boundary stability.  
- Simulation currently models **1D field-aligned coronal loops**.  
- Restart files enable seamless continuation of long simulations.  

---

## Resources

- For detailed notes on thermal instability, heating/cooling, and the various cooling functions, see [TI Notes](https://yellowoverleaf.lanl.gov/read/qyvywbwkhbsh#0143ec)
- For notes on FLAG/hydro codes/temperature iteration, see [Computational Physics Notes](https://yellowoverleaf.lanl.gov/read/hrnwwysbynkp#f16994)


