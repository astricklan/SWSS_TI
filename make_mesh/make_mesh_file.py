"""
Generate a mesh file of cooling/heating rates and derivatives for a given
cooling function and heating prescription. The output is an HDF5 file with
datasets for each of the following fields, indexed as [temperature_index, density_index]:

See Stricklan, Waters & Klimchuk (2025), Appendix A for the cooling curves
and Sections II - III for the stability criteria:
https://doi.org/10.3847/1538-4357/adf960

Author: Amanda Stricklan
Institution: Los Alamos National Laboratory
Contact: astricklan@lanl.gov
Los Alamos National Laboratory

Copyright 2024 Los Alamos National Security, LLC.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

# ONLY THINGS THAT NEED CHANGING
# func = "SPEX"                          # cooling function to use (KI02 or SPEX)
# T0 = 1e6                              # reference temperature [K]
# n0 = 1e9                                # reference number density [cm^-3]
# alpha = 0                             # density dependence of heating
# filename = "SPEX_a0_noTC_res1000"      # output name, without .h5
# resolution = 1000
# T_cgs = np.logspace(3, 8, resolution)         # temperature grid [K]
# n_cgs = np.logspace(5, 14, resolution)        # number-density grid [cm^-3]
# TC = False

func = "KI02"                          # cooling function to use (KI02 or SPEX)
T0 = 1e4                              # reference temperature [K]
n0 = 1                                # reference number density [cm^-3]
alpha = 1                             # density dependence of heating
filename = "KI02_a1_noTC_res1000"       # output name, without .h5
resolution = 1000
T_cgs = np.logspace(1, 7, resolution)         # temperature grid [K]
n_cgs = np.logspace(-2, 5, resolution)        # number-density grid [cm^-3]
TC = False

# Names and order returned by COOL_FUNC.returnmesh() in the reference helper.
MESH_FIELDS = (
    "Lambda", "Gamma", "dLambda_dT", "dGamma_dn", "L_net",
    "isobaric", "isochoric", "isobaric_LambdaC", "isochoric_LambdaC",
    "Np", "Nrho", "Np_prime", "Nrho_prime",
    "lambda_th", "lambda_cool", "lambda_F",
    "t_cool", "t_thermal", "Emax", "Emax_0",
)

# Keep the existing HDF5 names expected by the notebooks.
HDF5_ALIASES = {
    "L_net": "Lnet",
    "t_cool": "tcool",
    "t_thermal": "tthermal",
    "Emax_0": "Emax0",
}


def build_mesh(temperatures, densities, cool_func):
    """Return arrays indexed as [temperature_index, density_index]."""
    import numpy as np

    shape = (len(temperatures), len(densities))
    fields = {name: np.empty(shape, dtype=float) for name in MESH_FIELDS}

    for i, density in enumerate(densities):
        for j, temperature in enumerate(temperatures):
            # Preserve the legacy defaults for any optional helper inputs.
            inputs = defaultdict(int, {
                "func": func,
                "n": density,
                "T": temperature,
                "a": alpha,
                "n0": n0,
                "T0": T0,
                "T_h": 1e6,
                "lambda_type": "lambda_F",
                "lambda_input": 1,
                "TC": TC,
                "global": True,
            })
            values = cool_func(inputs).returnmesh()
            if len(values) != len(MESH_FIELDS):
                raise ValueError(
                    f"returnmesh() returned {len(values)} fields; "
                    f"expected {len(MESH_FIELDS)}."
                )
            for name, value in zip(MESH_FIELDS, values):
                fields[name][j, i] = value

    return fields


def write_mesh(output, fields):
    """Write the legacy datasets without overwriting an existing file."""
    import h5py

    with h5py.File(output, "x") as handle:
        for name, array in fields.items():
            handle.create_dataset(HDF5_ALIASES.get(name, name), data=array)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(f"{filename}.h5"))
    parser.add_argument("--points", type=int, default=None,
                        help="Override the number of samples on both axes.")
    args = parser.parse_args(argv)
    if args.points is not None and args.points < 2:
        parser.error("--points must be at least 2")
    if not args.output.parent.is_dir():
        parser.error(f"output directory does not exist: {args.output.parent}")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    import numpy as np
    helper_dir = next(
        (
            parent / "src" / "swss_ti"
            for parent in Path(__file__).resolve().parents
            if (parent / "src" / "swss_ti" / "coolfunc_master.py").is_file()
        ),
        None,
    )
    if helper_dir is None:
        parser.error("Could not find src/swss_ti/coolfunc_master.py")

    sys.path.insert(0, str(helper_dir))
    try:
        from coolfunc_master import COOL_FUNC
    finally:
        sys.path.pop(0)

    temperatures, densities = T_cgs, n_cgs
    if args.points is not None:
        temperatures = np.geomspace(T_cgs[0], T_cgs[-1], args.points)
        densities = np.geomspace(n_cgs[0], n_cgs[-1], args.points)
    fields = build_mesh(temperatures, densities, COOL_FUNC)
    write_mesh(args.output, fields)
    points = args.points if args.points is not None else resolution
    print(f"Wrote {points} × {points} mesh to {args.output}")

if __name__ == "__main__":
    main()
