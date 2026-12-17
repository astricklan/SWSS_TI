# SWSS_TI: What sets the length of coronal-rain clumps?

Coronal rain forms when plasma in the Sun’s magnetic loops cools and condenses into dense clumps. This project tests whether the **along-loop extent of the region undergoing runaway cooling** predicts the **along-loop length of the resulting condensation** in one-dimensional [Athena++](https://github.com/PrincetonUniversity/athena) simulations.

[Waters & Stricklan (2025)](https://doi.org/10.1007/s11207-024-02417-5) analyzed a spatially uniform, isochoric catastrophic cooling solution that does not select a finite wavelength in the local theory. [Stricklan, Waters & Klimchuk (2025)](https://doi.org/10.3847/1538-4357/adf960) found that field-aligned conduction stabilized finite-wavelength thermal instability in the rain-producing loop cases they analyzed, even though those cases were susceptible to catastrophic cooling. The new question is whether the extent of the cooling region, rather than a locally selected wavelength, provides a useful predictor of clump length. Susceptibility alone does not establish the mechanism or predict a length.

## Start here

This repository is a collection of cooling-function analysis, figure notebooks, and simulation post-processing tools. 

## What's in this repository?

Start with the first milestone above if you're new to the project. Use this map to find the notebooks, code, and examples behind it.

| Where | What's there |
| --- | --- |
| [`data/`](data/) | HDF5 and .sav files of phase diagram meshes with plasma parameters and cooling data.  These are needed for specific plots and can be generated via the python scripts in [make_mesh](make_mesh/)|
| [`hydro_sandbox_code/`](hydro_sandbox_code/) | Python hydro toy code, experimenting with the iteration method from Bowers and Wilson (1991). |
| [`notebooks/`](notebooks/)| Analysis and plotting notebooks, including exploratory workbenches.  The [`legacy_scripts/`](legacy_scripts/) are old notebooks that probably don't work anymore or call depreicated scripts, but are there just in case.|
|[`src/ssws_ti/`](src/ssws_ti/)| Python scripts and helpers.|
| [`outputs/`](outputs/) | Saved visuals for reference. These are references for outputs of the analysis notebooks, some are out of date.|
| [`runs4athena/`](runs4athena/) | Athena++ run materials and coronal-loop experiments.|


### What is a workbench?

A **workbench** is a Jupyter notebook where we try out ways to plot or analyze data. It might compare several approaches, contain scratch cells, or point to local files. Use it to see how an analysis was developed or to try a new idea. If you want to reproduce a result, start with the documented workflow rather than running a workbench top to bottom.  But feel free to play with these and make them your own.

## References

- Waters & Stricklan (2025), [Catastrophic Cooling Instability in Optically Thin Plasmas](https://doi.org/10.1007/s11207-024-02417-5), *Solar Physics*, 300, 5.
- Stricklan, Waters & Klimchuk (2025), [On the Stability Analysis of Astrophysical Cooling Functions](https://doi.org/10.3847/1538-4357/adf960), *The Astrophysical Journal*, 992, 101.
