# SWSS_TI: What sets the length of coronal-rain clumps?

Coronal rain forms when plasma in the Sun’s magnetic loops cools and condenses into dense clumps. This project tests whether the **along-loop extent of the region undergoing runaway cooling** predicts the **along-loop length of the resulting condensation** in one-dimensional [Athena++](https://github.com/PrincetonUniversity/athena) simulations.

[Waters & Stricklan (2025)](https://doi.org/10.1007/s11207-024-02417-5) analyzed a spatially uniform, isochoric catastrophic cooling solution that does not select a finite wavelength in the local theory. [Stricklan, Waters & Klimchuk (2025)](https://doi.org/10.3847/1538-4357/adf960) found that field-aligned conduction stabilized finite-wavelength thermal instability in the rain-producing loop cases they analyzed, even though those cases were susceptible to catastrophic cooling. The new question is whether the extent of the cooling region, rather than a locally selected wavelength, provides a useful predictor of clump length. Susceptibility alone does not establish the mechanism or predict a length.

## Start here

This repository is a collection of cooling-function analysis, figure notebooks, and simulation post-processing tools. ## What's in this repository?

Start with the first milestone above if you're new to the project. Use this map to find the notebooks, code, and examples behind it.

| Where | What's there |
| --- | --- |
| [`notebooks/`](notebooks/) and [`current_scripts/`](current_scripts/) | Analysis and plotting notebooks, including exploratory workbenches. The [stability paper notebook](current_scripts/stability_paper_figs.ipynb) is a reference for the published figures, not a setup guide. |
| [`scripts/`](scripts/), [`src/ssws_ti/`](src/ssws_ti/), and [`required_plotting_scripts/`](required_plotting_scripts/) | Python scripts and helpers. Existing notebooks may still use the helpers in `required_plotting_scripts/`. |
| [`runs4athena/`](runs4athena/) and [`coronal_loop_sandbox/`](coronal_loop_sandbox/) | Athena++ run materials and coronal-loop experiments. These are useful references, but aren't a verified quickstart. |
| [`Python_iteration/`](Python_iteration/) | Python iteration experiments, separate from the Athena++ run workflow. |
| [`Figures/`](Figures/) and [`Movies/`](Movies/) | Saved visuals for reference. These are references for outputs of the analysis notebooks, some are out of date.|

### What is a workbench?

A **workbench** is a Jupyter notebook where we try out ways to plot or analyze data. It might compare several approaches, contain scratch cells, or point to local files. Use it to see how an analysis was developed or to try a new idea. If you want to reproduce a result, start with the documented workflow rather than running a workbench top to bottom.  But feel free to play with these and make them your own.

### First milestone: reproduce one diagnostic and one loop case

1. **Cooling curve.** Use the SPEX prescription to reproduce a radiative-loss curve, then make one stability plot. Record the heating prescription, sign convention, and units. The archived notebooks are useful references, but their saved figures are not evidence that they run on a new machine.
2. **Loop analysis.** Use a small, known rain-producing baseline output to plot temperature and density against along-loop position and time. Verify units and compare the plot against a reference before changing any inputs.
3. **Loop rerun.** Once the baseline plot works, use the matching Athena++ revision, loop problem generator or patch, input deck, and run command to reproduce the case. Keep the original conduction, heating, and boundary settings unchanged for this check.

**Setup status.** The analysis code imports NumPy, SciPy, Matplotlib, SymPy, Astropy, PlasmaPy, and h5py; some notebooks also use CMasher. Dependency versions and a clean-checkout procedure have not been verified for this repo. Several notebooks assume machine-specific paths or external modules. Start with the helpers in `required_plotting_scripts/`, not its similarly named copy; the two cooling modules have different return signatures. Do not use the mesh notebook’s `plasma_params()` call as a quickstart until its unpacking is reconciled with the canonical helper.

Before onboarding, supply the baseline deck, code revision or patch, exact build and run commands, a small shareable output, and expected plots. Document which steps run locally and which require the cluster. Keep full simulation outputs outside Git.

## Measure two lengths independently

| Quantity | What to measure |
| --- | --- |
| Cooling-region length | The along-loop span of the contiguous region containing the future condensation site that meets a prespecified rapid-cooling criterion at a defined time before onset. |
| Clump length | The along-loop span of the contiguous cold, dense region at a fixed stage after onset, before mergers or drainage complicate the measurement. |

Choose the cooling-rate, temperature, and density thresholds from the baseline before applying them across the sweep. In a moving loop plasma, distinguish a temperature drop at a fixed position from the cooling of the plasma as it moves. Use the isochoric susceptibility criterion as a separate diagnostic, not as a substitute for observed cooling in the run. Define the onset rule and output cadence; repeat the measurements with nearby thresholds and at finer resolution for representative cases. If several clumps form, measure them separately; retain runs with no condensation in the run table rather than assigning them a length of zero.

## Two-month plan

- **Weeks 1–2: Reproduce the baseline.** Verify the Python diagnostic, plot the reference loop output, and rerun one rain-producing case.
- **Weeks 3–4: Build and test the measurement.** Agree on the cooling-region and clump definitions; check sensitivity to output cadence, thresholds, and spatial resolution.
- **Weeks 5–6: Run a small sweep.** Vary loop length at fixed heating prescription, then vary the heating distribution at fixed loop length. Record what stays fixed, including how heating is normalized when the loop length changes.
- **Weeks 7–8: Compare and document.** Plot clump length against cooling-region length, with a 1:1 line and markers for the different cases. Report the measured range and compare it with published along-loop lengths, noting projection, spatial resolution, and how each study defines a clump.

## Deliverables

- One reproducible baseline bundle: input deck, code revision, run command, small reference output, and expected diagnostic plot.
- One run table with input parameters, resolution, onset time, paired length measurements, and any no-condensation or ambiguous cases.
- A short interpretation of when the cooling-region length predicts clump length and where it does not.

## References

- Waters & Stricklan (2025), [Catastrophic Cooling Instability in Optically Thin Plasmas](https://doi.org/10.1007/s11207-024-02417-5), *Solar Physics*, 300, 5.
- Stricklan, Waters & Klimchuk (2025), [On the Stability Analysis of Astrophysical Cooling Functions](https://doi.org/10.3847/1538-4357/adf960), *The Astrophysical Journal*, 992, 101.
