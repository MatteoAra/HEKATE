# Calculation input generation

The engine-specific generators are independent of the Qt GUI and execution backends.

## FDMNES

The FDMNES generator targets the `Crystal` input block for fully 3D-periodic
structures and creates `fdmnes.inp` plus the `fdmfile.txt` control file. It supports
multiple 1-based absorber indices and K/L1/L2/L3/L23 edge selection. It does not
generate the FDMNES `Surface` block for slabs or configure every optional physics
setting. Check the input against the manual shipped with the installed executable.

## ORCA 6.1

ORCA input generation targets finite, non-periodic XYZ clusters. The current
structured workflows are:

- **Single-point DFT**
- **Valence TD-DFT** (`%tddft`)
- **K-edge XAS** using TD-DFT (`%tddft`), with separate `OrbWin` donor selection
  and optional `XASLoc` localization. Atom indices are retained as metadata; they
do not automatically identify molecular orbitals.
- **L-edge XAS** using the documented high-spin ROHF/ROCIS (`%scf` and `%rocis`)
  route. The user must supply `ROHF_NEL[1]` and the four-entry ROCIS orbital window.
  Low-spin/user-CSF references should use the custom-input route.
- **XES** using the SGS-DFT `%xes` block, with editable `CoreOrb`, `OrbOp`,
  `CoreOrbSOC`, SOC, optional accompanying XAS, dipole-length and full
  semiclassical settings. The orbital indices are MO/operator indices, not atom
  indices.
- **RIXS** remains an advanced custom-input workflow; HEKATE does not generate
  a generic RIXS orbital/state setup.

The XES template follows ORCA 6.1's SGS-DFT documentation. ORCA cautions that
SGS-DFT is not generally recommended for spectra with complex multiplet structure,
including transition-metal K-alpha/K-beta mainline XES and L/M-edge spectra.
Wavefunction-based approaches may be needed for those cases. K-edge TD-DFT is
primarily intended for the pre-edge region, not the EXAFS region. Users must
inspect MO ordering, reference-state suitability, basis sets and relativistic
settings before running spectroscopy calculations. HEKATE's input generation is
not a substitute for scientific validation or a successful ORCA test run.

ORCA 6.1 manual references:

- TD-DFT XAS: https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/tddft.html
- ROCIS: https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/rocis.html
- SGS-DFT XES: https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/xes.html

## Execution

Local execution and portable Slurm script generation remain separate from input
generation. ORCA Slurm jobs request one task and the configured number of CPUs
per task. Generated files are placed beside each calculation input. HEKATE does
not transfer files over SSH, store credentials, submit remote jobs or monitor
remote jobs.
