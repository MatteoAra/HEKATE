# HEKATE

**HERFD-XANES spectroscopy Exploration, Kinetic Analysis and Theoretical Evolution**

HEKATE is a Python desktop application for preparing, inspecting and analysing atomistic structures and spectroscopy calculations. It brings together structure handling, reaction-path interpolation, optional MACE-based geometry calculations, input generation for FDMNES and ORCA, Slurm job-folder generation, and XAS spectrum inspection.

This README describes the implementation in this repository. It is a guide to the software workflow and code organisation, not a guarantee that a particular scientific input is appropriate for every system. Generated inputs and results must be checked against the relevant engine documentation and scientific requirements.

## Contents

- [Capabilities at a glance](#capabilities-at-a-glance)
- [Application workflow](#application-workflow)
- [Code organisation](#code-organisation)
- [Structure and project handling](#structure-and-project-handling)
- [Interpolation](#interpolation)
- [Optimisation with MACE](#optimisation-with-mace)
- [Calculation input generation](#calculation-input-generation)
  - [FDMNES](#fdmnes)
  - [ORCA 6.1](#orca-61)
- [Local execution and Slurm scripts](#local-execution-and-slurm-scripts)
- [XAS analysis](#xas-analysis)
- [Installation and launch](#installation-and-launch)
- [Tests](#tests)
- [Important scientific and implementation boundaries](#important-scientific-and-implementation-boundaries)
- [Troubleshooting](#troubleshooting)

## Capabilities at a glance

| Area | Functionality |
|---|---|
| Project | Create, open and close a project; store copies of initial and final structures in the project directory. |
| Structures | Load supported atomistic structure files, inspect composition and periodicity, view structures in 3D and select atoms. |
| Comparison and alignment | Compare endpoint structures and pair/align atoms before generating a pathway. |
| Interpolation | Generate a sequence of structures using linear, fractional-coordinate or spline interpolation. |
| Optimisation | Relax a structure with an external MACE model; run climbing-image NEB on a supplied pathway. |
| FDMNES | Generate a periodic-crystal XANES input set (`fdmnes.inp` and `fdmfile.txt`). |
| ORCA | Generate finite-cluster inputs for single-point DFT, TD-DFT, K-edge XAS, L-edge ROCIS, SGS-DFT XES, or user-supplied custom workflows. |
| Calculation sources | Use a project endpoint, a selected interpolation image, or a structure file. |
| Pathway batches | Generate a separate calculation folder for every intermediate image in a pathway. |
| Execution | Run calculations locally from the GUI or generate portable Slurm scripts. |
| ORCA post-processing | Optionally run `orca_mapspc` after a successful ORCA Slurm calculation. |
| XAS analysis | Discover FDMNES spectra, process ORCA output files with `orca_mapspc`, and plot multiple spectra. |

## Application workflow

The main window is organised into seven pages:

1. **Project** — create or open a project.
2. **Structures** — load the initial and final structures, inspect them and compare them.
3. **Interpolation** — generate and browse a reaction pathway; export one or all images.
4. **Optimisation** — run MACE relaxation or climbing-image NEB using a supplied model.
5. **Calculations** — choose FDMNES or ORCA, select a structure source, configure the method and generate inputs or run locally.
6. **XAS Analysis** — find spectrum files, process ORCA outputs and plot spectra.
7. **Info** — application information and documentation image.

The main GUI and page navigation are assembled in `gui/main_window.py`. The Calculations and XAS Analysis pages are implemented in their own panel modules.

A typical workflow is:

1. Create/open a project.
2. Load the initial and final structures.
3. Check the structures and atom correspondence.
4. Generate and inspect an interpolation pathway.
5. Optionally perform MACE relaxation or CI-NEB.
6. Select a project structure or pathway image in Calculations.
7. Generate FDMNES/ORCA inputs and either run locally or copy the calculation folder to an HPC system for Slurm submission.
8. Inspect the resulting spectra in XAS Analysis.

## Code organisation

```text
HEKATE/
├── main.py
├── requirements.txt
├── requirements_lock.txt
├── run_hekate.bat
├── core/
│   ├── atom_matching.py
│   ├── interpolation.py
│   ├── mace_calculations.py
│   ├── project.py
│   ├── structural_alignment.py
│   ├── structures.py
│   └── xas_data.py
├── engines/
│   ├── README.md
│   ├── fdmnes/
│   │   ├── input_generator.py
│   │   └── validator.py
│   └── orca/
│       ├── input_generator.py
│       └── validator.py
├── execution/
│   ├── profiles.py
│   └── script_generator.py
├── gui/
│   ├── calculation_panel.py
│   ├── main_window.py
│   ├── theme.py
│   └── xas_analysis_panel.py
├── interpolation/
│   ├── fractional.py
│   ├── interpolation_manager.py
│   ├── linear.py
│   └── spline.py
├── visualization/
│   ├── bonding.py
│   ├── element_colours.py
│   └── structure_viewer.py
├── documentation/
└── tests/
```

### Main modules

| Module | Responsibility |
|---|---|
| `main.py` | Application entry point; creates and launches the Qt application. |
| `gui/main_window.py` | Main window, page navigation, project/structure workflow, interpolation display/export and MACE task coordination. |
| `gui/calculation_panel.py` | Calculation controls, structure-source selection, engine-specific settings, input generation, local process execution and Slurm preparation. |
| `gui/xas_analysis_panel.py` | Spectrum discovery, ORCA post-processing queue and plotting interface. |
| `gui/theme.py` | Shared GUI styling. |
| `core/structures.py` | Structure file loading and structure metadata. |
| `core/project.py` | Project directory and `project.json` management; copies endpoint structures into the project. |
| `core/atom_matching.py` | Atom correspondence/matching utilities. |
| `core/structural_alignment.py` | Structural alignment utilities used in endpoint preparation. |
| `core/interpolation.py` | GUI-independent linear interpolation helper. |
| `interpolation/` | Interpolation method implementations and method dispatch. |
| `core/mace_calculations.py` | MACE calculator setup, geometry relaxation and climbing-image NEB calculations. |
| `engines/fdmnes/` | FDMNES input options, rendering and validation. |
| `engines/orca/` | ORCA input options, rendering and workflow-specific validation. |
| `execution/script_generator.py` | Local shell helper, Slurm job script and ORCA `orca_mapspc` helper generation. |
| `execution/profiles.py` | Read/write helpers for execution profile data. |
| `core/xas_data.py` | Numeric spectrum parsing and X/Y data loading. |
| `visualization/structure_viewer.py` | PyVista/PyVistaQt structure rendering, bonds, unit cell and atom picking. |
| `tests/` | Automated tests for core functions and calculation/script generation. |

## Structure and project handling

### Supported structure formats

`core/structures.py` currently accepts the following filename extensions:

- `.xyz`
- `.extxyz`
- `.cif`
- `.vasp`
- `.poscar`

Structures are read with ASE. The loader reads the first structure/frame from the selected file (`index=0`).

The structure information panel reports the chemical formula, atom count, elements, cell, periodic boundary conditions and (where defined) cell volume. Volume is only calculated for fully three-dimensionally periodic structures. It is not applicable to finite clusters or partially periodic structures.

### Project layout

A project is a directory containing a `project.json` file and a `structures/` directory. The project manager stores copies of the initial and final structures and records their relative paths in the project metadata.

A simplified project layout is:

```text
MyProject/
├── project.json
└── structures/
    ├── initial.extxyz
    └── final.extxyz
```

The exact structure extensions depend on the source files. Calculation output folders are created separately by the Calculations workflow.

### Atom correspondence

Interpolation operates on ordered atom lists. The initial and final structures must represent the same atoms in corresponding order. The application includes atom matching and structural alignment utilities to help prepare endpoint structures; users should inspect the resulting correspondence before interpreting an interpolated pathway.

## Interpolation

The interpolation dispatcher is `interpolation/interpolation_manager.py`. It exposes three methods:

- **Linear** — Cartesian-coordinate interpolation.
- **Fractional** — interpolation in fractional coordinates.
- **Spline** — cubic-spline interpolation.

The dispatcher calls the selected implementation in `interpolation/linear.py`, `fractional.py` or `spline.py`.

The pathway contains both endpoints as well as the requested number of intermediate images. Thus, for `n_intermediate = N`, the returned pathway contains `N + 2` structures.

The interpolation interface also supports browsing the generated images and exporting the current image or all images. Interpolation images can be selected directly as calculation sources; the selected structure is snapshotted into the calculation folder.

**Current constraints:** atom ordering/composition must be consistent between endpoints. Periodic interpolation requires compatible periodicity and unit cells; variable-cell interpolation is not implemented. The minimum-image convention is available where applicable. Interpolation is a geometric construction and does not itself establish that the pathway is a physically valid minimum-energy path.

## Optimisation with MACE

MACE functionality is implemented in `core/mace_calculations.py` and is optional. The application imports MACE only when an optimisation is requested, so the rest of the GUI can be used without the optional `mace-torch` package.

The optimisation page supports:

- **Structure relaxation** — relaxes a copy of the selected ASE structure using a supplied MACE model, with configurable device, numeric precision, force threshold, maximum steps and optimiser (BFGS or FIRE).
- **Climbing-image NEB** — applies ASE's climbing-image NEB to a supplied sequence of images using MACE forces. Endpoints remain fixed by the NEB workflow. The highest-energy image is returned as a transition-state candidate, together with energies and forward/reverse barrier estimates.

For a selected interpolation image, HEKATE validates the selected index and passes a defensive copy to the relaxation routine. The relaxed structure is saved separately; the original interpolation pathway is not overwritten. The output summary records the source image context.

MACE requires a compatible PyTorch/MACE installation and a model file accessible to the application. Installation instructions depend on the user's CPU/CUDA environment; install it separately using the official MACE/PyTorch guidance.

**Scientific caution:** a converged optimiser or the highest-energy NEB image is not, by itself, proof of a physically validated transition state. Further refinement and validation are required.

## Calculation input generation

The Calculations page supports two distinct engines:

- **FDMNES** for fully three-dimensionally periodic crystal structures.
- **ORCA** for finite, non-periodic molecular/cluster structures.

The selected source can be the project's initial structure, final structure, a specific interpolation image, or a structure file chosen through the file browser.

Before writing inputs, engine-specific validators check selected options and structure compatibility. Generated folders include a structure snapshot and JSON metadata describing the calculation settings/source. A batch pathway generation action creates one independent folder per intermediate image; initial and final endpoints are excluded from that batch.

### FDMNES

FDMNES generation is implemented in:

- `engines/fdmnes/input_generator.py`
- `engines/fdmnes/validator.py`

The generator writes:

- `fdmnes.inp` — the FDMNES input.
- `fdmfile.txt` — the input-file list expected by FDMNES.

The generated input includes the crystal cell parameters, fractional atomic coordinates, absorber atom indices, selected absorption edge, energy range/step and the configured XANES-related directives.

The current generator is for fully 3D-periodic crystal input. Surface/slab-specific FDMNES input generation is not implemented in this workflow. The validator rejects structures that do not meet the periodicity requirements.

### ORCA 6.1

ORCA generation is implemented in:

- `engines/orca/input_generator.py`
- `engines/orca/validator.py`

The generator writes `orca.inp` and a `cluster.xyz` snapshot. The structured workflows exposed by the GUI are:

1. **Single-point DFT**
2. **TD-DFT** — valence excited-state calculation.
3. **K-edge XAS (TD-DFT)** — uses an ORCA `%tddft` block with user-specified `OrbWin` and optional `XASLoc` ranges.
4. **L-edge XAS (ROCIS)** — uses a high-spin ROHF reference and `%rocis` settings.
5. **XES (SGS-DFT)** — generates an ORCA `%xes` block.
6. **RIXS (custom input)** — accepts a user-validated custom ORCA input header; HEKATE does not fabricate a generic RIXS recipe.
7. **Custom ORCA input** — accepts a user-supplied input header.

Common options include functional, basis set, additional method keywords, charge, multiplicity, CPU count and MaxCore. Workflow-specific options include excited-state roots, orbital windows, localisation, ROCIS settings and XES orbital/operator selections.

#### Important orbital-selection distinction

The selected absorbing/emitting atom index is retained as a 1-based centre identifier in comments/metadata. It does **not** automatically determine ORCA molecular-orbital indices.

- For K-edge XAS, `OrbWin` selects the donor MO range. Optional `XASLoc` is a separate localisation range.
- For L-edge ROCIS, the user must supply the four MO indices in `OrbWin` and a suitable `ROHF_NEL[1]` value.
- For XES, `CoreOrb`, `OrbOp` and `CoreOrbSOC` are MO/operator selections, not atom indices.

These indices and reference-state settings must be checked against the relevant ORCA molecular-orbital and ground-state output. The structured L-edge template is intended for an open-shell high-spin ROHF reference; use custom input for low-spin or user-CSF reference workflows.

#### ORCA scientific scope notes

- K-edge TD-DFT is principally intended for pre-edge features; it does not calculate EXAFS.
- The L-edge ROCIS workflow depends strongly on the chosen electronic reference and orbital spaces.
- SGS-DFT XES may be useful for selected spectra, including valence-to-core contributions, but may be inadequate for complex transition-metal mainline multiplet spectra.
- Additional method keywords can be supplied for user-selected relativistic Hamiltonians and auxiliary-basis options, but HEKATE does not automatically determine the scientifically appropriate combination.

The ORCA workflow documentation in `engines/README.md` includes links to the ORCA 6.1 manual sections for TD-DFT, ROCIS and XES.

## Local execution and Slurm scripts

Input generation and execution are separate steps. The engine input generators create the calculation inputs; `execution/script_generator.py` creates helper scripts around those inputs.

### Local execution

The Calculations page can launch the selected local executable from the calculation directory using a Qt process. A local Bash helper can also be generated as `run_calculation.sh`.

- ORCA is launched with `orca.inp` as its input argument.
- FDMNES is launched using the configured executable/launcher command from the folder containing `fdmfile.txt` and `fdmnes.inp`.

Local pathway batches run sequentially. A failed calculation stops the remaining local queue.

### Slurm

`generate_slurm_script()` in `execution/script_generator.py` writes `submit_slurm.sh` into a calculation folder. It includes the requested wall time, output/error files, optional partition/account settings, task layout and user-supplied setup/module commands.

For ORCA, the script requests one Slurm task and sets `--cpus-per-task` from the ORCA CPU setting. For FDMNES, it uses the configured Slurm task count and the supplied executable/launcher command. The generated script changes to `SLURM_SUBMIT_DIR` before checking and running the input.

For a pathway batch, each intermediate image has its own calculation folder and Slurm script. A root-level `submit_all_slurm.sh` submits the per-image jobs with `sbatch`, pausing briefly between submissions.

### Optional ORCA `orca_mapspc` post-processing

When enabled in the ORCA Slurm settings, script generation also creates `run_orca_mapspc.sh` in the calculation folder. The Slurm job calls it only after the ORCA command has completed successfully. The helper checks for the ORCA output file and runs `orca_mapspc` with the configured spectrum type, energy limits, broadening and number of points.

The current defaults are:

- Spectrum type: `ABSQ`
- Energy range: 7000–17150 eV
- Broadening: 1.5 eV
- Points: 1500

The utility executable and settings can be changed, and automatic post-processing can be disabled. Each ORCA pathway-image folder receives its own helper when this option is enabled.

### What HPC support does not do

HEKATE prepares portable job folders and scripts. It does **not** currently:

- transfer files to a remote machine over SSH/SCP;
- store remote login credentials;
- submit jobs to a remote scheduler from the desktop application;
- monitor remote jobs or retrieve their results automatically.

The user copies the generated calculation folders to the HPC system and submits the scripts there. Slurm is the supported scheduler in the current calculation workflow; PBS/UGE generation is not part of the current interface.

## XAS analysis

The XAS Analysis page is implemented in `gui/xas_analysis_panel.py`; parsing helpers are in `core/xas_data.py`.

Its workflow is:

1. Select a calculation/results directory.
2. Scan for supported spectrum files.
3. Load FDMNES converged spectra (`*_conv.txt`) for plotting.
4. Optionally queue ORCA `.out` files for local `orca_mapspc` processing.
5. Select multiple spectra and plot them together.
6. Use the Matplotlib navigation toolbar to reset, navigate, pan, zoom, configure the plot and save a figure.

The ORCA post-processing in this tab is a local analysis action. It is separate from the optional automatic `orca_mapspc` step in generated ORCA Slurm jobs.

## Installation and launch

### Requirements

The Python dependencies are listed in `requirements.txt`. The principal packages include:

- PyQt6 for the desktop GUI;
- ASE, NumPy and SciPy for atomistic structures and numerical operations;
- PyVista and PyVistaQt for 3D structure visualisation;
- Matplotlib for spectrum plotting;
- Pandas and the other listed packages for data handling and supporting functionality.

The repository also contains `requirements_lock.txt`, which records a more specific dependency environment.

### Windows

From the project directory, create and activate a virtual environment, then install the requirements:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Launch the application with:

```powershell
python main.py
```

The repository also includes `run_hekate.bat` as a Windows launch helper. Review its interpreter/environment path if moving the project to a different machine.

### Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

### Optional MACE installation

MACE is not installed by the standard requirements file. Install a PyTorch build compatible with the machine and then install `mace-torch` following the official MACE installation instructions. Make sure the selected model file is accessible from HEKATE.

### External scientific software

FDMNES and ORCA are external programs and are not installed by `requirements.txt`. Install and configure them separately. Provide the appropriate executable or launcher command in the Calculations page. For automatic ORCA spectrum post-processing, `orca_mapspc` must also be available on the execution machine.

## Tests

Automated tests are located in `tests/`. They cover core functionality such as:

- atom matching;
- interpolation;
- calculation input/script generation;
- MACE interpolation-image selection;
- structure metadata/volume handling;
- XAS spectrum data loading.

Run the suite from the repository root:

```bash
python -m pip install pytest
python -m pytest -q
```

Some tests require ASE and other project dependencies to be installed. Passing unit tests does not validate the scientific suitability of a calculation, the correctness of an external engine installation, or the successful execution of FDMNES/ORCA/MACE on a particular system.

## Important scientific and implementation boundaries

- **Inspect generated inputs.** Input generation is a convenience and consistency layer; it is not a substitute for checking the engine manual and the intended physical model.
- **Periodic and finite systems are treated differently.** FDMNES generation requires a fully 3D-periodic crystal. ORCA generation is for finite, non-periodic clusters. HEKATE does not silently convert a periodic crystal into an ORCA cluster.
- **Atom and orbital indices are different.** A selected absorber/emitter atom index does not identify the relevant ORCA molecular orbitals.
- **Interpolation is not an energy pathway.** Geometric interpolation alone does not calculate energies, forces or a minimum-energy path.
- **MACE results depend on the model.** Model suitability, training domain and convergence must be considered.
- **NEB output needs validation.** The highest-energy image is reported as a transition-state candidate, not automatically as a verified saddle point.
- **External engines are not bundled.** HEKATE prepares inputs and launch scripts; the user is responsible for software versions, modules, licences, basis sets and runtime environment.
- **HPC automation is intentionally limited.** Job scripts are generated locally; remote transfer, submission and monitoring are outside the current implementation.

## Troubleshooting

| Symptom | Checks |
|---|---|
| A structure file is rejected | Check that its extension is one of the formats listed above and that ASE can read it. |
| Interpolation fails | Check atom counts, chemical composition/order, periodic boundary conditions and unit-cell compatibility. |
| FDMNES input generation fails | Confirm the selected structure is fully 3D-periodic and absorber indices are valid 1-based atom indices. |
| ORCA input generation fails | Confirm the structure is a finite cluster and required workflow-specific MO/reference-state values are supplied. |
| ORCA calculation fails | Inspect `orca.inp`, `orca.out`, the ORCA version, executable/module setup, memory and CPU settings. |
| `orca_mapspc` does not run | Check that the utility is installed/available on the execution machine and that the expected ORCA output file exists. |
| Slurm job fails immediately | Inspect `slurm-<jobid>.out` and `.err`, verify the working directory, input files, module commands and executable/launcher path. |
| MACE is unavailable | Install compatible PyTorch and `mace-torch`, and verify the selected model file path. |
| No spectrum is discovered | Check that the selected folder contains supported FDMNES `*_conv.txt` files or ORCA output files that can be processed. |

---

**Project note:** The application window currently labels itself as HEKATE and displays version `1.0`; the project metadata and historical update notes retain the earlier HighRespect 2.0 naming. This README uses HEKATE as the current application name.
