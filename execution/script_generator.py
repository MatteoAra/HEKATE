"""Generate portable local and Slurm scripts for HighRespect calculations."""
from pathlib import Path
import re
import shlex
import math


def generate_local_script(calculation_dir, engine, executable):
    """Create a convenience Bash script for running one calculation locally.

    The script always changes to its own directory before launching the engine,
    so relative input/output files are resolved beside the generated script.
    """
    calculation_dir = Path(calculation_dir)
    executable = str(executable).strip()
    if not executable:
        raise ValueError("Local executable path cannot be empty.")

    engine = engine.lower()
    if engine == "orca":
        command = f"{shlex.quote(executable)} orca.inp"
        input_check = 'ls -l orca.inp'
    elif engine == "fdmnes":
        command = shlex.quote(executable)
        input_check = 'ls -l fdmfile.txt fdmnes.inp'
    else:
        raise ValueError(f"Unsupported calculation engine: {engine}")

    lines = [
        "#!/usr/bin/env bash",
        'cd "$(dirname "${BASH_SOURCE[0]}")"',
        'echo "Calculation working directory: $(pwd)"',
        'echo "Checking calculation input files:"',
        input_check,
        "",
        command,
        "",
    ]
    path = calculation_dir / "run_calculation.sh"
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(path.stat().st_mode | 0o111)
    return path



def generate_orca_mapspc_script(calculation_dir, settings):
    """Generate a standalone ORCA spectrum post-processing Bash script.

    It uses the same argument convention and defaults as HEKATE's XAS
    Analysis panel. The script is intended to run after ORCA has completed.
    """
    calculation_dir = Path(calculation_dir)
    executable = str(settings.get("orca_mapspc_executable", "orca_mapspc")).strip()
    if not executable:
        raise ValueError("orca_mapspc executable cannot be empty when post-processing is enabled.")

    spectrum_type = str(settings.get("orca_mapspc_type", "ABSQ")).strip()
    if not re.fullmatch(r"[A-Za-z0-9_+-]+", spectrum_type):
        raise ValueError("orca_mapspc spectrum type must be a single keyword, such as ABSQ or XASQ.")

    output_file = str(settings.get("orca_output_file", "orca.out")).strip() or "orca.out"
    if Path(output_file).name != output_file:
        raise ValueError("ORCA output filename must be a filename in the calculation directory.")

    try:
        energy_min = float(settings.get("orca_mapspc_energy_min", 7000.0))
        energy_max = float(settings.get("orca_mapspc_energy_max", 17150.0))
        broadening = float(settings.get("orca_mapspc_broadening", 1.5))
        points = int(settings.get("orca_mapspc_points", 1500))
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid numeric orca_mapspc settings.") from exc
    if not all(math.isfinite(value) for value in (energy_min, energy_max, broadening)):
        raise ValueError("orca_mapspc energy and broadening values must be finite.")
    if energy_max <= energy_min:
        raise ValueError("orca_mapspc maximum energy must be greater than minimum energy.")
    if broadening <= 0 or points < 10:
        raise ValueError("orca_mapspc broadening must be positive and points must be at least 10.")

    command = [
        executable, output_file, spectrum_type, "-eV",
        f"-x0{energy_min:g}", f"-x1{energy_max:g}",
        f"-w{broadening:g}", f"-n{points}",
    ]
    command_text = " ".join(shlex.quote(part) for part in command)
    lines = [
        "#!/usr/bin/env bash",
        'cd "$(dirname "${BASH_SOURCE[0]}")"',
        f'if [[ ! -f {shlex.quote(output_file)} ]]; then',
        f'    echo "ERROR: {output_file} was not found; ORCA may not have completed successfully." >&2',
        "    exit 1",
        "fi",
        'echo "Running ORCA spectrum post-processing in $(pwd)"',
        command_text,
        'echo "ORCA spectrum post-processing completed."',
        "",
    ]
    path = calculation_dir / "run_orca_mapspc.sh"
    path.write_text("\n".join(lines), encoding="utf-8")
    path.chmod(path.stat().st_mode | 0o111)
    return path

def generate_slurm_script(calculation_dir, engine, settings):
    """Generate one portable Slurm job script for an FDMNES or ORCA folder.

    `settings["executable"]` is intentionally treated as a shell command for
    HPC use. This permits launchers/wrappers such as
    `/path/to/mpirun_fdmnes -np 4`.
    """
    calculation_dir = Path(calculation_dir)
    executable = str(settings.get("executable", "")).strip()
    if not executable:
        raise ValueError("HPC executable command cannot be empty.")

    # Slurm accepts either HH:MM:SS or D-HH:MM:SS.
    time_limit = str(settings.get("time", "01:00:00")).strip()
    if not re.fullmatch(r"(?:\d{1,3}-)?\d{1,3}:[0-5]\d:[0-5]\d", time_limit):
        raise ValueError(
            "Slurm time limit must use HH:MM:SS or D-HH:MM:SS, "
            "for example 01:00:00 or 1-00:00:00."
        )

    engine = engine.lower()
    if engine not in {"fdmnes", "orca"}:
        raise ValueError(f"Unsupported calculation engine: {engine}")

    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name=hr_{engine}",
        f"#SBATCH --time={time_limit}",
        "#SBATCH --output=slurm-%j.out",
        "#SBATCH --error=slurm-%j.err",
    ]

    if engine == "orca":
        nprocs = max(1, int(settings.get("orca_nprocs", 1)))
        lines.extend(["#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={nprocs}"])
    else:
        tasks = max(1, int(settings.get("tasks", 1)))
        lines.append(f"#SBATCH --ntasks={tasks}")

    partition = str(settings.get("partition", "")).strip()
    account = str(settings.get("account", "")).strip()
    if partition:
        lines.append("#SBATCH --partition=" + partition)
    if account:
        lines.append("#SBATCH --account=" + account)

    # Slurm has parsed all #SBATCH directives at this point. Enable strict
    # shell handling for ORCA jobs with post-processing so a failed module
    # setup or ORCA run cannot be followed by a misleading mapspc invocation.
    if engine == "orca" and bool(settings.get("orca_mapspc_enabled", False)):
        lines.append("")

    # SLURM_SUBMIT_DIR is set by Slurm to the directory from which this job
    # was submitted. The pathway master script submits from each image folder.
    lines.extend([
        "",
        'cd "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}"',
        'echo "Calculation working directory: $(pwd)"',
    ])

    if engine == "fdmnes":
        lines.extend([
            'echo "Checking FDMNES input files:"',
            "ls -l fdmfile.txt fdmnes.inp",
        ])
    else:
        lines.extend([
            'echo "Checking ORCA input files:"',
            "ls -l orca.inp",
        ])

    lines.append("")

    for key in ("setup_command", "engine_module_command"):
        command = str(settings.get(key, "")).strip()
        if command:
            lines.append(command)

    # This is intentionally a shell command rather than a quoted executable
    # path, so MPI launchers and site-specific wrapper commands are supported.
    if engine == "orca":
        mapspc_enabled = bool(settings.get("orca_mapspc_enabled", False))
        lines.append(f"{executable} orca.inp > orca.out")
        if mapspc_enabled:
            generate_orca_mapspc_script(calculation_dir, settings)
            lines.extend([
                "",
                'echo "ORCA completed successfully; starting spectrum post-processing."',
                "bash run_orca_mapspc.sh",
            ])
    else:
        lines.append(executable)

    path = calculation_dir / "submit_slurm.sh"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | 0o111)
    return path
