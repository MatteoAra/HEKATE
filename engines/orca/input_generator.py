"""ORCA 6.1 input generation for finite molecular/cluster structures."""
from dataclasses import dataclass
from pathlib import Path
import re

from .validator import validate_orca_options


@dataclass
class ORCAInputOptions:
    workflow: str = "Single-point DFT"
    functional: str = "B3LYP"
    basis: str = "def2-TZVP"
    additional_keywords: str = "RIJCOSX Autoaux"
    charge: int = 0
    multiplicity: int = 1
    nprocs: int = 4
    maxcore_mb: int = 2000
    nroots: int = 20
    absorber_index: int | None = None

    # K-edge TD-DFT. OrbWin selects donor orbital(s); XASLoc is optional
    # and localizes a specified group of equivalent core orbitals.
    orbwin_first: int | None = None
    orbwin_last: int | None = None
    xasloc_enabled: bool = False
    xasloc_first: int | None = None
    xasloc_last: int | None = None

    # L-edge ROCIS high-spin ROHF reference settings.
    rocis_orbwin: str = ""
    rohf_nel: int | None = None
    rocis_do_soc: bool = True
    rocis_do_higher_mult: bool = True
    rocis_do_lower_mult: bool = True

    # SGS-DFT XES settings. ORCA's CoreOrb indices are MO indices, not atom indices.
    xes_core_orb: str = ""
    xes_orb_op: str = "0,1"
    xes_core_orb_soc: str = ""
    xes_do_xas: bool = False
    xes_do_soc: bool = True
    xes_dipole_length: bool = True
    xes_full_semiclassical: bool = True

    custom_header: str = ""
    frequency: bool = False
    excited_population: bool = False


def _parse_int_list(value: str, expected: int, label: str, allowed=None):
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != expected or any(not re.fullmatch(r"-?\d+", part) for part in parts):
        raise ValueError(f"{label} must contain exactly {expected} comma-separated integers.")
    numbers = [int(part) for part in parts]
    if allowed is not None and any(number not in allowed for number in numbers):
        raise ValueError(f"{label} contains an unsupported value.")
    return numbers


def _render_k_edge(options: ORCAInputOptions) -> str:
    lines = ["%tddft"]
    if options.xasloc_enabled:
        lines.append(f"  XASLoc[0] = {options.xasloc_first},{options.xasloc_last}")
    lines.extend([
        f"  OrbWin[0] = {options.orbwin_first},{options.orbwin_last},-1,-1",
        f"  NRoots {options.nroots}",
        "  DoQuad true"
        "  DecomposeFosc true",
        "  DoFullSemiclassical true",
    ])
    if options.excited_population:
        lines.append("  UPOP true")
    lines.append("end")
    lines.append(
        f"# Selected absorber atom (1-based cluster index): {options.absorber_index}. "
        "The MO indices above must be verified against this atom in the ORCA ground-state output."
    )
    return "\n".join(lines)


def _render_l_edge(options: ORCAInputOptions) -> str:
    # This is the documented ORCA 6.1 high-spin ROHF / ROCIS L-edge route.
    lines = [
        "%scf",
        "  HFTyp ROHF",
        "  ROHF_CASE HIGHSPIN",
        f"  ROHF_NEL[1] {options.rohf_nel}",
        "end",
        "%rocis",
        "  DoGenROCIS true",
        f"  ReferenceMult {options.multiplicity}",
        f"  NRoots {options.nroots}",
        f"  OrbWin {options.rocis_orbwin}",
    ]
    if options.rocis_do_soc:
        lines.extend(["  rel", "    DoSOC true", "  end"])
    if options.rocis_do_higher_mult:
        lines.append("  DoHigherMult true")
    if options.rocis_do_lower_mult:
        lines.append("  DoLowerMult true")
    lines.append("end")
    lines.append(
        f"# Selected absorber atom (1-based cluster index): {options.absorber_index}. "
        "ROCIS OrbWin must select the corresponding core/virtual MO spaces."
    )
    lines.append(
        "# ROCIS L-edge template uses a high-spin ROHF reference. "
        "Check ROHF_NEL, ReferenceMult and OrbWin against the intended electronic state."
    )
    return "\n".join(lines)


def _render_xes(options: ORCAInputOptions) -> str:
    # ORCA 6.1 SGS-DFT / one-photon XES block. The selected CoreOrb values
    # refer to molecular orbitals and are not derived from absorber_index.
    lines = [
        "%xes",
        f"  CoreOrb {options.xes_core_orb}",
        f"  OrbOp {options.xes_orb_op}",
    ]
    if options.xes_do_soc:
        lines.append(f"  CoreOrbSOC {options.xes_core_orb_soc}")
    if options.xes_do_xas:
        lines.append("  DoXAS true")
    if options.xes_do_soc:
        lines.append("  DoSOC true")
    if options.xes_dipole_length:
        lines.append("  DoDipoleLength true")
    if options.xes_full_semiclassical:
        lines.append("  DoFullSemiclassical true")
    lines.append("end")
    lines.append(
        f"# Selected emitting centre (1-based cluster index): {options.absorber_index}. "
        "CoreOrb/OrbOp/CoreOrbSOC must be assigned from the ORCA orbital analysis."
    )
    return "\n".join(lines)


def render_orca_input(atoms, options: ORCAInputOptions) -> str:
    errors, warnings = validate_orca_options(atoms, options)
    if errors:
        raise ValueError("\n".join(errors))

    workflow = options.workflow
    if workflow in {"Custom ORCA input", "RIXS (custom input)"}:
        if not options.custom_header.strip():
            raise ValueError("Provide a user-validated ORCA input header for custom input generation.")
        header = options.custom_header.strip()
    else:
        method_keywords = " ".join(options.additional_keywords.split())
        header = f"! {options.functional} {options.basis}"
        if method_keywords:
            header += f" {method_keywords}"
        header += " TightSCF"

        if workflow == "TD-DFT":
            header += "\n%tddft\n  NRoots " + str(options.nroots)
            if options.excited_population:
                header += "\n  UPOP true"
            header += "\nend"
        elif workflow == "K-edge XAS (TD-DFT)":
            header += "\n" + _render_k_edge(options)
        elif workflow == "L-edge XAS (ROCIS)":
            header += "\n" + _render_l_edge(options)
        elif workflow == "XES (SGS-DFT)":
            header += "\n" + _render_xes(options)

    lines = [header, f"%pal nprocs {options.nprocs} end", f"%maxcore {options.maxcore_mb}",
             f"* xyz {options.charge} {options.multiplicity}"]
    for symbol, xyz in zip(atoms.get_chemical_symbols(), atoms.positions):
        lines.append(f"  {symbol:<3s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}")
    lines.append("*")
    if warnings:
        lines.extend(["", "# HEKATE review notes:"])
        lines.extend("# " + warning for warning in warnings)
    return "\n".join(lines) + "\n"


def generate_orca_input(atoms, output_dir, options: ORCAInputOptions):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "cluster.xyz").write_text(
        f"{len(atoms)}\nGenerated by HEKATE\n" + "".join(
            f"{s} {x:.10f} {y:.10f} {z:.10f}\n"
            for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions)
        ), encoding="utf-8"
    )
    path = output_dir / "orca.inp"
    path.write_text(render_orca_input(atoms, options), encoding="utf-8")
    return path
