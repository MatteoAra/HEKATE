"""Validation for ORCA 6.1 finite-cluster input options."""
import re


def _integer_list_is_valid(value, count, allowed=None):
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != count or any(not re.fullmatch(r"-?\d+", part) for part in parts):
        return False
    values = [int(part) for part in parts]
    return allowed is None or all(value in allowed for value in values)


def validate_orca_options(atoms, options):
    errors, warnings = [], []
    if len(atoms) == 0:
        errors.append("The XYZ cluster contains no atoms.")
    if options.workflow not in {
        "Single-point DFT", "TD-DFT", "K-edge XAS (TD-DFT)",
        "L-edge XAS (ROCIS)", "XES (SGS-DFT)",
        "RIXS (custom input)", "Custom ORCA input"
    }:
        errors.append("Unsupported ORCA workflow.")
    if options.workflow not in {"Custom ORCA input", "RIXS (custom input)"}:
        if not options.functional.strip() or not options.basis.strip():
            errors.append("Functional and basis set must be specified.")
    if options.charge is None:
        errors.append("Set the total molecular charge.")
    if options.multiplicity < 1:
        errors.append("Spin multiplicity must be at least 1.")
    if options.nprocs < 1 or options.maxcore_mb < 1:
        errors.append("CPU count and maxcore must be positive.")

    if options.workflow == "K-edge XAS (TD-DFT)":
        if options.absorber_index is None or not (1 <= options.absorber_index <= len(atoms)):
            errors.append("Select a valid absorbing atom (1-based atom index).")
        if options.orbwin_first is None or options.orbwin_last is None:
            errors.append("Set the K-edge OrbWin donor-orbital range after inspecting the ORCA ground-state orbitals.")
        elif options.orbwin_first < 0 or options.orbwin_last < options.orbwin_first:
            errors.append("The K-edge OrbWin range is invalid.")
        if options.xasloc_enabled:
            if options.xasloc_first is None or options.xasloc_last is None:
                errors.append("XASLoc is enabled; supply its localization orbital range.")
            elif options.xasloc_first < 0 or options.xasloc_last < options.xasloc_first:
                errors.append("The XASLoc range is invalid.")
        warnings.append(
            "K-edge TD-DFT is primarily suited to pre-edge features. Verify the core donor MO indices, "
            "basis set and relativistic treatment; standard TD-DFT does not describe the EXAFS region."
        )
        if options.xasloc_enabled:
            warnings.append("XASLoc localizes the specified group of core orbitals; OrbWin selects the donor orbital(s) used for excitation.")

    elif options.workflow == "L-edge XAS (ROCIS)":
        if options.absorber_index is None or not (1 <= options.absorber_index <= len(atoms)):
            errors.append("Select a valid absorbing atom (1-based atom index) for calculation metadata.")
        if options.multiplicity < 2:
            errors.append("The structured L-edge template requires an open-shell high-spin ROHF reference (multiplicity >= 2). Use Custom ORCA input for other reference states.")
        if options.rohf_nel is None or options.rohf_nel < 1:
            errors.append("Set ROHF_NEL[1] from the intended high-spin ROHF reference; it cannot be inferred safely from multiplicity alone.")
        if not _integer_list_is_valid(options.rocis_orbwin, 4):
            errors.append("ROCIS OrbWin must contain four comma-separated integers: occupied-start, occupied-end, virtual-start, virtual-end.")
        else:
            values = [int(part.strip()) for part in options.rocis_orbwin.split(",")]
            if values[0] < 0 or values[1] < values[0] or values[2] < 0 or values[3] < values[2]:
                errors.append("The ROCIS OrbWin ranges must be non-negative and ordered.")
        warnings.append(
            "The generated ROCIS template uses a high-spin ROHF reference. Verify the reference state, "
            "ROHF_NEL[1], ReferenceMult and orbital window for the actual complex."
        )
        warnings.append(
            "L-edge spectra are sensitive to core spin-orbit coupling and multiplet effects; "
            "inspect the calculated roots and ensure the selected number of roots covers the desired transitions."
        )

    elif options.workflow == "XES (SGS-DFT)":
        if options.absorber_index is None or not (1 <= options.absorber_index <= len(atoms)):
            errors.append("Select a valid emitting atom (1-based atom index) for calculation metadata.")
        if not _integer_list_is_valid(options.xes_core_orb, 2):
            errors.append("XES CoreOrb must contain two comma-separated MO indices (alpha,beta).")
        elif any(value < 0 for value in map(int, options.xes_core_orb.split(","))):
            errors.append("XES CoreOrb indices must be non-negative ORCA MO indices.")
        if not _integer_list_is_valid(options.xes_orb_op, 2, allowed={0, 1}):
            errors.append("XES OrbOp must contain two values, each 0 (alpha) or 1 (beta).")
        if options.xes_do_soc:
            if not _integer_list_is_valid(options.xes_core_orb_soc, 2):
                errors.append("XES CoreOrbSOC must contain two comma-separated MO indices (alpha,beta).")
            elif any(value < 0 for value in map(int, options.xes_core_orb_soc.split(","))):
                errors.append("XES CoreOrbSOC indices must be non-negative ORCA MO indices.")
        warnings.append(
            "SGS-DFT XES can provide mainline and valence-to-core contributions, but ORCA cautions "
            "against using SGS-DFT for spectra with complex multiplet structure, including transition-metal K-alpha/K-beta mainlines."
        )
        warnings.append(
            "CoreOrb, OrbOp and CoreOrbSOC are molecular-orbital/operator selections, not atom indices. "
            "Verify them from the ORCA orbital analysis and use an appropriate all-electron/relativistic basis treatment."
        )

    elif options.workflow == "TD-DFT":
        warnings.append("This is a valence TD-DFT input, not automatically a core-level XAS calculation.")

    elif options.workflow == "RIXS (custom input)":
        warnings.append("RIXS is retained as an advanced user-validated input workflow; no generic RIXS template is generated.")

    return errors, warnings
