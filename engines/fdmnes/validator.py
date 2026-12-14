def validate_fdmnes_options(atoms, options):
    errors, warnings = [], []
    if not all(bool(x) for x in atoms.pbc):
        errors.append("FDMNES Crystal input currently requires a fully 3D-periodic structure. Slabs/surfaces require the dedicated FDMNES Surface block, which is not generated yet.")
    if not atoms.cell.any() or abs(float(atoms.cell.volume)) < 1e-8:
        errors.append("The periodic structure must have a non-zero unit-cell volume.")
    if not options.absorber_indices:
        errors.append("Select at least one absorbing atom (indices are 1-based).")
    for index in options.absorber_indices:
        if index < 1 or index > len(atoms):
            errors.append(f"Absorbing atom index {index} is outside the structure (1–{len(atoms)}).")
    if options.edge not in {"K", "L1", "L2", "L3", "L23"}:
        errors.append("Unsupported edge selection.")
    if options.radius <= 0:
        errors.append("Cluster radius must be positive.")
    if options.energy_step <= 0 or options.energy_max <= options.energy_min:
        errors.append("Energy range must increase and energy step must be positive.")
    if len(set(options.absorber_indices)) != len(options.absorber_indices):
        errors.append("Absorbing atom indices must be unique.")
    if options.edge in {"L2", "L3", "L23"}:
        warnings.append("Check the selected edge and relativistic treatment against the target FDMNES version and the scientific system.")
    return errors, warnings
