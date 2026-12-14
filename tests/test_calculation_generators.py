import pytest
from ase import Atoms

from engines.fdmnes.input_generator import FDMNESInputOptions, generate_fdmnes_input, render_fdmnes_input
from engines.orca.input_generator import ORCAInputOptions, generate_orca_input, render_orca_input
from execution.script_generator import generate_slurm_script


def test_fdmnes_crystal_input_and_control_file(tmp_path):
    atoms = Atoms("Cu2", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]],
                  cell=[3.6, 3.6, 3.6], pbc=True)
    out = generate_fdmnes_input(atoms, tmp_path, FDMNESInputOptions([1], edge="K"))
    text = out.read_text()
    assert "Crystal" in text
    assert "Absorber\n  1" in text
    assert "Convolution" in text and text.rstrip().endswith("End")
    assert (tmp_path / "fdmfile.txt").read_text() == "1\nfdmnes.inp\n"


def test_fdmnes_rejects_nonperiodic(tmp_path):
    atoms = Atoms("Cu", positions=[[0, 0, 0]])
    with pytest.raises(ValueError, match="3D-periodic"):
        render_fdmnes_input(atoms, FDMNESInputOptions([1]))


def test_orca_xyz_cluster_input(tmp_path):
    atoms = Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]])
    path = generate_orca_input(atoms, tmp_path, ORCAInputOptions())
    text = path.read_text()
    assert "! PBE0 def2-SVP TightSCF" in text
    assert "* xyz 0 1" in text
    assert (tmp_path / "cluster.xyz").exists()


def test_orca_k_edge_requires_user_orbital_information():
    atoms = Atoms("Fe", positions=[[0, 0, 0]])
    options = ORCAInputOptions(workflow="K-edge XAS (TD-DFT)", absorber_index=1)
    with pytest.raises(ValueError, match="OrbWin donor-orbital range"):
        render_orca_input(atoms, options)


def test_orca_k_edge_generates_separate_orbwin_and_optional_xasloc():
    atoms = Atoms("Fe", positions=[[0, 0, 0]])
    options = ORCAInputOptions(
        workflow="K-edge XAS (TD-DFT)", absorber_index=1,
        orbwin_first=15, orbwin_last=15,
        xasloc_enabled=True, xasloc_first=15, xasloc_last=18,
    )
    text = render_orca_input(atoms, options)
    assert "XASLoc[0] = 15,18" in text
    assert "OrbWin[0] = 15,15,-1,-1" in text
    assert "# Selected absorber atom (1-based cluster index): 1" in text


def test_orca_l_edge_generates_documented_rocis_high_spin_template():
    atoms = Atoms("Fe", positions=[[0, 0, 0]])
    options = ORCAInputOptions(
        workflow="L-edge XAS (ROCIS)", multiplicity=5, absorber_index=1,
        rohf_nel=4, rocis_orbwin="6,8,0,2000", nroots=50,
    )
    text = render_orca_input(atoms, options)
    assert "HFTyp ROHF" in text
    assert "ROHF_CASE HIGHSPIN" in text
    assert "ROHF_NEL[1] 4" in text
    assert "DoGenROCIS true" in text
    assert "ReferenceMult 5" in text
    assert "OrbWin 6,8,0,2000" in text
    assert "DoSOC true" in text
    assert "DoHigherMult true" in text and "DoLowerMult true" in text


def test_orca_l_edge_rejects_missing_rohf_reference_information():
    atoms = Atoms("Fe", positions=[[0, 0, 0]])
    options = ORCAInputOptions(workflow="L-edge XAS (ROCIS)", multiplicity=5, absorber_index=1)
    with pytest.raises(ValueError, match=r"ROHF_NEL\[1\]"):
        render_orca_input(atoms, options)


def test_orca_xes_generates_sgs_dft_block():
    atoms = Atoms("Fe", positions=[[0, 0, 0]])
    options = ORCAInputOptions(workflow="XES (SGS-DFT)", absorber_index=1,
                              xes_core_orb="0,0", xes_core_orb_soc="0,1")
    text = render_orca_input(atoms, options)
    assert "%xes" in text
    assert "CoreOrb 0,0" in text
    assert "OrbOp 0,1" in text
    assert "CoreOrbSOC 0,1" in text
    assert "DoSOC true" in text
    assert "DoDipoleLength true" in text
    assert "DoFullSemiclassical true" in text
    assert "DoXAS true" not in text


def test_orca_xes_can_request_xas_too():
    atoms = Atoms("Fe", positions=[[0, 0, 0]])
    options = ORCAInputOptions(workflow="XES (SGS-DFT)", absorber_index=1,
                              xes_core_orb="0,0", xes_core_orb_soc="0,1", xes_do_xas=True)
    assert "DoXAS true" in render_orca_input(atoms, options)


def test_slurm_script_generation(tmp_path):
    settings = {"executable": "orca", "engine_module_command": "module load orca/6.1.1",
                "partition": "compute", "account": "abc", "time": "02:30:00",
                "orca_nprocs": 8}
    path = generate_slurm_script(tmp_path, "ORCA", settings)
    text = path.read_text()
    assert "#SBATCH --partition=compute" in text
    assert "#SBATCH --account=abc" in text
    assert "#SBATCH --cpus-per-task=8" in text
    assert "module load orca/6.1.1" in text
    assert "orca orca.inp" in text


def test_fdmnes_slurm_uses_mpi_task_count(tmp_path):
    settings = {"executable": "srun fdmnes", "time": "01:00:00", "tasks": 32}
    path = generate_slurm_script(tmp_path, "FDMNES", settings)
    text = path.read_text()
    assert "#SBATCH --ntasks=32" in text
    assert "srun fdmnes" in text


def test_orca_tddft_optional_frequency_and_population():
    atoms = Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]])
    options = ORCAInputOptions(workflow="TD-DFT", frequency=True, excited_population=True)
    text = render_orca_input(atoms, options)
    assert "TightSCF Freq" in text
    assert "UPOP true" in text


def test_orca_slurm_generates_and_runs_mapspc_after_orca(tmp_path):
    settings = {
        "executable": "orca",
        "orca_nprocs": 4,
        "orca_mapspc_enabled": True,
        "orca_mapspc_executable": "/opt/orca_6_1/orca_mapspc",
        "orca_mapspc_type": "ABSQ",
        "orca_mapspc_energy_min": 7000,
        "orca_mapspc_energy_max": 17150,
        "orca_mapspc_broadening": 1.5,
        "orca_mapspc_points": 1500,
    }
    submit = generate_slurm_script(tmp_path, "ORCA", settings)
    submit_text = submit.read_text()
    post = tmp_path / "run_orca_mapspc.sh"
    post_text = post.read_text()

    assert post.exists()
    assert post.stat().st_mode & 0o111
    assert submit_text.index("#SBATCH --cpus-per-task=4") < submit_text.index("set -euo pipefail")
    assert submit_text.index("orca orca.inp") < submit_text.index("bash run_orca_mapspc.sh")
    assert "orca_mapspc orca.out ABSQ -eV -x07000 -x117150 -w1.5 -n1500" in post_text
    assert "[[ ! -f orca.out ]]" in post_text


def test_orca_slurm_can_disable_mapspc_postprocessing(tmp_path):
    settings = {"executable": "orca", "orca_mapspc_enabled": False}
    submit = generate_slurm_script(tmp_path, "ORCA", settings)
    assert "run_orca_mapspc.sh" not in submit.read_text()
    assert not (tmp_path / "run_orca_mapspc.sh").exists()
