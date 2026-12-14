import json
from pathlib import Path
from platformdirs import user_config_dir

APP_CONFIG_DIR = Path(user_config_dir("HighRespect", "HighRespect"))
PROFILE_FILE = APP_CONFIG_DIR / "execution_profiles.json"


def load_profiles():
    if not PROFILE_FILE.exists():
        return []
    try:
        data = json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
        return data.get("profiles", [])
    except (OSError, json.JSONDecodeError):
        return []


def save_profiles(profiles):
    APP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    temporary = PROFILE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps({"profiles": profiles}, indent=2), encoding="utf-8")
    temporary.replace(PROFILE_FILE)


def make_profile(name, backend, software, executable="", module_command="", working_directory="",
                 scheduler="None", partition="", account="", extra_setup="", platform="Auto", version="", scheduler_tasks=1, host="", username="", port=22, remote_directory=""):
    if not name.strip():
        raise ValueError("Profile name cannot be empty.")
    if backend not in {"Local", "SSH", "HPC"}:
        raise ValueError("Backend must be Local, SSH or HPC.")
    if scheduler not in {"None", "Slurm", "PBS"}:
        raise ValueError("Scheduler must be None, Slurm or PBS.")
    return {
        "name": name.strip(), "backend": backend, "software": software,
        "executable": executable.strip(), "module_command": module_command.strip(),
        "working_directory": working_directory.strip(), "scheduler": scheduler,
        "partition": partition.strip(), "account": account.strip(),
        "extra_setup": extra_setup.strip(), "platform": platform, "version": version.strip(),
        "scheduler_tasks": int(scheduler_tasks), "host": host.strip(),
        "username": username.strip(), "port": int(port),
        "remote_directory": remote_directory.strip()
    }
