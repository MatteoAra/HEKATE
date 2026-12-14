
import json
import shutil
from pathlib import Path
from datetime import datetime


class HighRespectProject:

    def __init__(self, project_dir):
        self.project_dir = Path(project_dir)
        self.config_file = self.project_dir / "project.json"
        self.structures_dir = self.project_dir / "structures"

        self.data = {}

    def create(self, name):
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.structures_dir.mkdir(parents=True, exist_ok=True)

        self.data = {
            "application": "HighRespect",
            "version": "2.0",
            "name": name,
            "created": datetime.now().isoformat(),
            "structures": {
                "initial": None,
                "final": None
            }
        }

        self.save()

    def load(self):
        if not self.config_file.exists():
            raise FileNotFoundError(
                f"Project configuration not found: {self.config_file}"
            )

        with open(self.config_file, "r", encoding="utf-8") as f:
            self.data = json.load(f)

        return self.data

    def save(self):
        self.project_dir.mkdir(parents=True, exist_ok=True)

        with open(self.config_file, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=4)

    def add_structure(self, role, source_file):

        if role not in ("initial", "final"):
            raise ValueError("Role must be initial or final.")

        source_file = Path(source_file)

        if not source_file.exists():
            raise FileNotFoundError(source_file)

        self.structures_dir.mkdir(parents=True, exist_ok=True)

        destination = self.structures_dir / (
            f"{role}{source_file.suffix.lower()}"
        )

        shutil.copy2(source_file, destination)

        self.data["structures"][role] = str(
            destination.relative_to(self.project_dir)
        )

        self.save()

        return destination

    def get_structure_path(self, role):

        relative_path = self.data["structures"].get(role)

        if relative_path is None:
            return None

        return self.project_dir / relative_path
