"""Proiecte locale, identități stabile și metadate publicate atomic.

Contract: o singură sesiune/scriitor. Ștergerea mută proiectul în .trash.
Istoricul binar este sursa de adevăr pentru generațiile confirmate.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
from uuid import uuid4

from cellab import Simulator, automaton_to_dict
from cellab.history import _atomic_json, _atomic_write, _read_json
from .durable_history import DurableHistory


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def valid_id(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise ValueError("Identificator de proiect/rulare invalid.")
    return value


def valid_name(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 120:
        raise ValueError("Numele trebuie să conțină între 1 și 120 de caractere.")
    return value.strip()


@dataclass
class ProjectMetadata:
    id: str
    name: str
    automaton_slug: str
    active_run: str
    created_at: str
    updated_at: str
    last_accessed_at: str
    height: int
    width: int
    speed: float = 2.0
    display_fps: int = 10
    saved_cursor: int = 0
    latest: int = 0
    source_description: str = "Exemplu inclus"
    status: str = "paused"
    settings: dict = field(default_factory=dict)
    editor_draft: dict | None = None
    schema_version: int = 1
    automaton_name: str | None = None


class ProjectManager:
    def __init__(self, root_dir=None):
        from .controller import ROOT
        self.root = Path(root_dir if root_dir is not None else ROOT / "projects").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.errors = []

    def project_path(self, project_id):
        path = self.root / valid_id(project_id)
        if path.resolve().parent != self.root or path.is_symlink():
            raise ValueError("Directorul proiectului este în afara spațiului de stocare.")
        return path

    def run_path(self, project_id, run_id):
        parent = self.project_path(project_id) / "runs"
        path = parent / valid_id(run_id)
        if (parent.resolve() != parent or path.resolve() != path or
                parent.is_symlink() or path.is_symlink()):
            raise ValueError("Director de rulare invalid.")
        return path

    def get_project(self, project_id):
        from .controller import AUTOMATA, MAX_SIDE, MAX_SPEED, LEGACY_MAX_SPEED, MAX_DISPLAY_FPS
        data = _read_json(self.project_path(project_id) / "project.json")
        try:
            metadata = ProjectMetadata(**data)
            valid_id(metadata.id)
            valid_id(metadata.active_run)
            valid_name(metadata.name)
            if (metadata.id != project_id or metadata.schema_version != 1 or
                    metadata.automaton_slug not in (*AUTOMATA, "custom") or
                    metadata.automaton_name is not None and not isinstance(metadata.automaton_name, str) or
                    any(type(x) is not int or not 1 <= x <= MAX_SIDE for x in (metadata.height, metadata.width)) or
                    type(metadata.speed) not in (int, float) or not .5 <= metadata.speed <= LEGACY_MAX_SPEED or
                    type(metadata.display_fps) is not int or not 1 <= metadata.display_fps <= MAX_DISPLAY_FPS or
                    type(metadata.saved_cursor) is not int or metadata.saved_cursor < 0 or
                    type(metadata.latest) is not int or metadata.latest < 0 or
                    metadata.status not in ("paused", "running") or
                    not isinstance(metadata.settings, dict) or
                    metadata.editor_draft is not None and not isinstance(metadata.editor_draft, dict)):
                raise ValueError("Câmpuri invalide.")
            for value in (metadata.created_at, metadata.updated_at, metadata.last_accessed_at):
                datetime.fromisoformat(value)
            settings = metadata.settings
            if "source" in settings and settings["source"] not in ("Exemplu inclus", "Aleatoare", "Editor vizual"):
                raise ValueError("Sursa configurației este invalidă.")
            for key, low, high in (("rows", 1, MAX_SIDE), ("columns", 1, MAX_SIDE),
                                   ("seed", 0, 2**31 - 1), ("density", 0, 100), ("fire", 0, 100)):
                if key in settings and (type(settings[key]) is not int or not low <= settings[key] <= high):
                    raise ValueError(f"Preferință invalidă: {key}.")
            if "original" in settings and type(settings["original"]) is not bool:
                raise ValueError("Preferința dimensiunii originale este invalidă.")
            # Proiectele salvate înaintea reducerii limitei rămân accesibile.
            metadata.speed = min(metadata.speed, MAX_SPEED)
            return metadata
        except (TypeError, ValueError) as error:
            raise ValueError(f"Proiectul {project_id} are metadate invalide: {error}") from error

    def save(self, metadata):
        metadata.updated_at = timestamp()
        _atomic_json(self.project_path(metadata.id) / "project.json", asdict(metadata))

    def list_projects(self):
        self.errors = []
        projects = []
        for path in self.root.iterdir():
            if path.name.startswith(".") or not path.is_dir():
                continue
            try:
                projects.append(self.get_project(path.name))
            except (ValueError, OSError) as error:
                self.errors.append(str(error))
        return sorted(projects, key=lambda item: item.last_accessed_at, reverse=True)

    def create_project(self, name, automaton_slug, initial_grid, source_description="Exemplu inclus", speed=2.0, *, definition=None):
        from .controller import checked_state, definition_for, MAX_SPEED
        name = valid_name(name)
        if automaton_slug == "custom":
            if definition is None:
                raise ValueError("Definiția automatului personalizat este obligatorie.")
            automaton_to_dict(definition)
        else:
            builtin = definition_for(automaton_slug)
            if definition is not None and definition != builtin:
                raise ValueError("Regulile personalizate necesită un proiect personalizat.")
            definition = builtin
        state = checked_state(definition, initial_grid)
        if type(speed) not in (int, float) or not .5 <= speed <= MAX_SPEED:
            raise ValueError("Viteză invalidă.")
        project_id, run_id = uuid4().hex, uuid4().hex
        stage = self.root / f".creating_{project_id}"
        history = DurableHistory(stage / "runs" / run_id, definition, buffer_size=32)
        try:
            Simulator(definition, state, history)
            history.flush()
        finally:
            history.close()
        now = timestamp()
        metadata = ProjectMetadata(project_id, name, automaton_slug, run_id, now, now, now,
                                   state.height, state.width, speed=float(speed), source_description=source_description)
        metadata.automaton_name = definition.name
        self.save_run_file(history.directory, metadata)
        _atomic_json(stage / "project.json", asdict(metadata))
        stage.replace(self.project_path(project_id))
        return metadata

    @staticmethod
    def save_run_file(directory, metadata):
        path = Path(directory) / "run.json"
        created_at = _read_json(path)["created_at"] if path.exists() else timestamp()
        _atomic_json(path, {
            "id": metadata.active_run, "created_at": created_at,
            "source_description": metadata.source_description, "saved_cursor": metadata.saved_cursor,
            "latest": metadata.latest, "speed": metadata.speed,
            "display_fps": metadata.display_fps,
        })

    def rename_project(self, project_id, name):
        metadata = self.get_project(project_id)
        metadata.name = valid_name(name)
        self.save(metadata)
        return metadata

    def delete_project(self, project_id):
        path = self.project_path(project_id)
        self.get_project(project_id)
        was_active = self.get_active_project_id() == project_id
        trash = self.root / ".trash"
        if trash.is_symlink() or trash.resolve() != trash:
            raise ValueError("Director de recuperare invalid.")
        trash.mkdir(exist_ok=True)
        target = trash / f"{project_id}_{uuid4().hex}"
        path.replace(target)
        if was_active:
            (self.root / ".active_project").unlink(missing_ok=True)
        return target

    def get_active_project_id(self):
        try:
            project_id = (self.root / ".active_project").read_text(encoding="utf-8").strip()
            self.get_project(project_id)
            return project_id
        except (OSError, ValueError):
            return None

    def set_active_project_id(self, project_id):
        self.get_project(project_id)
        _atomic_write(self.root / ".active_project", project_id.encode("ascii"))

    def discard_obsolete_histories(self, project_id):
        """După publicarea noii configurații, elimină doar istoricile înlocuite.

        Pointerul activ este recitit de pe disc. Nu ștergem niciodată istoricul
        activ și nici directoare din afara proiectului validat.
        """
        active = self.get_project(project_id).active_run
        for path in self.project_path(project_id).joinpath("runs").iterdir():
            if path.name == active:
                continue
            target = self.run_path(project_id, path.name)
            if target.is_dir():
                shutil.rmtree(target)
