# CelLab: Project-Based Persistence & Live State Architecture Plan

This document serves as an actionable implementation specification for an AI coding agent to transition **CelLab** from ephemeral in-memory sessions into a **persistent, project-based simulation platform**.

---

## 1. Executive Summary & Requirements

### Current Limitations
- Simulations are tied to ephemeral sessions (`experiments/ui/<uuid>/`), created fresh each app launch.
- Automata selection is hardcoded to three global radio options; users cannot maintain multiple distinct experiments of the same automaton type.
- History buffering (`buffer_size=32`) risks losing up to 31 generations if the process exits abruptly.
- Cursor position, speed, and session state are lost upon closing or reloading the app.

### Target Architecture
1. **Project-Centric Model**: Every simulation is an independent **Project** with its own permanent directory inside a root `projects/` folder.
2. **Full Lifecycle (CRUD)**: Create, rename, switch, and delete projects directly from the Streamlit UI or Python API.
3. **Live Persistence & Zero Data Loss**: Every calculated state is immediately flushed or safely buffered to disk in the existing binary v2 format (`.bin` + `.idx`).
4. **Seamless Resume**: Closing and reopening the application restores the active project, its exact generation count, timeline cursor position, speed, and configuration.
5. **Decoupled Architecture**: Persistence and project management logic reside in modular engine/controller layers with 100% test coverage before touching UI code.

---

## 2. Directory Layout & Data Contract

### Directory Hierarchy
```text
Ai/
├── projects/                                  # Root storage directory
│   ├── .active_project                        # Plain-text file storing active project ID
│   ├── conway-glider-gun/                     # Project directory (slug)
│   │   ├── project.json                       # Project metadata & UI state
│   │   ├── metadata.json                      # Automaton definition & engine metadata
│   │   ├── chunk_000000000000.bin             # Binary state chunk (CLBCHN02)
│   │   ├── chunk_000000000000.idx             # Binary index chunk (CLBIDX02)
│   │   └── ...
│   └── brians-brain-decay-test/
│       ├── project.json
│       └── ...
```

### `project.json` Schema Specification
```json
{
  "schema_version": 1,
  "id": "conway-glider-gun",
  "name": "Conway Glider Gun",
  "automaton_slug": "game_of_life",
  "created_at": "2026-11-04T20:00:00.000000+00:00",
  "updated_at": "2026-11-04T20:15:30.000000+00:00",
  "last_accessed_at": "2026-11-04T20:15:30.000000+00:00",
  "height": 30,
  "width": 30,
  "speed": 3.0,
  "saved_cursor": 42,
  "source_description": "Editor vizual",
  "status": "paused"
}
```

---

## 3. Core Architecture & Component Flow

```mermaid
flowchart TD
    subgraph UI ["Streamlit Frontend (streamlit_app.py)"]
        Sidebar["Project Selector & CRUD Controls"]
        Canvas["Matrix Editor & Controls"]
    end

    subgraph ProjectLayer ["Project Management (cellab_ui/project_manager.py)"]
        PM["ProjectManager"]
        ActiveTrack[".active_project Tracker"]
    end

    subgraph SimulationLayer ["Controller & Engine"]
        Exp["ProjectExperiment (controller.py)"]
        Sim["Simulator (simulator.py)"]
        Hist["SimulationHistory (history.py)"]
    end

    subgraph Disk ["File System (projects/<id>/)"]
        PJSON["project.json"]
        Chunks[".bin & .idx Binary Files"]
    end

    Sidebar -->|Select / Create / Delete| PM
    PM -->|Manage Active ID| ActiveTrack
    PM -->|Load / Save Metadata| PJSON
    PM -->|Instantiate| Exp
    Exp -->|Tick / Step / Seek| Sim
    Sim -->|Immediate Flush (buffer_size=1 or flush)| Hist
    Hist -->|Write & Index| Chunks
    Exp -->|Update cursor & speed| PJSON
    Canvas -->|Render state| Exp
```

---

## 4. Step-by-Step Implementation Roadmap

```mermaid
flowchart LR
    P1["Phase 1:<br/>Project Model & Manager"] --> P2["Phase 2:<br/>Live Persistence Engine"]
    P2 --> P3["Phase 3:<br/>UI Controller Refactoring"]
    P3 --> P4["Phase 4:<br/>Streamlit UI Integration"]
    P4 --> P5["Phase 5:<br/>Validation & Test Suite"]
```

### Phase 1: Project Domain Model & Storage Manager
**Goal**: Build a standalone, testable project management backend without UI dependencies.

1. **Create [`cellab_ui/project_manager.py`](file:///mnt/FasterStorage/Ai/cellab_ui/project_manager.py)**:
   - Define `ProjectMetadata` dataclass (`id`, `name`, `automaton_slug`, `created_at`, `updated_at`, `last_accessed_at`, `height`, `width`, `speed`, `saved_cursor`, `source_description`).
   - Implement `ProjectManager` class:
     - `__init__(root_dir: Path | str = ROOT / "projects")`
     - `list_projects() -> list[ProjectMetadata]` (sorted by `last_accessed_at` desc).
     - `get_project(project_id: str) -> ProjectMetadata`
     - `create_project(name: str, automaton_slug: str, initial_grid: Grid, source_description: str, speed: float = 2.0) -> ProjectMetadata`
     - `delete_project(project_id: str) -> None` (atomic removal of directory with safety checks).
     - `update_project_state(project_id: str, cursor: int, speed: float, status: str) -> None`
     - `get_active_project_id() -> str | None`
     - `set_active_project_id(project_id: str) -> None`

2. **Slug & Sanitation Rules**:
   - Slugify project names to generate directory names (e.g., `"Forest Fire Test"` $\to$ `"forest-fire-test"`). Append random suffix if a collision occurs.
   - Enforce path-traversal safety: reject project IDs containing `..`, `/`, or `\`.

---

### Phase 2: Live Saving & Persistence Guarantees
**Goal**: Ensure no computed state is lost even if the browser closes or the Python process terminates abruptly.

1. **History Buffering Strategy**:
   - For UI projects, initialize `SimulationHistory(project_dir, definition, buffer_size=1)` **or** call `history.flush()` immediately upon every `_advance()` / `tick()`.
   - *Rationale*: A $100 \times 100$ grid is 10,000 bytes. Writing and indexing a single batch takes $< 1\text{ ms}$, eliminating crash-vulnerability without measurable performance degradation.
2. **Metadata Sync on State Changes**:
   - When `forward()`, `seek()`, `set_speed()`, or `pause()` is invoked, update `saved_cursor` and `last_accessed_at` in `project.json` using atomic write (`_atomic_json`).
3. **Graceful Teardown**:
   - Register an `atexit` handler in `ProjectManager` / `LabSession` to flush all open history handles when Python shuts down normally.

---

### Phase 3: Controller Refactoring (`cellab_ui/controller.py`)
**Goal**: Connect `Experiment` to `ProjectMetadata` and `ProjectManager`.

1. **Enhance `Experiment`**:
   - Accept `project_metadata: ProjectMetadata` and initialize its history directly inside `projects/<project_id>/`.
   - Implement `Experiment.resume(project_dir: Path) -> Experiment`:
     - Reads `project.json` and `metadata.json`.
     - Opens history via `SimulationHistory.open(project_dir)`.
     - Recreates simulator via `Simulator.from_history(history)`.
     - Restores `cursor = metadata.saved_cursor` and `speed = metadata.speed`.
2. **Refactor `LabSession`**:
   - Replace the old `self.experiments = {}` map with a reference to `ProjectManager`.
   - Methods:
     - `current_experiment -> Experiment`
     - `switch_project(project_id: str) -> Experiment`
     - `create_and_select(name, slug, grid, ...) -> Experiment`
     - `delete_current_project() -> Experiment` (switches to another project or creates default).

---

### Phase 4: Streamlit UI Integration (`streamlit_app.py`)
**Goal**: Provide an intuitive, responsive UI for project lifecycle and simulation management.

1. **Sidebar: Project Management Panel**:
   - **Active Project Selector**: Dropdown showing all projects with formatted labels: `"{name} ({automaton_name}) · {generations} pași"`.
   - **Action Buttons**:
     - `➕ Proiect nou`: Toggles a modal/form for creating a project.
     - `🗑️ Șterge`: Prompts for confirmation to delete the current project.
2. **New Project Dialog / Modal (`st.dialog` or `st.expander`)**:
   - Inputs:
     - Project Name (text input).
     - Automaton type (radio / select: Game of Life, Brian's Brain, Forest Fire).
     - Dimensions (Rows $\times$ Columns, default $20 \times 20$, max $100 \times 100$).
     - Initial State Source: "Exemplu inclus", "Aleatoare (seed)", or "Editor vizual".
   - Submit: Calls `lab.create_and_select(...)`, updates `.active_project`, and triggers `st.rerun()`.
3. **Resume Logic on Load**:
   - On initial load:
     1. Check `ProjectManager.get_active_project_id()`.
     2. If found on disk, resume it.
     3. If no active project or `projects/` is empty, automatically create a default initial project ("Primul Proiect Game of Life") so the UI is immediately ready.
4. **Visual Indicators**:
   - Display active project name, automaton badge, last saved timestamp, and total recorded generations in the header.

---

### Phase 5: Verification, Testing & Edge Cases
**Goal**: Ensure zero regressions on existing 143 tests and add complete test coverage for project persistence.

1. **New Unit Tests (`tests/test_project_manager.py`)**:
   - `test_create_project_initializes_disk_files`: Verifies `project.json`, `metadata.json`, and first chunk exist.
   - `test_list_projects_order`: Confirms sorting by `last_accessed_at`.
   - `test_delete_project_removes_tree_safely`: Asserts complete removal of folder.
   - `test_resume_project_after_simulated_restart`: Simulates closing `SimulationHistory`, reopening, stepping further, and verifying grid states match an uninterrupted run.
   - `test_corrupt_project_json_handling`: Asserts graceful recovery or error reporting if metadata is damaged.
   - `test_slug_collision_resolution`: Confirms creating two projects named "Test" produces distinct directory slugs (e.g., `test` and `test-2`).
2. **Controller Tests (`tests/test_ui_controller.py`)**:
   - Update existing controller tests to utilize temporary project directories instead of ephemeral UI folders.
3. **Regression Execution**:
   - Run `python3 -m unittest discover -s tests -v`.
   - Run `node tests/editor_interaction.mjs`.

---

## 5. Critical Technical Constraints & Edge Cases

> [!IMPORTANT]
> **Single-Writer Lock**: Only one `SimulationHistory` write handle may be open per project directory at a time. When switching projects, always call `current_experiment.history.flush()` before loading the next project.

> [!WARNING]
> **Crash-Safe Metadata Updates**: Writing `project.json` must always use an atomic replace pattern (`NamedTemporaryFile` + `replace()`), just like `_atomic_json` in `cellab/history.py`. Never use `open('w')` directly on `project.json` to prevent file corruption during sudden shutdowns.

> [!TIP]
> **Replaying vs Stepping**: When a project is resumed at `cursor < latest` (e.g. user was inspecting past generation 5 out of 20), stepping forward must navigate existing history up to generation 20 before invoking `simulator.step_binary()`, preserving the immutable past.

---

## 6. Definition of Done (Checklist for the AI)

- [ ] New module [`cellab_ui/project_manager.py`](file:///mnt/FasterStorage/Ai/cellab_ui/project_manager.py) implemented with full CRUD and atomic metadata handling.
- [ ] [`cellab_ui/controller.py`](file:///mnt/FasterStorage/Ai/cellab_ui/controller.py) updated to support project loading, live auto-flushing, and clean teardown.
- [ ] [`streamlit_app.py`](file:///mnt/FasterStorage/Ai/streamlit_app.py) updated with Project Selector, New Project modal, and Delete button.
- [ ] App automatically resumes the last active project upon launch or page refresh.
- [ ] Comprehensive unit tests added in `tests/test_project_manager.py`.
- [ ] All 143+ tests pass without errors.
- [ ] No regression in the terminal CLI ([`demo.py`](file:///mnt/FasterStorage/Ai/demo.py)) or core library ([`cellab/`](file:///mnt/FasterStorage/Ai/cellab)).
