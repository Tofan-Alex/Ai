"""Pornește cu: python -m streamlit run streamlit_app.py."""

from html import escape
import time

import streamlit as st

from cellab_ui.controller import AUTOMATA, MAX_SIDE, MAX_SPEED, MAX_DISPLAY_FPS, ROOT, LabSession, definition_for, example_grid, random_grid
from cellab_ui.presentation import label, legend_html, rule_descriptions, stats_html
from cellab_ui.canvas import render_matrix
from cellab_ui.navigation import render_history
from cellab_ui.editor import render_editor
from cellab_ui.experiment_page import open_experiment, render_experiment_page
from cellab_ui.custom_automata import definition_input, render_definition_tools
from cellab_ml.common import fingerprint

st.set_page_config(page_title="CelLab · Experiment NN" if st.session_state.get("active_screen") == "experiment"
                   else "CelLab · Automate celulare", page_icon="🟩", layout="wide")
st.markdown(f"<style>{(ROOT / 'cellab_ui' / 'style.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

if "lab" in st.session_state and not isinstance(st.session_state.lab, LabSession):
    # O instanță rămasă dinaintea reîncărcării modulului păstrează metodele vechi.
    st.session_state.lab.close()
    del st.session_state["lab"]
if "lab" not in st.session_state:
    st.session_state.lab = LabSession()
lab = st.session_state.lab


def action(operation, *args):
    """Callback-urile preced randarea și nu sunt confundate cu tick-uri."""
    st.session_state.skip_tick = True
    try:
        operation(*args)
    except (ValueError, OSError, RuntimeError) as error:
        lab.active.running = False
        st.session_state.ui_error = str(error)


def toggle_running():
    action(lab.active.pause if lab.active.running else lab.active.start)


def change_speed(key):
    action(lab.active.set_speed, st.session_state[key])
    lab.active._ui_next_draw = 0.


def change_display_fps(key):
    action(lab.active.set_display_fps, st.session_state[key])
    lab.active._ui_next_draw = 0.


def previous_generation():
    # Read the cursor at event time, rather than capturing an old render's step.
    action(lab.active.seek, max(0, lab.active.cursor - 1))


def simulator_preset(key):
    speed, fps = {"Lentă": (1., 5), "Medie": (8., 15), "Foarte rapidă": (50., 30)}[st.session_state[key]]
    action(lab.active.set_speed, speed)
    action(lab.active.set_display_fps, fps)
    lab.active._ui_next_draw = 0.
    st.session_state[speed_key] = speed
    st.session_state[fps_key] = fps


def change_history(key):
    generation = int(st.session_state[key])
    if generation != lab.active.cursor:
        action(lab.active.seek, generation)


def dismiss_new_project():
    st.session_state.new_project_open = False


@st.dialog("Proiect nou", width="large", on_dismiss=dismiss_new_project)
def new_project_dialog():
    name = st.text_input("Numele proiectului", value="Experiment nou", max_chars=120)
    types = {**AUTOMATA, "custom": "Personalizat (JSON)"}
    new_slug = st.selectbox("Tipul automatului", list(types), format_func=types.get)
    definition = (definition_input(st, key="new_custom_definition", initial=definition_for("game_of_life"))
                  if new_slug == "custom" else definition_for(new_slug))
    if definition is None:
        if st.button("Anulează"):
            dismiss_new_project()
            st.rerun()
        return
    sources = ["Aleatoare", "Editor vizual"] if new_slug == "custom" else ["Exemplu inclus", "Aleatoare", "Editor vizual"]
    source = st.radio("Configurație de pornire", sources, horizontal=True)
    height = width = 20
    seed, density, fire = 42, .65 if new_slug == "forest_fire" else .25, .02
    original = False
    if source == "Editor vizual":
        editor_scope = f"new_{new_slug}_{fingerprint(definition)[:12]}" if new_slug == "custom" else f"new_{new_slug}"
        grid = render_editor(new_slug, definition, scope=editor_scope)
        height, width = len(grid), len(grid[0])
    else:
        cols = st.columns(2)
        height = cols[0].number_input("Linii", 1, MAX_SIDE, 20, key="new_rows")
        width = cols[1].number_input("Coloane", 1, MAX_SIDE, 20, key="new_columns")
        if source == "Aleatoare":
            seed = st.number_input("Seed", 0, 2**31 - 1, 42, key="new_seed")
            density_label = ("Copaci (%)" if new_slug == "forest_fire" else
                             "Celule în celelalte stări (%)" if new_slug == "custom" else "Celule active (%)")
            density = st.slider(density_label,
                                0, 100, 65 if new_slug == "forest_fire" else 25) / 100
            if new_slug == "forest_fire":
                fire = st.slider("Foc inițial (%)", 0, 100, 2) / 100
    if st.button("Creează proiectul", type="primary"):
        try:
            if source == "Exemplu inclus":
                grid = example_grid(new_slug, int(height), int(width))
            elif source == "Aleatoare":
                grid = random_grid(new_slug, int(height), int(width), int(seed), density, fire, definition=definition)
            experiment = lab.create_and_select(name, new_slug, grid, source, definition=definition)
            experiment.save_settings({"source": source, "rows": height, "columns": width,
                                      "seed": seed, "density": round(density * 100), "fire": round(fire * 100),
                                      "original": original})
            if source == "Editor vizual":
                experiment.save_editor(st.session_state[f"{editor_scope}_matrix_draft"])
            st.session_state.pending_project = experiment.project_id
            st.session_state.new_project_open = False
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Proiectul nu a putut fi creat: {error}")
        else:
            st.rerun()
    if st.button("Anulează"):
        dismiss_new_project()
        st.rerun()


st.markdown(
    '<div class="brand"><div class="brand-mark">' + '<i></i>' * 9 + '</div><h1>CelLab</h1></div>',
    unsafe_allow_html=True,
)

try:
    experiment = lab.active
except (OSError, ValueError, RuntimeError) as error:
    st.error(f"Proiectul nu poate fi încărcat: {error}")
    if st.button("Creează un proiect nou"):
        st.session_state.new_project_open = True
    if st.session_state.get("new_project_open", False):
        new_project_dialog()
    st.stop()

with st.sidebar:
    st.markdown("### Proiecte")
    projects = lab.manager.list_projects()
    for message in lab.startup_errors:
        st.warning(message)
    for message in lab.manager.errors:
        st.warning(message)
    project_labels = {item.id: f"{item.name} · {item.automaton_name or AUTOMATA.get(item.automaton_slug, 'Personalizat')}" for item in projects}
    if "pending_project" in st.session_state:
        st.session_state.project_selector = st.session_state.pop("pending_project")
    if st.session_state.get("project_selector") not in project_labels:
        st.session_state.project_selector = lab.active_id
    selected = st.selectbox("Proiect activ", list(project_labels), format_func=project_labels.get, key="project_selector")
    if selected != lab.active_id:
        try:
            experiment = lab.switch_project(selected)
        except (OSError, ValueError, RuntimeError) as error:
            st.error(f"Proiectul nu poate fi deschis: {error}")
            st.stop()
    if st.button("Proiect nou", icon=":material/add:", use_container_width=True):
        action(lab.active.pause)
        st.session_state.new_project_open = True
    if st.session_state.get("new_project_open", False):
        new_project_dialog()
    with st.expander("Administrare proiect"):
        with st.form(f"rename_{lab.active_id}"):
            name = st.text_input("Nume", value=experiment.metadata.name, max_chars=120)
            rename = st.form_submit_button("Redenumește")
        if rename:
            try:
                lab.rename_current(name)
                st.rerun()
            except (OSError, ValueError) as error:
                st.error(str(error))
        confirm = st.checkbox("Confirm ștergerea proiectului", key=f"delete_confirm_{lab.active_id}")
        if st.button("Șterge proiectul", disabled=not confirm):
            try:
                target = lab.delete_current_project()
                st.session_state.pending_project = lab.active_id
                st.session_state.project_notice = f"Proiectul a fost mutat în {target}. Poate fi recuperat din acest director."
                st.rerun()
            except (OSError, ValueError, RuntimeError) as error:
                st.error(str(error))

experiment = lab.active
slug = experiment.slug
scope = experiment.project_id
if notice := st.session_state.pop("project_notice", None):
    st.info(notice)
if experiment.cleanup_warning:
    st.warning(experiment.cleanup_warning)

if st.session_state.get("active_screen") == "experiment":
    if error := st.session_state.pop("ui_error", None):
        st.error(f"Operația nu a putut fi încheiată: {error}")
    render_experiment_page(experiment)
    st.stop()

heading, experiment_link = st.columns([3, 1], vertical_alignment="center")
heading.subheader(experiment.metadata.name)
experiment_link.button("Experiment NN", icon=":material/science:", key="open_experiment",
                       on_click=action, args=(open_experiment, experiment), width="stretch")
render_definition_tools(st, experiment)

# Rehidratează explicit cheile: Streamlit elimină widgeturile automatelor ascunse.
prefix = f"{scope}_{experiment.metadata.active_run}_{experiment.revision}"
speed_key = f"{prefix}_speed"
if experiment.speed > MAX_SPEED:
    experiment.set_speed(MAX_SPEED)
fps_key = f"{prefix}_display_fps"

with st.sidebar:
    st.markdown("### Configurație inițială")
    st.caption("Pregătește matricea, apoi aplică noua configurație.")
    settings = experiment.metadata.settings
    # Preferințele formularului sunt rehidratate și după refresh/schimbare proiect.
    for suffix, default in (("source", "Aleatoare" if slug == "custom" else "Exemplu inclus"), ("original", False), ("rows", 20),
                            ("columns", 20), ("seed", 42), ("density", 65 if slug == "forest_fire" else 25), ("fire", 2)):
        st.session_state.setdefault(f"{scope}_{suffix}", settings.get(suffix, default))
    source_key = f"{scope}_source"
    if st.session_state.get(source_key) == "Fișier JSON":
        st.session_state[source_key] = "Editor vizual"
    sources = ["Aleatoare", "Editor vizual"] if slug == "custom" else ["Exemplu inclus", "Aleatoare", "Editor vizual"]
    if st.session_state[source_key] not in sources:
        st.session_state[source_key] = sources[0]
    source = st.radio("Sursă", sources, key=source_key)
    if source == "Editor vizual":
        manual_grid = render_editor(slug, experiment.definition, scope=scope,
                                    saved_draft=experiment.metadata.editor_draft, on_save=experiment.save_editor)
        submitted = st.button("Aplică configurația", type="primary", use_container_width=True)
    else:
        with st.container():
            original = False
            height = width = 20
            density = .65 if slug == "forest_fire" else .25
            fire_density = .02
            seed = 42
            if source == "Exemplu inclus":
                original = st.checkbox("Folosește dimensiunea originală (5 × 5)", key=f"{scope}_original")
            dimensions = st.columns(2)
            height = dimensions[0].number_input("Linii", 1, MAX_SIDE, key=f"{scope}_rows")
            width = dimensions[1].number_input("Coloane", 1, MAX_SIDE, key=f"{scope}_columns")
            if source == "Aleatoare":
                seed = st.number_input("Seed", 0, 2**31 - 1, key=f"{scope}_seed", help="Același seed și aceleași proporții reproduc matricea.")
                density_label = ("Copaci (%)" if slug == "forest_fire" else
                                 "Celule în celelalte stări (%)" if slug == "custom" else "Celule active (%)")
                density = st.slider(density_label, 0, 100, key=f"{scope}_density") / 100
                if slug == "forest_fire":
                    fire_density = st.slider("Foc inițial (%)", 0, 100, key=f"{scope}_fire") / 100
            submitted = st.button("Aplică configurația", type="primary", use_container_width=True)
    saved_settings = {suffix: st.session_state.get(f"{scope}_{suffix}", settings.get(suffix))
                      for suffix in ("source", "original", "rows", "columns", "seed", "density", "fire")}
    if saved_settings != experiment.metadata.settings:
        experiment.save_settings(saved_settings)
    if submitted:
        try:
            if source == "Exemplu inclus":
                grid = example_grid(slug) if original else example_grid(slug, int(height), int(width))
                description = "Exemplu original" if original else f"Exemplu centrat · {height} × {width}"
            elif source == "Aleatoare":
                grid = random_grid(slug, int(height), int(width), int(seed), density, fire_density, definition=experiment.definition)
                description = f"Aleatoare · seed {seed}"
            else:
                grid = manual_grid
                description = "Editor vizual"
            experiment.replace(grid, description)
            st.session_state.config_success = True
        except (ValueError, OSError, RuntimeError) as error:
            st.error(f"Configurația nu a fost aplicată: {error}")
        else:
            st.rerun()

if st.session_state.pop("config_success", False):
    st.success("Configurația a fost aplicată. Simularea pornește de la pasul 0.")

# Închiderea acestei liste peste fragment distinge primul apel (rerulare completă)
# de tick-urile ulterioare. Nu depindem de API-uri interne Streamlit.
first_draw = [True]


@st.fragment(run_every=1 / MAX_DISPLAY_FPS)
def simulation_panel():
    skip = st.session_state.pop("skip_tick", False)
    now = time.monotonic()
    if not first_draw[0] and not skip and now >= getattr(experiment, '_ui_next_draw', 0.):
        try:
            experiment.tick()
            experiment._ui_next_draw = now + 1 / min(experiment.speed, experiment.display_fps)
        except (ValueError, OSError, RuntimeError) as error:
            experiment.running = False
            st.session_state.ui_error = str(error)
    first_draw[0] = False

    error = st.session_state.pop("ui_error", None)
    if error:
        st.error(f"Operația nu a putut fi încheiată: {error}")
    st.caption(f"{experiment.definition.name} · {experiment.latest} generații calculate · Salvat: {experiment.metadata.updated_at}")
    state = experiment.displayed
    with st.container(border=True, key="simulation"):
        st.markdown(
            '<div class="matrix-header"><span class="matrix-heading">Matricea simulării</span>'
            f'<div class="matrix-meta"><span>Pasul {experiment.cursor}</span><span>{state.height} × {state.width}</span>'
            f'<span class="pill">{escape(experiment.status)}</span></div></div>'
            + legend_html(experiment.definition),
            unsafe_allow_html=True,
        )
        render_matrix(state, experiment.definition, experiment.cursor, key=f'{prefix}_canvas')
        controls = st.columns(4)
        controls[0].button("Pauză" if experiment.running else "Pornește", icon=":material/pause:" if experiment.running else ":material/play_arrow:", type="primary", on_click=toggle_running, disabled=not experiment.running and not experiment.can_forward, use_container_width=True)
        controls[1].button("Pas înapoi", icon=":material/skip_previous:", on_click=previous_generation, disabled=experiment.running or experiment.cursor == 0, use_container_width=True)
        controls[2].button("Pas înainte", icon=":material/skip_next:", on_click=action, args=(experiment.forward,), disabled=experiment.running or not experiment.can_forward, use_container_width=True)
        controls[3].button("Resetare", icon=":material/restart_alt:", on_click=action, args=(experiment.reset,), use_container_width=True)

        st.slider("Viteză (pași/s)", .5, MAX_SPEED, value=experiment.speed, step=.5, key=speed_key, on_change=change_speed, args=(speed_key,))
        st.slider("Afișare (cadre/s)", 1, MAX_DISPLAY_FPS, value=experiment.display_fps, key=fps_key, on_change=change_display_fps, args=(fps_key,))
        preset_key = f"{scope}_playback_preset"
        st.radio("Preset de redare", ["Lentă", "Medie", "Foarte rapidă"], horizontal=True,
                 key=preset_key, index=None, on_change=simulator_preset, args=(preset_key,),
                 help="Alege un preset, apoi apasă Pornește. Poți ajusta separat cursoarele de viteză și afișare.")

        if experiment.latest:
            render_history(experiment, key=f"{scope}_{experiment.metadata.active_run}_history_cursor")
        else:
            st.caption("Istoric · pasul 0. Calculează primul pas pentru a naviga între generații.")
        if experiment.is_empty:
            st.caption("Simularea s-a încheiat: matricea este goală. Poți explora istoricul sau reseta configurația.")

    st.markdown(stats_html(experiment), unsafe_allow_html=True)
    st.caption(f"{experiment.source} · Pas afișat: {experiment.cursor} · Ultimul pas calculat: {experiment.latest}")
    cycle = experiment.history.cycle
    if cycle is not None:
        if cycle.period == 1:
            st.caption(f"Configurație stabilă din generația {cycle.start_generation}.")
        else:
            st.caption(f"Ciclu detectat · perioadă {cycle.period} · început la generația {cycle.start_generation}. Simularea poate continua.")


simulation_panel()

with st.expander("Regulile automatului și cum funcționează"):
    definition = experiment.definition
    st.markdown("\n\n".join(f"- {description}" for description in rule_descriptions(definition)))
    boundary = "Margini periodice (wrap)." if definition.boundary.type == "wrap" else f"Margini fixe; în exterior: {label(definition.boundary.outside_state)}."
    st.caption(f"Vecinătate {definition.neighborhood.type.capitalize()}, rază {definition.neighborhood.radius}. {boundary}")
    st.caption("Un pas actualizează simultan toate celulele. În istoric, pasul înainte redă mai întâi generațiile existente și apoi calculează altele noi.")
    if slug == "forest_fire":
        st.caption("Propagare deterministă: fără regenerarea copacilor sau aprindere spontană.")
