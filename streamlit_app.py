"""Pornește cu: python -m streamlit run streamlit_app.py."""

from html import escape

import streamlit as st

from cellab_ui.controller import AUTOMATA, MAX_SIDE, ROOT, LabSession, example_grid, random_grid
from cellab_ui.presentation import label, legend_html, matrix_html, rule_descriptions, stats_html
from cellab_ui.editor import render_editor

st.set_page_config(page_title="CelLab · Automate celulare", page_icon="🟩", layout="wide")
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
    was_running = lab.active.running
    revision = lab.active.revision
    try:
        operation(*args)
    except (ValueError, OSError, RuntimeError) as error:
        lab.active.running = False
        st.session_state.ui_error = str(error)
    if was_running != lab.active.running or revision != lab.active.revision:
        st.session_state.refresh_scheduler = True


def toggle_running():
    action(lab.active.pause if lab.active.running else lab.active.start)


def change_speed(key):
    action(lab.active.set_speed, st.session_state[key])
    if lab.active.running:
        st.session_state.refresh_scheduler = True


def change_history(key):
    generation = int(st.session_state[key])
    if generation != lab.active.cursor:
        action(lab.active.seek, generation)


st.markdown(
    '<div class="brand"><div class="brand-mark">' + '<i></i>' * 9 + '</div><h1>CelLab</h1></div>',
    unsafe_allow_html=True,
)

slug = st.radio("Alege automatul", list(AUTOMATA), format_func=AUTOMATA.get, horizontal=True, key="automaton")
try:
    experiment = lab.select(slug)
except (OSError, ValueError) as error:
    st.error(f"Automatul nu poate fi încărcat: {error}")
    st.stop()

# Rehidratează explicit cheile: Streamlit elimină widgeturile automatelor ascunse.
prefix = f"{slug}_{experiment.revision}"
speed_key = f"{prefix}_speed"
if speed_key not in st.session_state:
    st.session_state[speed_key] = experiment.speed

with st.sidebar:
    st.markdown("### Configurație inițială")
    st.caption("Pregătește matricea, apoi aplică noua configurație.")
    source_key = f"{slug}_source"
    if st.session_state.get(source_key) == "Fișier JSON":
        st.session_state[source_key] = "Editor vizual"
    source = st.radio("Sursă", ["Exemplu inclus", "Aleatoare", "Editor vizual"], key=source_key)
    if source == "Editor vizual":
        manual_grid = render_editor(slug, experiment.definition)
        submitted = st.button("Aplică configurația", type="primary", use_container_width=True)
    else:
        with st.form(f"{slug}_configuration"):
            original = False
            height = width = 20
            density = .65 if slug == "forest_fire" else .25
            fire_density = .02
            seed = 42
            if source == "Exemplu inclus":
                original = st.checkbox("Folosește dimensiunea originală (5 × 5)", key=f"{slug}_original")
            dimensions = st.columns(2)
            height = dimensions[0].number_input("Linii", 1, MAX_SIDE, 20, key=f"{slug}_rows")
            width = dimensions[1].number_input("Coloane", 1, MAX_SIDE, 20, key=f"{slug}_columns")
            if source == "Aleatoare":
                seed = st.number_input("Seed", 0, 2**31 - 1, 42, key=f"{slug}_seed", help="Același seed și aceleași proporții reproduc matricea.")
                density_label = "Copaci (%)" if slug == "forest_fire" else "Celule active (%)"
                density = st.slider(density_label, 0, 100, 65 if slug == "forest_fire" else 25, key=f"{slug}_density") / 100
                if slug == "forest_fire":
                    fire_density = st.slider("Foc inițial (%)", 0, 100, 2, key=f"{slug}_fire") / 100
            submitted = st.form_submit_button("Aplică configurația", type="primary", use_container_width=True)
    if submitted:
        try:
            if source == "Exemplu inclus":
                grid = example_grid(slug) if original else example_grid(slug, int(height), int(width))
                description = "Exemplu original" if original else f"Exemplu centrat · {height} × {width}"
            elif source == "Aleatoare":
                grid = random_grid(slug, int(height), int(width), int(seed), density, fire_density)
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


@st.fragment(run_every=1 / experiment.speed if experiment.running else None)
def simulation_panel():
    if st.session_state.pop("refresh_scheduler", False):
        st.rerun()
    skip = st.session_state.pop("skip_tick", False)
    if not first_draw[0] and not skip:
        was_running = experiment.running
        try:
            experiment.tick()
        except (ValueError, OSError, RuntimeError) as error:
            experiment.running = False
            st.session_state.ui_error = str(error)
        if was_running != experiment.running:
            st.rerun()  # Dezactivează temporizatorul la matrice goală sau eroare.
    first_draw[0] = False

    error = st.session_state.pop("ui_error", None)
    if error:
        st.error(f"Operația nu a putut fi încheiată: {error}")
    state = experiment.displayed
    with st.container(border=True, key="simulation"):
        st.markdown(
            '<div class="matrix-header"><span class="matrix-heading">Matricea simulării</span>'
            f'<div class="matrix-meta"><span>Pasul {experiment.cursor}</span><span>{state.height} × {state.width}</span>'
            f'<span class="pill">{escape(experiment.status)}</span></div></div>'
            + legend_html(experiment.definition) + matrix_html(state, experiment.definition, experiment.cursor),
            unsafe_allow_html=True,
        )
        controls = st.columns(4)
        controls[0].button("Pauză" if experiment.running else "Pornește", icon=":material/pause:" if experiment.running else ":material/play_arrow:", type="primary", on_click=toggle_running, disabled=not experiment.running and not experiment.can_forward, use_container_width=True)
        controls[1].button("Pas înapoi", icon=":material/skip_previous:", on_click=action, args=(experiment.seek, max(0, experiment.cursor - 1)), disabled=experiment.running or experiment.cursor == 0, use_container_width=True)
        controls[2].button("Pas înainte", icon=":material/skip_next:", on_click=action, args=(experiment.forward,), disabled=experiment.running or not experiment.can_forward, use_container_width=True)
        controls[3].button("Resetare", icon=":material/restart_alt:", on_click=action, args=(experiment.reset,), use_container_width=True)

        st.slider("Viteză (pași/s)", .5, 6.0, step=.5, key=f"{prefix}_speed", on_change=change_speed, args=(f"{prefix}_speed",))

        # Setează cursorul înainte de instanțierea sliderului, niciodată după.
        history_key = f"{slug}_{experiment.revision}_history"
        st.session_state[history_key] = experiment.cursor
        if experiment.latest:
            st.slider("Istoric · generații calculate", 0, experiment.latest, key=history_key, on_change=change_history, args=(history_key,))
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
