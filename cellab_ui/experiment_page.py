"""Ecran separat pentru experiment, cu întoarcere la simulatorul în pauză."""

PREFERENCE_KEYS = {
    "ml_source", "ml_definition", "ml_initial", "ml_train_runs", "ml_train_steps",
    "ml_train_size", "ml_train_epochs", "ml_train_fixed_seed", "ml_train_seed", "ml_train_device",
    "ml_checkpoint", "ml_steps", "ml_count_state", "ml_target",
    "ml_query_step", "ml_matrix_query_step", "ml_query_show_matrices",
}


def open_experiment(experiment):
    import streamlit as st

    # Freeze the selected generation before leaving the simulator screen.
    experiment.pause()
    st.session_state.active_screen = "experiment"
    st.session_state.skip_tick = True


def return_to_simulator():
    import streamlit as st

    # Streamlit discards widgets that are not rendered on the next screen.
    # Keep their values separately so drafts and controls survive navigation.
    st.session_state.ml_preferences = {
        key: value for key, value in st.session_state.items()
        if key in PREFERENCE_KEYS or key.startswith(("ml_frame_", "ml_test_"))
    }
    st.session_state.active_screen = "simulator"
    st.session_state.skip_tick = True


def render_experiment_page(experiment):
    import streamlit as st
    from .ml_panel import render_ml_panel

    for key, value in st.session_state.get("ml_preferences", {}).items():
        st.session_state.setdefault(key, value)
    st.button("Înapoi la simulator", icon=":material/arrow_back:",
              key="back_to_simulator", on_click=return_to_simulator)
    st.title("Experiment NN")
    st.caption(f"{experiment.metadata.name} · {experiment.definition.name} · "
               f"Generația afișată în simulator: {experiment.cursor}")
    render_ml_panel(experiment, standalone=True)
