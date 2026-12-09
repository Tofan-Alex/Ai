"""Acknowledged frontend navigation: coalesced events retain every click."""

from pathlib import Path

NAVIGATION_HTML = Path(__file__).with_name("navigation.html").read_text(encoding="utf-8")
NAVIGATION_CSS = Path(__file__).with_name("navigation.css").read_text(encoding="utf-8")

_history_component = None


def render_history(experiment, *, key):
    """A history cursor whose unacknowledged drags survive live timer updates."""
    import streamlit as st
    from streamlit.components.v2 import component

    global _history_component
    if _history_component is None:
        _history_component = component(
            "cellab_history_cursor", html=NAVIGATION_HTML.replace("Pas afișat în comparație", "Istoric · generații calculate"),
            css=NAVIGATION_CSS + ".nav-toolbar {display:none;}",
            js=Path(__file__).with_name("navigation.js").read_text(encoding="utf-8"))
    ack_key = f"{key}_ack"
    st.session_state.setdefault(ack_key, 0)

    def seek():
        command = st.session_state[key].get("command")
        if not isinstance(command, dict):
            return
        sequence, frame = command.get("sequence"), command.get("frame")
        if (type(sequence) is not int or sequence <= st.session_state[ack_key] or
                type(frame) is not int or not 0 <= frame <= experiment.latest):
            return
        experiment.seek(frame)
        st.session_state[ack_key] = sequence
        st.session_state.skip_tick = True

    _history_component(key=key, data={"frame": experiment.cursor, "maximum": experiment.latest,
                                    "rate": 6, "playing": False, "ack": st.session_state[ack_key]},
                       default={"command": None}, on_command_change=seek)

