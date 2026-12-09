"""Import/export and explicit application of custom JSON rules."""

import json

from cellab import BinaryCodec, automaton_from_dict, automaton_to_dict
from .controller import checked_state


def definition_input(st, *, key, initial):
    uploaded = st.file_uploader("Importă definiția JSON", type=["json"], key=f"{key}_upload")
    if uploaded is not None:
        raw = uploaded.getvalue()
        if st.session_state.get(f"{key}_uploaded") != raw:
            try:
                text = raw.decode("utf-8-sig")
                automaton_from_dict(json.loads(text))
            except (ValueError, UnicodeError) as error:
                st.error(f"Definiția nu este validă: {error}")
                return None
            st.session_state[key] = text
            st.session_state[f"{key}_uploaded"] = raw
    st.session_state.setdefault(key, json.dumps(automaton_to_dict(initial), ensure_ascii=False, indent=2))
    text = st.text_area("Definiția și regulile automatului (JSON)", key=key, height=280)
    try:
        return automaton_from_dict(json.loads(text))
    except ValueError as error:
        st.error(f"Definiția nu este validă: {error}")
        return None


def render_definition_tools(st, experiment):
    with st.expander("Definiția automatului · import / editare / export"):
        st.download_button("Exportă definiția JSON",
                           json.dumps(automaton_to_dict(experiment.definition), ensure_ascii=False, indent=2),
                           file_name="automat.json", mime="application/json", key="export_automaton")
        if experiment.slug != "custom":
            st.caption("Pentru reguli proprii, creează un proiect de tip Personalizat (JSON).")
            return
        key = f"{experiment.project_id}_definition"
        definition = definition_input(st, key=key, initial=experiment.definition)
        st.caption("Aplicarea regulilor începe un istoric nou de la matricea afișată. "
                   "Dacă stările au fost eliminate, matricea este umplută cu prima stare nouă. "
                   "Prima stare este folosită pentru ștergere în editor; simularea nu se oprește automat la ea.")
        if st.button("Aplică regulile și reîncepe istoricul", disabled=definition is None, key=f"{key}_apply"):
            grid = BinaryCodec(experiment.definition).decode(experiment.displayed)
            try:
                checked_state(definition, grid)
            except ValueError:
                grid = [[definition.states[0]] * experiment.displayed.width
                        for _ in range(experiment.displayed.height)]
            try:
                experiment.replace(grid, "Reguli personalizate", definition=definition)
            except (ValueError, OSError, RuntimeError) as error:
                st.error(f"Regulile nu au fost aplicate: {error}")
            else:
                for suffix in ("matrix_draft", "editor_rows", "editor_columns", "editor_brush"):
                    st.session_state.pop(f"{experiment.project_id}_{suffix}", None)
                st.rerun()
