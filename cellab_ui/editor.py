"""Editor de matrice cu celule clicabile și ciornă separată de experiment."""

import json

from .controller import EMPTY_STATES, MAX_SIDE, ROOT, checked_state
from .presentation import color, label


def resized_grid(grid, height, width, empty):
    """Păstrează intersecția la redimensionare; celulele noi sunt inactive."""
    if any(type(side) is not int or not 1 <= side <= MAX_SIDE for side in (height, width)):
        raise ValueError("Dimensiuni invalide pentru editor.")
    return [
        [grid[r][c] if r < len(grid) and c < len(grid[r]) else empty for c in range(width)]
        for r in range(height)
    ]


_component = None


def render_editor(slug, definition, *, scope=None, saved_draft=None, on_save=None):
    import streamlit as st
    from streamlit.components.v2 import component

    global _component
    if _component is None:
        _component = component(
            "cellab_matrix_editor",
            html='<div class="editor-scroll"><div class="editor-grid" role="group" aria-label="Matrice editabilă"></div></div>',
            css="""
                .editor-scroll {overflow:auto; max-height:440px; padding:4px; border:1px solid #D7DEE4; border-radius:8px; background:#fff;}
                .editor-grid {display:grid; width:max-content; gap:1px;}
                button {width:24px; height:24px; padding:0; border:0; border-radius:2px; cursor:pointer;}
                button:hover {outline:2px solid #17324D; outline-offset:-2px; filter:brightness(1.08);}
                button:focus-visible {outline:3px solid #17324D; outline-offset:-3px;}
            """,
            js=(ROOT / "cellab_ui" / "editor.js").read_text(encoding="utf-8"),
        )

    # Aceste chei nu aparțin widgeturilor: supraviețuiesc schimbării automatului/sursei.
    scope = scope or slug
    draft_key = f"{scope}_matrix_draft"
    if draft_key not in st.session_state:
        if saved_draft is not None:
            checked_state(definition, saved_draft["grid"])
        st.session_state[draft_key] = json.loads(json.dumps(saved_draft)) if saved_draft else {
            "grid": [[EMPTY_STATES[slug]] * 20 for _ in range(20)], "revision": 0}
    draft = st.session_state[draft_key]
    empty = EMPTY_STATES[slug]
    dimensions = st.columns(2)
    height = dimensions[0].number_input("Linii", 1, MAX_SIDE, len(draft["grid"]), key=f"{scope}_editor_rows")
    width = dimensions[1].number_input("Coloane", 1, MAX_SIDE, len(draft["grid"][0]), key=f"{scope}_editor_columns")
    if (height, width) != (len(draft["grid"]), len(draft["grid"][0])):
        draft["grid"] = resized_grid(draft["grid"], height, width, empty)
        draft["revision"] += 1
    brush = st.radio("Starea de desenat", definition.states,
                     index=definition.states.index(draft.get("brush", definition.states[1])), format_func=label,
                     key=f"{scope}_editor_brush", horizontal=True)
    draft["brush"] = brush
    st.caption("Apasă o celulă pentru a aplica starea aleasă. Apasă din nou pentru a o goli. Derulează pentru matrici mari.")
    if st.button("Golește matricea", key=f"{scope}_editor_clear", use_container_width=True):
        draft["grid"] = [[empty] * width for _ in range(height)]
        draft["revision"] += 1

    widget_key = f"{scope}_editor_cells_{draft['revision']}"

    def save_draft():
        grid = st.session_state[widget_key]["grid"]
        checked_state(definition, grid)
        if len(grid) == height and len(grid[0]) == width:
            draft["grid"] = [row[:] for row in grid]
            if on_save:
                on_save(draft)
        st.session_state.skip_tick = True

    _component(
        key=widget_key,
        # Un text JSON evită detectarea inutilă a DataFrame-urilor în componentă.
        data={"payload": json.dumps({"grid": draft["grid"], "brush": brush, "empty": empty,
              "colors": {state: color(state) for state in definition.states},
              "labels": {state: label(state) for state in definition.states}})},
        default={"grid": draft["grid"]}, on_grid_change=save_draft,
    )
    if on_save and draft != saved_draft:
        on_save(draft)
    return [row[:] for row in draft["grid"]]
