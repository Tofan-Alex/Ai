"""Editor de matrice cu celule clicabile și ciornă separată de experiment."""

import json
import base64

from cellab import BinaryCodec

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
            html='''<div class="editor-scroll"><div class="editor-board">
                    <canvas role="grid" tabindex="0"></canvas><div class="editor-lines"></div>
                    <div class="editor-cursor"></div></div></div>''',
            css="""
                .editor-scroll {overflow:auto; max-height:440px; padding:4px; border:1px solid #D7DEE4; border-radius:8px; background:#fff;}
                .editor-board {position:relative; width:max-content;}
                canvas {display:block; image-rendering:pixelated; cursor:crosshair; touch-action:none;}
                canvas:focus-visible {outline:3px solid #17324D; outline-offset:-3px;}
                .editor-lines {position:absolute; inset:0; pointer-events:none;
                    background-image:linear-gradient(to right,#ffffff66 1px,transparent 1px),linear-gradient(to bottom,#ffffff66 1px,transparent 1px);
                    background-size:24px 24px;}
                .editor-cursor {position:absolute; width:24px; height:24px; box-sizing:border-box;
                    border:2px solid #17324D; pointer-events:none;}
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
            "grid": [[EMPTY_STATES.get(slug, definition.states[0])] * 20 for _ in range(20)], "revision": 0}
    draft = st.session_state[draft_key]
    empty = EMPTY_STATES.get(slug, definition.states[0])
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
    st.caption("Apasă sau trage pentru a desena. Apasă din nou pentru a șterge. Din tastatură: săgeți și Spațiu/Enter.")
    if st.button("Golește matricea", key=f"{scope}_editor_clear", use_container_width=True):
        draft["grid"] = [[empty] * width for _ in range(height)]
        draft["revision"] += 1

    widget_key = f"{scope}_editor_cells_{draft['revision']}"
    ack_key = f'{widget_key}_ack'
    st.session_state.setdefault(ack_key, 0)

    def save_draft():
        patch = st.session_state[widget_key].get('changes')
        if not isinstance(patch, dict) or patch.get('revision') != draft['revision']:
            return
        sequence = patch.get('sequence')
        if type(sequence) is not int or sequence <= st.session_state[ack_key]:
            return
        cells = patch.get('cells')
        if not isinstance(cells, list) or len(cells) > height * width:
            raise ValueError('Modificări de editor invalide.')
        # Validăm întregul mesaj înainte de a atinge ciorna.
        for cell in cells:
            if (not isinstance(cell, list) or len(cell) != 2 or
                    type(cell[0]) is not int or not 0 <= cell[0] < height * width or
                    type(cell[1]) is not int or not 0 <= cell[1] < len(definition.states)):
                raise ValueError('Celulă de editor invalidă.')
        for index, code in cells:
            row, column = divmod(index, width)
            draft['grid'][row][column] = definition.states[code]
        st.session_state[ack_key] = sequence
        if on_save:
            on_save(draft)
        st.session_state.skip_tick = True

    state = BinaryCodec(definition).encode(draft['grid'])
    _component(
        key=widget_key,
        data={"width": width, "height": height, 'cell_width': state.cell_width,
              'pixels': base64.b64encode(state.data).decode('ascii'),
              'revision': draft['revision'], 'ack': st.session_state[ack_key],
              'brush': definition.states.index(brush), 'empty': definition.states.index(empty),
              'colors': [color(name) for name in definition.states],
              'labels': [label(name) for name in definition.states]},
        default={"changes": None}, on_changes_change=save_draft,
    )
    if on_save and draft != saved_draft:
        on_save(draft)
    return [row[:] for row in draft["grid"]]
