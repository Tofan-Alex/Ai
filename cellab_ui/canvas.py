"""Matrice binară compactă către un Canvas, fără SVG sau nume pe celulă."""

import base64
from functools import lru_cache
from pathlib import Path

from .presentation import color

_component = None


@lru_cache(maxsize=32)
def palette(definition):
    return tuple(color(name) for name in definition.states)


def canvas_payload(state, definition, generation):
    return {
        'width': state.width, 'height': state.height, 'cell_width': state.cell_width,
        'pixels': base64.b64encode(state.data).decode('ascii'),
        'colors': palette(definition),
        'label': f'{definition.name}, generația {generation}, {state.height} linii și {state.width} coloane',
    }


def render_matrix(state, definition, generation, *, key, max_height=None):
    from streamlit.components.v2 import component

    global _component
    if _component is None:
        _component = component(
            'cellab_simulation_canvas',
            html='<div class="board"><canvas role="img"></canvas></div>',
            css='''
                .board {display:flex; justify-content:center; padding-bottom:18px;}
                canvas {display:block; width:100%; height:auto; image-rendering:pixelated;
                        border:1px solid #D7DEE4;}
            ''',
            js=(Path(__file__).with_name('grid_renderer.js').read_text(encoding='utf-8') + '\n' +
                Path(__file__).with_name('canvas.js').read_text(encoding='utf-8')),
        )
    data = canvas_payload(state, definition, generation)
    data['max_height'] = max_height
    _component(key=key, data=data)
