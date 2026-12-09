"""Buffered browser playback: no Python rerun per displayed frame."""

import base64
from collections import OrderedDict
from pathlib import Path

from .canvas import palette
from .navigation import NAVIGATION_HTML, NAVIGATION_CSS

_component = None


def player_window(comparison, requested):
    histories = {"exact": comparison.exact, "cnn": comparison.predicted}
    if comparison.bayes is not None:
        histories["bayes"] = comparison.bayes
    initial = comparison.exact.get_binary_state(0)
    size = max(4, min(96, 1_000_000 // (len(initial.data) * len(histories))))
    start = min(requested, len(comparison.rows)) // size * size
    count = min(size, len(comparison.rows) + 1 - start)
    cache = getattr(comparison, "_player_windows", None)
    if cache is None:
        comparison._player_windows = cache = OrderedDict()
    if start not in cache:
        cache[start] = {"start": start, "count": count,
                       "frames": {name: base64.b64encode(b"".join(
                           history.get_binary_state(i).data for i in range(start, start + count))).decode("ascii")
                                  for name, history in histories.items()},
                       "rows": [comparison.rows[i - 1] if i else None for i in range(start, start + count)]}
        while len(cache) > 4:
            cache.popitem(last=False)
    cache.move_to_end(start)
    return cache[start]


def render_player(comparison, definition, base_generation, playback, *, key, on_update=None):
    import streamlit as st
    from streamlit.components.v2 import component

    global _component
    if _component is None:
        card = lambda name, title: f'<section class="player-card"><h4>{title}</h4><canvas class="grid-{name}" role="img"></canvas></section>'
        error = lambda name, title: (f'<section class="player-card"><h4>Celule greșite · {title}</h4>'
                                    f'<canvas class="grid-error-{name}" role="img"></canvas>'
                                    f'<div class="score-label">Acuratețe {title} la pasul afișat</div>'
                                    f'<strong class="score-{name}"></strong><p class="detail-{name}"></p></section>')
        html = ('<div class="comparison-player">' + NAVIGATION_HTML +
                '<h3 class="player-title"></h3><p class="player-status" aria-live="polite"></p>'
                '<div class="player-row">' + card("exact", "Simulator exact") + card("cnn", "Predicție NN · CNN") +
                card("bayes", "Predicție Naive Bayes") + '</div><div class="player-row">'
                '<section class="player-card"><h4>Cum citești comparația</h4>'
                '<p>Toate cele trei matrici arată același pas. Fiecare model își alimentează propria evoluție.</p>'
                '<p><span class="swatch correct"></span>Corect · <span class="swatch wrong"></span>Greșit</p>'
                '<p>Acuratețe = procentul celulelor identice cu simulatorul exact.</p></section>' +
                error("cnn", "NN") + error("bayes", "Naive Bayes") + '</div>'
                '<button type="button" class="player-export">Descarcă matricele la pasul afișat</button></div>')
        css = NAVIGATION_CSS + '''
            .comparison-player {font:14px system-ui,sans-serif; color:#17324D;}
            .player-row {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:12px 0;}
            .player-card {background:#fff; border:1px solid #E3E9EF; border-radius:12px; padding:14px; min-width:0;}
            h3 {margin:8px 0;} h4 {font-size:14px; margin:0 0 12px;}
            canvas {display:block; margin:0 auto; border:1px solid #D7DEE4; image-rendering:pixelated;}
            .score-label {font-size:12px; margin-top:12px; color:#647991;}
            .score-cnn,.score-bayes {display:block; font-size:28px; margin-top:3px;}
            p {color:#647991; font-size:12px; line-height:1.55; white-space:pre-line;}
            .swatch {display:inline-block; width:12px; height:12px; border-radius:2px; vertical-align:middle;}
            .correct {background:#D7DEE4;} .wrong {background:#EF854E;}
            @media(max-width:600px) {.player-row {grid-template-columns:1fr;}}
        '''
        directory = Path(__file__).parent
        _component = component("cellab_buffered_comparison", html=html, css=css,
                               js=(directory / "grid_renderer.js").read_text(encoding="utf-8") + "\n" +
                                  (directory / "comparison_player.js").read_text(encoding="utf-8"))
    maximum = len(comparison.rows)
    ack_key, request_key = f"{key}_ack", f"{key}_request"
    st.session_state.setdefault(ack_key, 0)

    def command():
        value = st.session_state[key].get("command")
        if not isinstance(value, dict):
            return
        sequence, frame = value.get("sequence"), value.get("frame")
        rate, playing, request = value.get("rate"), value.get("playing"), value.get("request")
        if (type(sequence) is not int or sequence <= st.session_state[ack_key] or
                type(frame) is not int or not 0 <= frame <= maximum or
                rate not in (1, 6, 24) or type(playing) is not bool):
            return
        playback.seek(frame, maximum)
        playback.rate, playback.running = rate, playing
        st.session_state[ack_key] = sequence
        st.session_state[request_key] = request if type(request) is int and 0 <= request <= maximum else frame
        if on_update:
            on_update()

    initial = comparison.exact.get_binary_state(0)
    if not hasattr(comparison, "_player_first_errors"):
        comparison._player_first_errors = {
            name: next((row["step"] for row in comparison.rows if row.get(field)), None)
            for name, field in (("cnn", "wrong_cells"), ("bayes", "bayes_wrong_cells"))}
    requested = st.session_state.get(request_key, playback.frame)
    windows = [player_window(comparison, 0)]
    window = player_window(comparison, requested)
    if window["start"] != 0:
        windows.append(window)
    _component(key=key, data={"frame": playback.frame, "maximum": maximum, "rate": playback.rate,
                            "playing": playback.running, "ack": st.session_state[ack_key],
                            "width": initial.width, "height": initial.height, "cell_width": initial.cell_width,
                            "colors": palette(definition), "states": definition.states,
                            "base_generation": base_generation, "windows": windows,
                            "first_errors": comparison._player_first_errors,
                            "has_bayes": comparison.bayes is not None},
               default={"command": None}, on_command_change=command)
