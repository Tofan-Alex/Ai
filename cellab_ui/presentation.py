"""Randare SVG, palete și explicații derivate din definițiile încărcate."""

import base64
import colorsys
import hashlib
from html import escape
from functools import lru_cache

STATES = {
    "DEAD": ("Moartă", "#D7DEE4"),
    "ALIVE": ("Vie", "#16A6AA"),
    "OFF": ("Inactivă", "#D7DEE4"),
    "FIRING": ("Activă", "#16A6AA"),
    "DYING": ("În stingere", "#9B83D5"),
    "EMPTY": ("Gol", "#D7DEE4"),
    "TREE": ("Copac", "#43A77B"),
    "FIRE": ("Foc", "#EF854E"),
}


def label(state):
    return STATES.get(state, (state, "#71869A"))[0]


def color(state):
    if state in STATES:
        return STATES[state][1]
    # Custom automata need stable colors in Canvas, SVG and exported plots.
    hue = int.from_bytes(hashlib.sha256(state.encode("utf-8")).digest()[:4], "big") / 2**32
    rgb = colorsys.hls_to_rgb(hue, .52, .6)
    return "#" + "".join(f"{round(channel * 255):02X}" for channel in rgb)


def matrix_svg(state, definition):
    paths = [[] for _ in definition.states]
    for index, code in enumerate(state.iter_ids()):
        row, column = divmod(index, state.width)
        paths[code].append(f"M{column} {row}h1v1h-1z")
    shapes = "".join(
        f'<path fill="{color(name)}" d="{"".join(paths[index])}"/>'
        for index, name in enumerate(definition.states)
    )
    grid = "".join(f"M{x} 0V{state.height}" for x in range(state.width + 1))
    grid += "".join(f"M0 {y}H{state.width}" for y in range(state.height + 1))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {state.width} {state.height}" '
        f'width="{state.width * 24}" height="{state.height * 24}" shape-rendering="crispEdges">'
        f'{shapes}<path d="{grid}" fill="none" stroke="#FFFFFF" stroke-opacity="0.65" '
        'stroke-width="0.035"/></svg>'
    )


def matrix_html(state, definition, generation, *, max_height=None):
    data = base64.b64encode(matrix_svg(state, definition).encode()).decode()
    width = min(740, 520 * state.width / state.height)
    if max_height is not None:
        width = min(width, max_height * state.width / state.height)
    return (
        f'<div class="matrix-wrap"><img class="matrix" style="max-width:{width}px" '
        f'src="data:image/svg+xml;base64,{data}" '
        f'alt="{escape(definition.name)}, generația {generation}, '
        f'{state.height} linii și {state.width} coloane"/></div>'
    )


@lru_cache(maxsize=32)
def legend_html(definition):
    return '<div class="legend">' + "".join(
        f'<span><i style="background:{color(state)}"></i>{escape(label(state))}</span>'
        for state in definition.states
    ) + '</div>'


def stats_html(experiment):
    total = experiment.displayed.width * experiment.displayed.height
    return '<div class="stats">' + "".join(
        f'<div class="stat"><span><i style="background:{color(state)}"></i>'
        f'{escape(label(state))}</span><strong>{count:,}</strong>'
        f'<small>{100 * count / total:.1f}% din matrice</small></div>'
        for state, count in experiment.counts.items()
    ) + '</div>'


def rule_descriptions(definition):
    descriptions = []
    for rule in definition.rules:
        condition = rule.neighbors
        text = f"**{label(rule.current_state)} → {label(rule.next_state)}**"
        if condition is not None:
            if condition.count is not None:
                amount = f"exact {condition.count}"
            elif condition.count_in is not None:
                amount = " sau ".join(map(str, condition.count_in))
            elif condition.min is not None and condition.max is not None:
                amount = f"între {condition.min} și {condition.max}"
            elif condition.min is not None:
                amount = f"cel puțin {condition.min}"
            else:
                amount = f"cel mult {condition.max}"
            text += f", cu {amount} vecini în starea „{label(condition.state)}”."
        else:
            text += ", indiferent de vecini."
        descriptions.append(text)
    default = "celula își păstrează starea" if definition.default == "keep" else f"celula devine „{label(definition.default)}”"
    descriptions.append(f"Dacă nu se aplică nicio regulă, {default}. Se aplică prima regulă potrivită.")
    return descriptions
