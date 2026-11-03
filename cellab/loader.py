"""Citirea definițiilor JSON și construirea modelelor CelLab."""

import json
from pathlib import Path

from .models import AutomatonDefinition, Boundary, Neighborhood, NeighborCondition, Rule
from .validation import InvalidAutomatonDefinition, validate_definition


def load_automaton(path: str | Path) -> AutomatonDefinition:
    """Încarcă și validează o definiție JSON codificată UTF-8.

    Căile relative sunt raportate la directorul curent al procesului.
    JSON-ul invalid și erorile de definiție produc
    ``InvalidAutomatonDefinition``. Erorile de acces la fișier rămân
    excepții native, precum ``FileNotFoundError`` sau ``PermissionError``.
    """
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise InvalidAutomatonDefinition(
            f"{source}: JSON invalid la linia {error.lineno}, "
            f"coloana {error.colno}: {error.msg}."
        ) from error
    except UnicodeDecodeError as error:
        raise InvalidAutomatonDefinition(
            f"{source}: fișierul trebuie codificat UTF-8."
        ) from error

    try:
        return automaton_from_dict(data)
    except InvalidAutomatonDefinition as error:
        raise InvalidAutomatonDefinition(f"{source}: {error}") from error


def automaton_from_dict(data: object) -> AutomatonDefinition:
    """Validează și construiește o definiție din date deja citite din JSON."""
    validate_definition(data)
    rules = []
    for item in data["rules"]:
        condition = None
        if "neighbors" in item["when"]:
            fields = dict(item["when"]["neighbors"])
            if "count_in" in fields:
                fields["count_in"] = tuple(fields["count_in"])
            condition = NeighborCondition(**fields)
        rules.append(
            Rule(
                current_state=item["when"]["state"],
                next_state=item["then"],
                neighbors=condition,
            )
        )

    return AutomatonDefinition(
        schema_version=data["schema_version"],
        name=data["name"],
        states=tuple(data["states"]),
        neighborhood=Neighborhood(**data["neighborhood"]),
        boundary=Boundary(**data["boundary"]),
        rules=tuple(rules),
        default=data["default"],
    )


def automaton_to_dict(automaton: AutomatonDefinition) -> dict:
    """Transformă un model în formatul JSON public, fără a schimba regulile."""
    rules = []
    for rule in automaton.rules:
        when = {"state": rule.current_state}
        if rule.neighbors is not None:
            condition = {"state": rule.neighbors.state}
            for field in ("count", "count_in", "min", "max"):
                value = getattr(rule.neighbors, field)
                if value is not None:
                    condition[field] = list(value) if field == "count_in" else value
            when["neighbors"] = condition
        rules.append({"when": when, "then": rule.next_state})

    boundary = {"type": automaton.boundary.type}
    if automaton.boundary.outside_state is not None:
        boundary["outside_state"] = automaton.boundary.outside_state
    data = {
        "schema_version": automaton.schema_version,
        "name": automaton.name,
        "states": list(automaton.states),
        "neighborhood": {
            "type": automaton.neighborhood.type,
            "radius": automaton.neighborhood.radius,
        },
        "boundary": boundary,
        "rules": rules,
        "default": automaton.default,
    }
    validate_definition(data)
    return data
