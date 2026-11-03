"""Validarea structurii JSON și a referințelor dintre stări și reguli."""

from typing import Any


class InvalidAutomatonDefinition(ValueError):
    """Definiția unui automat nu respectă contractul CelLab."""


def _object(
    value: object,
    path: str,
    required: set[str],
    optional: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InvalidAutomatonDefinition(f"{path}: trebuie să fie un obiect JSON.")
    if any(not isinstance(key, str) for key in value):
        raise InvalidAutomatonDefinition(f"{path}: cheile trebuie să fie texte.")

    missing = required - value.keys()
    if missing:
        raise InvalidAutomatonDefinition(
            f"{path}: câmpuri obligatorii lipsă: {', '.join(sorted(missing))}."
        )
    unknown = value.keys() - required - (optional or set())
    if unknown:
        raise InvalidAutomatonDefinition(
            f"{path}: câmpuri necunoscute: {', '.join(sorted(unknown))}."
        )
    return value


def _text(value: object, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidAutomatonDefinition(f"{path}: trebuie să fie un text nevid.")
    return value


def _state(value: object, path: str, states: list[str]) -> None:
    name = _text(value, path)
    if name not in states:
        raise InvalidAutomatonDefinition(
            f"{path}: stare necunoscută {name!r}. Stări permise: {', '.join(states)}."
        )


def _count(value: object, path: str, maximum: int) -> None:
    # În Python, bool este o subclasă a lui int; true/false nu sunt numărători.
    if type(value) is not int or not 0 <= value <= maximum:
        raise InvalidAutomatonDefinition(
            f"{path}: trebuie să fie un număr întreg între 0 și {maximum}."
        )


def _neighbors(value: object, path: str, states: list[str], maximum: int) -> None:
    condition = _object(value, path, {"state"}, {"count", "count_in", "min", "max"})
    _state(condition["state"], f"{path}.state", states)

    modes = (
        "count" in condition,
        "count_in" in condition,
        "min" in condition or "max" in condition,
    )
    if sum(modes) != 1:
        raise InvalidAutomatonDefinition(
            f"{path}: folosește exact o variantă: count, count_in sau min/max."
        )

    if "count" in condition:
        _count(condition["count"], f"{path}.count", maximum)
    elif "count_in" in condition:
        counts = condition["count_in"]
        if not isinstance(counts, list) or not counts:
            raise InvalidAutomatonDefinition(
                f"{path}.count_in: trebuie să fie o listă nevidă."
            )
        for index, count in enumerate(counts):
            _count(count, f"{path}.count_in[{index}]", maximum)
    else:
        for key in ("min", "max"):
            if key in condition:
                _count(condition[key], f"{path}.{key}", maximum)
        if condition.get("min", 0) > condition.get("max", maximum):
            raise InvalidAutomatonDefinition(f"{path}: min nu poate depăși max.")


def validate_definition(data: object) -> None:
    """Verifică datele JSON înainte de construirea modelelor.

    Nu modifică datele primite. La prima eroare ridică
    ``InvalidAutomatonDefinition``, cu poziția câmpului problematic.
    """
    definition = _object(
        data,
        "definition",
        {"schema_version", "name", "states", "neighborhood", "boundary", "rules", "default"},
    )
    version = definition["schema_version"]
    if type(version) is not int or version != 1:
        raise InvalidAutomatonDefinition("schema_version: singura versiune acceptată este 1.")
    _text(definition["name"], "name")

    states = definition["states"]
    if not isinstance(states, list) or len(states) < 2:
        raise InvalidAutomatonDefinition("states: trebuie să fie o listă cu minimum două stări.")
    for index, state in enumerate(states):
        _text(state, f"states[{index}]")
    if len(set(states)) != len(states):
        raise InvalidAutomatonDefinition("states: stările trebuie să fie unice.")
    if "keep" in states:
        raise InvalidAutomatonDefinition("states: 'keep' este rezervat pentru default.")

    neighborhood = _object(definition["neighborhood"], "neighborhood", {"type", "radius"})
    if neighborhood["type"] != "moore":
        raise InvalidAutomatonDefinition("neighborhood.type: singurul tip acceptat este 'moore'.")
    radius = neighborhood["radius"]
    if type(radius) is not int or radius < 1:
        raise InvalidAutomatonDefinition("neighborhood.radius: trebuie să fie un întreg pozitiv.")
    maximum = (2 * radius + 1) ** 2 - 1

    boundary = _object(definition["boundary"], "boundary", {"type"}, {"outside_state"})
    if boundary["type"] == "fixed":
        if "outside_state" not in boundary:
            raise InvalidAutomatonDefinition("boundary.outside_state: este obligatoriu pentru 'fixed'.")
        _state(boundary["outside_state"], "boundary.outside_state", states)
    elif boundary["type"] == "wrap":
        if "outside_state" in boundary:
            raise InvalidAutomatonDefinition("boundary.outside_state: trebuie omis pentru 'wrap'.")
    else:
        raise InvalidAutomatonDefinition("boundary.type: trebuie să fie 'fixed' sau 'wrap'.")

    rules = definition["rules"]
    if not isinstance(rules, list):
        raise InvalidAutomatonDefinition("rules: trebuie să fie o listă.")
    for index, value in enumerate(rules):
        path = f"rules[{index}]"
        rule = _object(value, path, {"when", "then"})
        when = _object(rule["when"], f"{path}.when", {"state"}, {"neighbors"})
        _state(when["state"], f"{path}.when.state", states)
        _state(rule["then"], f"{path}.then", states)
        if "neighbors" in when:
            _neighbors(when["neighbors"], f"{path}.when.neighbors", states, maximum)

    if definition["default"] != "keep":
        _state(definition["default"], "default", states)
