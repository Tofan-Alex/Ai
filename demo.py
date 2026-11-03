"""Demonstrație în terminal folosind o definiție și o matrice inițială JSON."""

import argparse
import json
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from cellab import SimulationHistory, Simulator, convert_legacy_history, load_automaton


PROJECT_ROOT = Path(__file__).resolve().parent


def _non_negative_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Numărul de pași trebuie să fie un întreg.") from error
    if number < 0:
        raise argparse.ArgumentTypeError("Numărul de pași trebuie să fie pozitiv sau zero.")
    return number


def _positive_int(value: str) -> int:
    number = _non_negative_int(value)
    if number == 0:
        raise argparse.ArgumentTypeError("Dimensiunea bufferului trebuie să fie mai mare decât zero.")
    return number


def _delay(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Intervalul trebuie să fie un număr de secunde.") from error
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError("Intervalul trebuie să fie finit și nenegativ.")
    return seconds


def _print_state(generation: int, grid: list[list[str]], states: tuple[str, ...]) -> None:
    width = max(len(state) for state in states)
    print(f"\nGenerația {generation}")
    for row in grid:
        print(" ".join(state.ljust(width) for state in row))


def _print_generation(simulator: Simulator) -> None:
    _print_state(simulator.generation, simulator.current_state, simulator.automaton.states)


def _print_cycle(history: SimulationHistory) -> None:
    if history.cycle is not None:
        cycle = history.cycle
        print(
            f"\nCiclu detectat: generația {cycle.repeated_generation} repetă "
            f"generația {cycle.start_generation}; perioadă {cycle.period}."
        )


def _replay(history: SimulationHistory, delay: float, selected: int | None = None) -> None:
    start = 0 if selected is None else selected
    stop = len(history) if selected is None else selected + 1
    if selected is not None and selected >= len(history):
        raise ValueError(f"Generație inexistentă: {selected}.")
    for generation, grid in enumerate(history.iter_states(start, stop), start=start):
        if generation > start and delay:
            time.sleep(delay)
        if sys.stdout.isatty():
            print("\033[2J\033[H", end="")
        print(history.automaton.name)
        _print_state(generation, grid, history.automaton.states)
    _print_cycle(history)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rulează un automat celular definit în JSON.")
    parser.add_argument(
        "--automaton", type=Path,
        default=PROJECT_ROOT / "automata" / "game_of_life.json",
        help="Calea definiției automatului (implicit: Game of Life).",
    )
    parser.add_argument(
        "--state", type=Path,
        default=PROJECT_ROOT / "examples" / "game_of_life_state.json",
        help="Calea matricei inițiale JSON (implicit: blinker Game of Life).",
    )
    parser.add_argument("--steps", type=_non_negative_int, default=3, help="Pași suplimentari (implicit: 3).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--history", type=Path, help="Director nou pentru istoricul acestei simulări.")
    mode.add_argument("--resume", type=Path, help="Continuă un istoric existent cu încă --steps generații.")
    mode.add_argument("--replay", type=Path, help="Slideshow cu toate generațiile unui istoric existent.")
    mode.add_argument("--convert-jsonl", type=Path, help="Convertește un istoric JSONL v1 în format binar.")
    parser.add_argument("--output", type=Path, help="Director nou pentru --convert-jsonl.")
    parser.add_argument("--generation", type=_non_negative_int, help="Afișează numai generația aleasă la --replay.")
    parser.add_argument("--buffer-size", type=_positive_int, default=100, help="Matrice în buffer pentru un istoric nou (implicit: 100).")
    parser.add_argument("--delay", type=_delay, default=0.5, help="Secunde între cadre la --replay (implicit: 0.5).")
    args = parser.parse_args(argv)
    if args.convert_jsonl is not None and args.output is None:
        parser.error("--convert-jsonl necesită --output DIRECTOR_NOU.")
    if args.output is not None and args.convert_jsonl is None:
        parser.error("--output se folosește împreună cu --convert-jsonl.")
    if args.generation is not None and args.replay is None:
        parser.error("--generation se folosește împreună cu --replay.")

    try:
        if args.convert_jsonl is not None:
            count = convert_legacy_history(args.convert_jsonl, args.output, args.buffer_size)
            print(f"Conversie binară: {count} stări salvate în {args.output}.")
            return 0
        with ExitStack() as stack:
            history = None
            if args.replay is not None:
                history = stack.enter_context(SimulationHistory.open(args.replay))
                _replay(history, args.delay, args.generation)
                return 0
            if args.resume is not None:
                history = stack.enter_context(SimulationHistory.open(args.resume))
                simulator = Simulator.from_history(history)
            else:
                automaton = load_automaton(args.automaton)
                initial_state = json.loads(args.state.read_text(encoding="utf-8"))
                # Validează matricea înainte de a crea directorul de istoric.
                simulator = Simulator(automaton, initial_state)
                if args.history is not None:
                    history = stack.enter_context(
                        SimulationHistory(args.history, automaton, args.buffer_size)
                    )
                    simulator = Simulator(automaton, initial_state, history=history)

            print(simulator.automaton.name)
            _print_generation(simulator)
            for _ in range(args.steps):
                simulator.step_binary()
                _print_generation(simulator)
            if history is not None:
                _print_cycle(history)
                print(f"\nIstoric: {history.directory} ({len(history)} stări, inclusiv generația 0).")
    except json.JSONDecodeError as error:
        parser.error(
            f"{args.state}: JSON invalid la linia {error.lineno}, "
            f"coloana {error.colno}: {error.msg}."
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
