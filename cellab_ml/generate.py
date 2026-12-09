"""python -m cellab_ml.generate --automaton game_of_life --output datasets/game_of_life"""

from __future__ import annotations

import argparse
import hashlib

import numpy as np

from cellab import Simulator, automaton_to_dict, load_automaton
from .common import AUTOMATA, SPLITS, configure_console, definition_for, file_hash, fingerprint, fresh_directory, to_array, to_state, write_json
from .data import count_classes


def initial_world(slug, size, rng, classes=None):
    """Densități variate; Brian's Brain include și DYING la inițializare."""
    if slug is None:
        # Varied distributions over every declared state, without assumptions
        # about state names, an inactive state, or the meaning of the rules.
        probabilities = rng.dirichlet(np.full(classes, .7)).tolist()
    elif slug == "forest_fire":
        trees = float(rng.choice([.2, .4, .6, .8]))
        fire = float(rng.choice([.01, .03, .08, .15]))
        probabilities = [1 - trees - fire, trees, fire]
    elif slug == "brians_brain":
        firing = float(rng.choice([.05, .15, .25, .4, .6]))
        dying = float(rng.choice([0, .05, .15]))
        probabilities = [1 - firing - dying, firing, dying]
    else:
        alive = float(rng.choice([.05, .15, .25, .35, .5, .7]))
        probabilities = [1 - alive, alive]
    dtype = np.min_scalar_type(len(probabilities) - 1)
    world = rng.choice(len(probabilities), size=(size, size), p=probabilities).astype(dtype)
    if slug == "forest_fire" and not np.any(world == 2):
        world.flat[int(rng.integers(world.size))] = 2
    return world, probabilities


def generate_dataset(output, slug="game_of_life", runs=1000, steps=30, size=32, seed=42,
                     *, definition=None, progress=None):
    configure_console()
    if runs < 6 or steps < 1 or not 3 <= size <= 500 or seed < 0:
        raise ValueError("Folosește runs >= 6, steps >= 1, size între 3 și 500 și seed >= 0.")
    if definition is None:
        definition = definition_for(slug)
    else:
        # Serialize first to validate even manually constructed definitions.
        automaton_to_dict(definition)
        slug = next((name for name in AUTOMATA if definition_for(name) == definition), None)
    classes = len(definition.states)
    if classes == 1:
        raise ValueError("Un automat cu o singură stare nu permite separarea în simulări inițiale distincte.")
    # Avoid retry loops when the requested split cannot have unique initials.
    if size * size * np.log(classes) < np.log(runs):
        raise ValueError("Nu există suficiente configurații inițiale distincte; mărește matricea.")
    output = fresh_directory(output)
    order = np.random.default_rng(seed).permutation(runs)
    train_end = int(.7 * runs)
    validation_end = train_end + max(1, int(.15 * runs))
    assignments = dict(zip(SPLITS, np.split(order, [train_end, validation_end])))
    manifest = {
        "format_version": 1, "automaton_slug": slug,
        "automaton": automaton_to_dict(definition), "automaton_fingerprint": fingerprint(definition),
        "config": {"runs": runs, "steps": steps, "size": size, "seed": seed},
        "numpy_version": np.__version__, "splits": {},
        "sampling": "Independent runs; varied densities; stop after first repeated state (closing transition included).",
    }
    seen_initial = set()
    for split, ids in assignments.items():
        xs, ys, run_ids, generations, initials, seeds, probabilities = [], [], [], [], [], [], []
        for run_id in ids:
            run_seed = seed + int(run_id) + 1
            rng = np.random.default_rng(run_seed)
            for attempt in range(1000):
                world, probs = initial_world(slug, size, rng, classes)
                digest = hashlib.sha256(world.tobytes()).digest()
                if digest not in seen_initial:
                    seen_initial.add(digest)
                    break
            else:
                raise ValueError("Nu pot genera suficiente configurații inițiale distincte; mărește matricea.")
            initials.append(world)
            seeds.append(run_seed)
            probabilities.append(probs)
            simulator = Simulator(definition, to_state(world, definition))
            seen = {simulator.current_binary_state.data}
            for generation in range(steps):
                current = simulator.current_binary_state
                following = simulator.step_binary()
                xs.append(to_array(current))
                ys.append(to_array(following))
                run_ids.append(run_id)
                generations.append(generation)
                if following.data in seen:
                    break
                seen.add(following.data)
            if progress is not None:
                progress(len(seen_initial), runs)
        x, y = np.stack(xs), np.stack(ys)
        path = output / f"{split}.npz"
        np.savez_compressed(path, x=x, y=y, run_ids=np.asarray(run_ids, dtype=np.int64),
                            generations=np.asarray(generations, dtype=np.int64), initial=np.stack(initials),
                            initial_run_ids=ids, seeds=np.asarray(seeds, dtype=np.int64),
                            probabilities=np.asarray(probabilities))
        counts = count_classes(y, classes)
        manifest["splits"][split] = {
            "runs": len(ids), "samples": len(x), "run_ids": ids.tolist(),
            "target_counts": dict(zip(definition.states, counts.tolist())),
            "changed_fraction": float(np.mean(x != y)), "sha256": file_hash(path),
        }
        print(f"{split}: {len(ids)} simulări, {len(x)} perechi", flush=True)
    write_json(output / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--automaton", choices=AUTOMATA, default="game_of_life")
    source.add_argument("--definition", help="Fișier JSON cu definiția unui automat nou.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        definition = load_automaton(args.definition) if args.definition else None
        generate_dataset(args.output, args.automaton, args.runs, args.steps, args.size, args.seed,
                         definition=definition)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
