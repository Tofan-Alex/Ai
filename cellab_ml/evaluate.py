"""python -m cellab_ml.evaluate --dataset datasets/game_of_life --checkpoint ml_runs/game_of_life/best.pt"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cellab import Simulator, BinaryCodec
from .common import (AUTOMATA, DEVICE_CHOICES, ROOT, configure_console, definition_for,
                     file_hash, fresh_directory, to_array, to_state, write_json)
from .data import load_manifest, load_split, torch_loader
from .metrics import Metrics


def compare_rollout(model, initial, steps):
    """Predicțiile se alimentează reciproc; simulatorul exact evoluează separat."""
    from .model import predict_state

    if not 1 <= steps <= 1000:
        raise ValueError("Numărul de pași trebuie să fie între 1 și 1000.")
    simulator = Simulator(model.definition, initial)
    predicted = initial
    rows = []
    for step in range(1, steps + 1):
        previous_exact = simulator.current_binary_state
        exact = simulator.step_binary()
        predicted = predict_state(model, predicted)
        metrics = Metrics(model.definition.states)
        metrics.update(to_array(exact), to_array(predicted), to_array(previous_exact))
        rows.append({"step": step, **metrics.result()})
    return exact, predicted, rows


def known_worlds(slug, definition):
    if slug not in AUTOMATA or definition_for(slug) != definition:
        return {}
    grid = json.loads((ROOT / "examples" / f"{slug}_state.json").read_text(encoding="utf-8"))
    result = {"included_example": BinaryCodec(definition).encode(grid)}
    if slug == "game_of_life":
        for name, cells in {
            "block": [(5, 5), (5, 6), (6, 5), (6, 6)],
            "blinker": [(6, 5), (6, 6), (6, 7)],
            "glider": [(3, 4), (4, 5), (5, 3), (5, 4), (5, 5)],
        }.items():
            array = np.zeros((16, 16), dtype=np.uint8)
            for row, column in cells:
                array[row, column] = definition.states.index("ALIVE")
            result[name] = to_state(array, definition)
    return result


def evaluate(dataset, checkpoint, output=None, batch_size=64, rollout_steps=(1, 5, 10, 20),
             rollout_runs=100, device="auto", threads=2):
    configure_console()
    import torch
    from torch.nn import functional as F
    from .model import load_model

    if (batch_size < 1 or rollout_runs < 1 or threads < 1 or not rollout_steps
            or min(rollout_steps) < 1 or max(rollout_steps) > 1000):
        raise ValueError("Parametri de evaluare invalizi; pașii trebuie să fie între 1 și 1000.")
    torch.set_num_threads(threads)
    manifest, definition = load_manifest(dataset)
    model, saved = load_model(checkpoint, definition, device)
    if saved["dataset_manifest_sha256"] != file_hash(Path(dataset) / "manifest.json"):
        raise ValueError("Modelul a fost antrenat pe alt dataset. Folosește datasetul original pentru evaluarea de test.")
    test = load_split(dataset, "test", manifest)
    loader = torch_loader(test, batch_size)
    device = next(model.parameters()).device
    methods = {name: Metrics(definition.states) for name in ("cnn", "persistence", "majority")}
    bayes_model = None
    bayes_metadata = None
    if (Path(checkpoint).parent / "naive_bayes.json").exists():
        from .naive_bayes import load_naive_bayes
        bayes_model, bayes_metadata = load_naive_bayes(Path(checkpoint).parent, definition,
                                                      saved["dataset_manifest_sha256"])
        methods["naive_bayes"] = Metrics(definition.states)
    loss_sum = cells = 0
    majority = int(saved["majority_class"])
    with torch.inference_mode():
        for x, y in loader:
            scores = model(x.to(device))
            loss_sum += F.cross_entropy(scores, y.to(device), reduction="sum").item()
            cells += y.numel()
            expected, current = y.numpy(), x.numpy()
            methods["cnn"].update(expected, scores.argmax(1).cpu().numpy(), current)
            methods["persistence"].update(expected, current, current)
            methods["majority"].update(expected, np.full_like(expected, majority), current)
            if bayes_model is not None:
                estimates = np.stack([bayes_model.predict_array(array) for array in current])
                methods["naive_bayes"].update(expected, estimates, current)
    horizons = sorted(set(rollout_steps))
    rollout = {name: {n: Metrics(definition.states) for n in horizons} for name in methods}
    count = min(rollout_runs, len(test["initial"]))
    initial = test["initial"][:count]
    simulators = [Simulator(definition, to_state(array, definition)) for array in initial]
    predicted = torch.tensor(initial.astype(np.int64), device=device)
    bayes_predicted = initial.copy()
    example = None
    with torch.inference_mode():
        for step in range(1, horizons[-1] + 1):
            expected = np.stack([to_array(simulator.step_binary()) for simulator in simulators])
            predicted = torch.cat([model(batch).argmax(1) for batch in predicted.split(batch_size)])
            if bayes_model is not None:
                bayes_predicted = np.stack([bayes_model.predict_array(array) for array in bayes_predicted])
            if step in horizons:
                prediction = predicted.cpu().numpy()
                rollout["cnn"][step].update(expected, prediction)
                rollout["persistence"][step].update(expected, initial)
                rollout["majority"][step].update(expected, np.full_like(expected, majority))
                if bayes_model is not None:
                    rollout["naive_bayes"][step].update(expected, bayes_predicted)
                example = (expected[0], prediction[0])
    scenarios = {}
    for name, initial_state in known_worlds(manifest["automaton_slug"], definition).items():
        _, _, rows = compare_rollout(model, initial_state, horizons[-1])
        scenarios[name] = [row for row in rows if row["step"] in horizons]
    report = {
        "format_version": 1, "automaton": definition.name, "states": list(definition.states),
        "checkpoint": str(Path(checkpoint).resolve()), "checkpoint_sha256": file_hash(checkpoint),
        "dataset_manifest_sha256": saved["dataset_manifest_sha256"], "best_epoch": saved["epoch"],
        "test_runs": len(test["initial"]), "test_pairs": len(test["x"]), "rollout_runs": count,
        "rollout_run_ids": test["initial_run_ids"][:count].tolist(),
        "majority_class": definition.states[majority], "cnn_test_cross_entropy": loss_sum / cells,
        "one_step": {name: metrics.result() for name, metrics in methods.items()},
        "rollout": {name: [{"step": step, **metrics.result()} for step, metrics in by_step.items()]
                    for name, by_step in rollout.items()},
        "known_patterns": scenarios,
        "naive_bayes_sha256": bayes_metadata["sha256"] if bayes_metadata else None,
        "notes": ["One-step predictions use exact inputs; rollout feeds each method its own predictions.",
                  "Majority class is determined on training targets only.",
                  "Known patterns are additional sanity checks; they do not select the model.",
                  "Changed-cell accuracy is null when no target cells change."]}
    output = fresh_directory(output or Path(checkpoint).parent / "evaluation")
    write_json(output / "report.json", report)
    from .plots import evaluation_plots
    evaluation_plots(report, definition.states, example, output)
    lines = [f"# Experiment NN — {definition.name}", "", f"Model ales: epoca {saved['epoch']} (validation).",
             f"Test: {len(test['x'])} perechi din {len(test['initial'])} simulări independente.", "",
             "| Metodă | Acuratețe celule | Macro-F1 | Matrice integral corecte |", "| --- | ---: | ---: | ---: |"]
    for name, scores in report["one_step"].items():
        lines.append(f"| {name} | {scores['cell_accuracy']:.2%} | {scores['macro_f1']:.4f} | {scores['exact_matrix_accuracy']:.2%} |")
    lines += ["", "## Rezultatele CNN pe clase", "", "| Stare | Precision | Recall | F1 | Celule test |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, scores in report["one_step"]["cnn"]["per_class"].items():
        lines.append(f"| {name} | {scores['precision']:.4f} | {scores['recall']:.4f} | {scores['f1']:.4f} | {scores['support']} |")
    lines += ["", "## Evoluția repetată a CNN", "", "| Pași | Acuratețe celule | Macro-F1 | Matrice integral corecte |",
              "| ---: | ---: | ---: | ---: |"]
    for scores in report["rollout"]["cnn"]:
        lines.append(f"| {scores['step']} | {scores['cell_accuracy']:.2%} | {scores['macro_f1']:.4f} | {scores['exact_matrix_accuracy']:.2%} |")
    lines += ["", "![Matrice de confuzie](confusion.png)", "", "![Evoluție autoregresivă](rollout.png)", "",
              f"Exemplu: prima configurație test, după {horizons[-1]} pași.", "", "![Comparație](example.png)", "",
              "Raportul JSON conține precision/recall/F1 pe clase, erorile pe celulele care se schimbă și verificările pe tipare cunoscute.",
              "O acuratețe mare pe celule nu garantează evoluții corecte: comparați și macro-F1, matricile integral corecte și rollout-ul."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Test CNN: accuracy={methods['cnn'].result()['cell_accuracy']:.2%}; macro-F1={methods['cnn'].result()['macro_f1']:.4f}", flush=True)
    print(f"Raport: {output / 'report.md'}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rollout-steps", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--rollout-runs", type=int, default=100)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    try:
        evaluate(**vars(args))
    except ImportError as error:
        parser.error(f"Lipsește o dependență ML: {error}. Instalează requirements-ml.txt.")
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
