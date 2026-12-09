"""Generare → antrenare → evaluare, pentru orice definiție compatibilă CNN."""

from pathlib import Path
from uuid import uuid4

from cellab import automaton_to_dict
from .common import fingerprint


def train_automaton(definition, root, *, runs=60, steps=15, size=16, epochs=8,
                    seed=42, device="auto", progress=None):
    """Fiecare apel creează artefacte noi; modelele existente rămân intacte.

    Callbackul primește (fază, fracție, mesaj). Poate actualiza UI fără ca
    generatorul sau antrenarea să depindă de Streamlit.
    """
    automaton_to_dict(definition)
    if definition.neighborhood.type != "moore" or definition.neighborhood.radius != 1:
        raise ValueError("CNN-ul actual acceptă vecinătate Moore de rază 1. Generatorul nu are această limitare.")
    if (type(runs) is not int or not 6 <= runs <= 2000
            or type(steps) is not int or not 1 <= steps <= 100
            or type(size) is not int or not 3 <= size <= 64
            or type(epochs) is not int or not 1 <= epochs <= 200
            or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("Parametri invalizi pentru experimentul interactiv.")
    if runs * steps * size * size > 8_000_000:
        raise ValueError("Prea multe date pentru antrenarea interactivă; redu simulările, pașii sau dimensiunea.")
    from .generate import generate_dataset
    from .train import train
    from .evaluate import evaluate
    from .model import choose_device

    device = choose_device(device).type

    def report(phase, fraction, message):
        if progress is not None:
            progress(phase, fraction, message)

    root = Path(root)
    run_id = f"ui_{fingerprint(definition)[:12]}_{uuid4().hex[:12]}"
    dataset, output = root / "datasets" / run_id, root / "ml_runs" / run_id
    report("dataset", 0, "Generez tranzițiile cu simulatorul exact…")
    manifest = generate_dataset(dataset, runs=runs, steps=steps, size=size, seed=seed, definition=definition,
                                progress=lambda done, total: report("dataset", done / total,
                                    f"Simulări generate: {done}/{total}"))
    samples = sum(info["samples"] for info in manifest["splits"].values())
    report("training", 0, f"Dataset: {samples} tranziții. Încep antrenarea pe {device.upper()}…")
    summary = train(dataset, output, epochs=epochs, batch_size=32, seed=seed, device=device,
                    progress=lambda row, total: report("training", row["epoch"] / total,
                        f"Epoca {row['epoch']}/{total} · acuratețe validation: {row['validation_cell_accuracy']:.2%}"))
    report("evaluation", 0, "Evaluez pe simulările test, separate de antrenare…")
    evaluation = evaluate(dataset, output / "best.pt", rollout_steps=[1, 5, 10, 20],
                          rollout_runs=min(9, manifest["splits"]["test"]["runs"]), device=device)
    result = {"checkpoint": str(output / "best.pt"), "dataset": str(dataset),
              "fingerprint": fingerprint(definition), "samples": samples,
              "split_samples": {key: info["samples"] for key, info in manifest["splits"].items()},
              "training": summary, "evaluation": evaluation}
    report("evaluation", 1, "Modelul este antrenat, evaluat și salvat.")
    return result
