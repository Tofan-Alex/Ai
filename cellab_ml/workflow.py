"""Generare → antrenare → evaluare, pentru orice definiție compatibilă CNN."""

from pathlib import Path
from secrets import randbits
from uuid import uuid4

from cellab import automaton_to_dict
from .common import fingerprint


MAX_TRAIN_RUNS = 20_000
MAX_TRAIN_STEPS = 1_000
MAX_TRAIN_SIZE = 500
MAX_TRAIN_EPOCHS = 2_000
MAX_TRAIN_CELLS = 256_000_000
MAX_BATCH_CELLS = 32 * 64**2


def training_volume_error(runs, steps, size):
    requested_cells = runs * steps * size**2
    if requested_cells > MAX_TRAIN_CELLS:
        cells, limit = (f"{count:,}".replace(",", " ") for count in (requested_cells, MAX_TRAIN_CELLS))
        return f"Configurația poate genera {cells} de celule în tranziții, peste limita de {limit}."
    return None


def train_automaton(definition, root, *, runs=60, steps=15, size=16, epochs=8,
                    seed=None, device="auto", progress=None, validation_progress=None):
    """Fiecare apel creează artefacte noi; modelele existente rămân intacte.

    Un seed omis este ales aleator și salvat în manifest și în rezultat.
    Callbackul primește (fază, fracție, mesaj). Poate actualiza UI fără ca
    generatorul sau antrenarea să depindă de Streamlit.
    """
    automaton_to_dict(definition)
    if definition.neighborhood.type != "moore" or definition.neighborhood.radius != 1:
        raise ValueError("CNN-ul actual acceptă vecinătate Moore de rază 1. Generatorul nu are această limitare.")
    if (type(runs) is not int or not 6 <= runs <= MAX_TRAIN_RUNS
            or type(steps) is not int or not 1 <= steps <= MAX_TRAIN_STEPS
            or type(size) is not int or not 3 <= size <= MAX_TRAIN_SIZE
            or type(epochs) is not int or not 1 <= epochs <= MAX_TRAIN_EPOCHS
            or (seed is not None and (type(seed) is not int or not 0 <= seed < 2**32))):
        raise ValueError("Parametri invalizi pentru experimentul interactiv.")
    volume_error = training_volume_error(runs, steps, size)
    if volume_error:
        raise ValueError(volume_error)
    from .generate import generate_dataset
    from .train import train
    from .evaluate import evaluate
    from .model import choose_device

    device = choose_device(device).type
    if seed is None:
        seed = randbits(32)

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
    batch_size = max(1, min(32, MAX_BATCH_CELLS // size**2))
    report("training", 0, f"Dataset: {samples} tranziții. Încep antrenarea pe {device.upper()}…")
    def epoch_progress(row, total):
        report("training", row["epoch"] / total,
               f"Epoca {row['epoch']}/{total} · acuratețe validation: {row['validation_cell_accuracy']:.2%}")
        if validation_progress is not None:
            validation_progress(row)

    summary = train(dataset, output, epochs=epochs, batch_size=batch_size, seed=seed, device=device,
                    progress=epoch_progress)
    report("evaluation", 0, "Evaluez pe simulările test, separate de antrenare…")
    evaluation = evaluate(dataset, output / "best.pt", batch_size=batch_size, rollout_steps=[1, 5, 10, 20],
                          rollout_runs=min(9, manifest["splits"]["test"]["runs"]), device=device)
    result = {"checkpoint": str(output / "best.pt"), "dataset": str(dataset),
              "fingerprint": fingerprint(definition), "samples": samples, "seed": seed,
              "split_samples": {key: info["samples"] for key, info in manifest["splits"].items()},
              "training": summary, "evaluation": evaluation}
    report("evaluation", 1, "Modelul este antrenat, evaluat și salvat.")
    return result
