"""python -m cellab_ml.train --dataset datasets/game_of_life --output ml_runs/game_of_life"""

from __future__ import annotations

import argparse
import csv
import platform
import random
import time
from pathlib import Path

import numpy as np

from .common import DEVICE_CHOICES, configure_console, file_hash, fresh_directory, write_json
from .data import count_classes, load_manifest, load_split, torch_loader
from .metrics import Metrics


def validation_pass(model, loader, device):
    import torch
    from torch.nn import functional as F

    model.eval()
    metrics = Metrics(model.definition.states)
    total_loss = cells = 0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            scores = model(x)
            total_loss += F.cross_entropy(scores, y, reduction="sum").item()
            cells += y.numel()
            metrics.update(y.cpu().numpy(), scores.argmax(1).cpu().numpy(), x.cpu().numpy())
    return total_loss / cells, metrics.result()


def train(dataset, output, epochs=20, batch_size=64, learning_rate=.001, hidden=32,
          seed=42, patience=5, device="auto", threads=2, class_weights="balanced", progress=None):
    configure_console()
    import torch
    from torch import nn
    from .model import TransitionCNN, choose_device

    if (epochs < 1 or batch_size < 1 or hidden < 1 or patience < 1 or threads < 1
            or not np.isfinite(learning_rate) or learning_rate <= 0 or seed < 0
            or class_weights not in ("balanced", "none")):
        raise ValueError("Parametri de antrenare invalizi; valorile numerice trebuie să fie pozitive.")
    device = choose_device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    manifest, definition = load_manifest(dataset)
    training = load_split(dataset, "train", manifest)
    validation = load_split(dataset, "validation", manifest)
    train_loader = torch_loader(training, batch_size, True, seed)
    validation_loader = torch_loader(validation, batch_size)
    counts = count_classes(training["y"], len(definition.states))
    weights = None
    if class_weights == "balanced":
        values = np.sqrt(counts.max() / np.maximum(counts, 1)).clip(1, 10)
        weights = torch.tensor(values, dtype=torch.float32, device=device)
    majority = int(counts.argmax())
    model = TransitionCNN(definition, hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=weights)
    output = fresh_directory(output)
    config = {
        "dataset": str(Path(dataset).resolve()), "dataset_manifest_sha256": file_hash(Path(dataset) / "manifest.json"),
        "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate, "hidden": hidden,
        "seed": seed, "patience": patience, "device": str(device), "threads": threads,
        "class_weights": class_weights, "weight_values": None if weights is None else weights.cpu().tolist(),
        "python_version": platform.python_version(), "numpy_version": np.__version__, "torch_version": str(torch.__version__),
        "selection": "Minimum unweighted validation cross-entropy; test split is not used during training.",
    }
    write_json(output / "config.json", config)
    history, best_loss, best_epoch, stale = [], float("inf"), 0, 0
    started = time.perf_counter()
    initial_validation_loss, _ = validation_pass(model, validation_loader, device)
    print(f"Dispozitiv: {device}; {len(train_loader.dataset)} exemple train; {len(validation_loader.dataset)} validation", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = denominator = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise ValueError("Antrenarea a produs o eroare numerică. Micșorează learning rate.")
            loss.backward()
            optimizer.step()
            weight_sum = float(y.numel()) if weights is None else weights[y].sum().item()
            loss_sum += loss.item() * weight_sum
            denominator += weight_sum
        val_loss, val_metrics = validation_pass(model, validation_loader, device)
        row = {"epoch": epoch, "train_loss": loss_sum / denominator, "validation_loss": val_loss,
               "validation_cell_accuracy": val_metrics["cell_accuracy"],
               "validation_macro_f1": val_metrics["macro_f1"],
               "validation_exact_matrix_accuracy": val_metrics["exact_matrix_accuracy"]}
        history.append(row)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            temporary_checkpoint = output / "best.pt.tmp"
            torch.save({"format_version": 1, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "automaton": manifest["automaton"], "automaton_slug": manifest["automaton_slug"],
                        "automaton_fingerprint": manifest["automaton_fingerprint"], "hidden": hidden,
                        "dataset_manifest_sha256": config["dataset_manifest_sha256"], "majority_class": majority,
                        "epoch": epoch, "validation_loss": val_loss,
                        "validation_accuracy": val_metrics["cell_accuracy"]}, temporary_checkpoint)
            temporary_checkpoint.replace(output / "best.pt")
        else:
            stale += 1
        write_json(output / "history.json", history)
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(f"Epoca {epoch}/{epochs}: train={row['train_loss']:.5f}; val={val_loss:.5f}; "
              f"accuracy={val_metrics['cell_accuracy']:.2%}; macro-F1={val_metrics['macro_f1']:.4f}", flush=True)
        if progress is not None:
            progress(dict(row), epochs)
        if stale >= patience:
            print(f"Early stopping: {patience} epoci fără îmbunătățire pe validation.", flush=True)
            break
    summary = {"best_epoch": best_epoch, "best_validation_loss": best_loss,
               "best_validation_accuracy": history[best_epoch - 1]["validation_cell_accuracy"],
               "initial_validation_loss": initial_validation_loss,
               "epochs_completed": len(history), "elapsed_seconds": time.perf_counter() - started,
               "checkpoint": "best.pt", "test_evaluated": False, "device": str(device)}
    from .naive_bayes import train_naive_bayes
    summary["naive_bayes"] = train_naive_bayes(dataset, output,
                                             expected_manifest_hash=config["dataset_manifest_sha256"])
    write_json(output / "training_summary.json", summary)
    from .plots import training_plot
    training_plot(history, output / "training.png")
    print(f"Model salvat: {output / 'best.pt'}. Rulează separat cellab_ml.evaluate pentru test.", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--class-weights", choices=("balanced", "none"), default="balanced")
    args = parser.parse_args(argv)
    try:
        train(**vars(args))
    except ImportError as error:
        parser.error(f"Lipsește o dependență ML: {error}. Instalează requirements-ml.txt.")
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
