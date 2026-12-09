"""Figuri exportabile; backend fără fereastră, potrivit și pentru CLI."""

from pathlib import Path

import numpy as np


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def training_plot(history, path):
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    epochs = [row["epoch"] for row in history]
    for key, label in (("train_loss", "Train (training objective)"), ("validation_loss", "Validation (unweighted)")):
        axes[0].plot(epochs, [row[key] for row in history], label=label)
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Training progress")
    axes[0].legend()
    for key, label in (("validation_cell_accuracy", "Cell accuracy"), ("validation_macro_f1", "Macro-F1")):
        axes[1].plot(epochs, [row[key] for row in history], label=label)
    axes[1].set(xlabel="Epoch", ylabel="Score", ylim=(0, 1.01), title="Validation")
    axes[1].legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluation_plots(report, states, example, output):
    plt = pyplot()
    output = Path(output)
    matrix = np.asarray(report["one_step"]["cnn"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    for (r, c), amount in np.ndenumerate(matrix):
        ax.text(c, r, str(amount), ha="center", va="center",
                color="white" if amount > matrix.max() / 2 else "black")
    ax.set(xticks=range(len(states)), yticks=range(len(states)), xticklabels=states,
           yticklabels=states, xlabel="Predicted", ylabel="True", title="CNN: one-step test confusion matrix")
    fig.colorbar(image, ax=ax)
    fig.savefig(output / "confusion.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for method in ("cnn", "persistence", "majority"):
        rows = report["rollout"][method]
        ax.plot([row["step"] for row in rows], [row["cell_accuracy"] for row in rows], marker="o", label=method)
    ax.set(xlabel="Predicted steps from initial world", ylabel="Cell accuracy", ylim=(0, 1.01),
           title="Autoregressive rollout on held-out initial worlds")
    ax.legend()
    fig.savefig(output / "rollout.png", dpi=160)
    plt.close(fig)
    exact, predicted = example
    from matplotlib.colors import ListedColormap
    from cellab_ui.presentation import color
    cmap = ListedColormap([color(state) for state in states])
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
    axes[0].imshow(exact, cmap=cmap, vmin=0, vmax=len(states) - 1, interpolation="nearest")
    axes[1].imshow(predicted, cmap=cmap, vmin=0, vmax=len(states) - 1, interpolation="nearest")
    axes[2].imshow(exact != predicted, cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
    for ax, title in zip(axes, ("Exact simulator", "CNN prediction", "Errors (red)")):
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(output / "example.png", dpi=160)
    plt.close(fig)
