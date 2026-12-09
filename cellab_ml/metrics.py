"""Metrici pe celule, clase și matrici complete, agregate fără medii de loturi."""

import numpy as np


class Metrics:
    def __init__(self, states):
        self.states = states
        self.confusion = np.zeros((len(states), len(states)), dtype=np.int64)
        self.worlds = self.exact = self.changed = self.changed_correct = 0

    def update(self, expected, predicted, current=None):
        expected, predicted = np.asarray(expected), np.asarray(predicted)
        if expected.ndim == 2:
            expected, predicted = expected[None], predicted[None]
        if expected.shape != predicted.shape or expected.ndim != 3:
            raise ValueError("Predicțiile și țintele trebuie să aibă aceeași formă [lot, linii, coloane].")
        classes = len(self.states)
        self.confusion += np.bincount((expected.astype(np.int64) * classes + predicted).ravel(),
                                     minlength=classes ** 2).reshape(classes, classes)
        correct = expected == predicted
        self.worlds += len(expected)
        self.exact += int(np.all(correct, axis=(1, 2)).sum())
        if current is not None:
            changed = expected != np.asarray(current)
            self.changed += int(changed.sum())
            self.changed_correct += int((correct & changed).sum())

    def result(self):
        diagonal = self.confusion.diagonal()
        support = self.confusion.sum(axis=1)
        predicted = self.confusion.sum(axis=0)
        precision = np.divide(diagonal, predicted, out=np.zeros(len(support), dtype=float), where=predicted != 0)
        recall = np.divide(diagonal, support, out=np.zeros(len(support), dtype=float), where=support != 0)
        f1 = np.divide(2 * diagonal, support + predicted, out=np.zeros(len(support), dtype=float),
                       where=(support + predicted) != 0)
        # Clasele absente din ținte și predicții nu intră în macro-F1.
        present = support + predicted > 0
        total = int(support.sum())
        return {
            "cell_accuracy": float(diagonal.sum() / total) if total else 0.0,
            "exact_matrix_accuracy": self.exact / self.worlds if self.worlds else 0.0,
            "macro_f1": float(f1[present].mean()) if np.any(present) else 0.0,
            "changed_cell_accuracy": self.changed_correct / self.changed if self.changed else None,
            "changed_cells": self.changed, "matrices": self.worlds, "cells": total,
            "confusion_matrix": self.confusion.tolist(),
            "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                                  "f1": float(f1[i]), "support": int(support[i])}
                          for i, name in enumerate(self.states)},
        }
