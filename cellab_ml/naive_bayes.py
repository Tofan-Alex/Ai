"""Categorical Naive Bayes over the nine observed cells; no transition rules.

P(y | x) ∝ P(y) ∏ P(x_i | y), with Laplace smoothing (alpha=1).
Reference: https://scikit-learn.org/stable/modules/naive_bayes.html#categorical-naive-bayes
"""

import json
from pathlib import Path

import numpy as np

from cellab import automaton_from_dict, automaton_to_dict
from .common import file_hash, fingerprint, to_array, to_state, write_json
from .data import load_manifest, load_split
from .metrics import Metrics


class NaiveBayes:
    def __init__(self, definition, alpha=1.0):
        if definition.neighborhood.radius != 1 or definition.neighborhood.type != "moore":
            raise ValueError("Naive Bayes acceptă vecinătate Moore de rază 1.")
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Smoothing trebuie să fie pozitiv.")
        self.definition = definition
        self.classes = len(definition.states)
        if 9 * self.classes**2 > 32_000_000:
            raise ValueError("Prea multe stări pentru tabelul Naive Bayes.")
        self.alpha = float(alpha)
        self.class_counts = np.zeros(self.classes, dtype=np.int64)
        self.feature_counts = np.zeros((9, self.classes, self.classes), dtype=np.int64)

    def features(self, array):
        # Only state vocabulary and boundary convention are used, never rules.
        array = np.asarray(array)
        if array.ndim != 2 or array.dtype.kind not in "ui" or not all(array.shape):
            raise ValueError("Intrare Naive Bayes invalidă.")
        if np.any(array < 0) or np.any(array >= self.classes):
            raise ValueError("Cod de stare Naive Bayes invalid.")
        if self.definition.boundary.type == "wrap":
            padded = np.pad(array, 1, mode="wrap")
        else:
            outside = self.definition.states.index(self.definition.boundary.outside_state)
            padded = np.pad(array, 1, constant_values=outside)
        h, w = array.shape
        return [padded[r:r + h, c:c + w].reshape(-1).astype(np.int64, copy=False)
                for r in range(3) for c in range(3)]

    def fit(self, x, y):
        if x.shape != y.shape or x.ndim != 3 or not len(x):
            raise ValueError("Tranziții Naive Bayes invalide.")
        self.class_counts.fill(0)
        self.feature_counts.fill(0)
        for current, following in zip(x, y):
            targets = following.ravel().astype(np.int64)
            if np.any(targets < 0) or np.any(targets >= self.classes):
                raise ValueError("Ținte Naive Bayes invalide.")
            self.class_counts += np.bincount(targets, minlength=self.classes)
            for i, feature in enumerate(self.features(current)):
                self.feature_counts[i] += np.bincount(targets * self.classes + feature,
                    minlength=self.classes**2).reshape(self.classes, self.classes)
        self._prepare()
        return self

    def _prepare(self):
        if not self.class_counts.sum():
            raise ValueError("Modelul Naive Bayes nu este antrenat.")
        self.log_prior = np.full(self.classes, -np.inf)
        present = self.class_counts > 0
        self.log_prior[present] = np.log(self.class_counts[present] / self.class_counts.sum())
        self.log_likelihood = np.log((self.feature_counts + self.alpha) /
                                    (self.class_counts[None, :, None] + self.alpha * self.classes))

    def predict_array(self, array):
        if not hasattr(self, "log_prior"):
            raise ValueError("Modelul Naive Bayes nu este antrenat.")
        features = self.features(array)
        result = np.empty(array.size, dtype=np.int64)
        # Bound score memory independently of matrix dimensions/class count.
        batch = max(1, 1_000_000 // self.classes)
        for start in range(0, array.size, batch):
            stop = min(array.size, start + batch)
            scores = np.broadcast_to(self.log_prior, (stop - start, self.classes)).copy()
            for i, values in enumerate(features):
                scores += self.log_likelihood[i, :, values[start:stop]]
            result[start:stop] = scores.argmax(axis=1)
        return result.reshape(array.shape)

    def predict_state(self, state):
        return to_state(self.predict_array(to_array(state)), self.definition)


def score_model(model, arrays):
    metrics = Metrics(model.definition.states)
    for current, following in zip(arrays["x"], arrays["y"]):
        metrics.update(following, model.predict_array(current), current)
    return metrics.result()


def train_naive_bayes(dataset, output, *, expected_manifest_hash=None):
    manifest, definition = load_manifest(dataset)
    digest = file_hash(Path(dataset) / "manifest.json")
    if expected_manifest_hash is not None and digest != expected_manifest_hash:
        raise ValueError("Naive Bayes necesită exact datasetul folosit de CNN.")
    training = load_split(dataset, "train", manifest)
    model = NaiveBayes(definition).fit(training["x"], training["y"])
    validation = score_model(model, load_split(dataset, "validation", manifest))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "naive_bayes.tmp.npz"
    np.savez_compressed(temporary, class_counts=model.class_counts, feature_counts=model.feature_counts)
    temporary.replace(output / "naive_bayes.npz")
    metadata = {"format_version": 1, "automaton": automaton_to_dict(definition),
                "automaton_fingerprint": fingerprint(definition), "alpha": model.alpha,
                "dataset_manifest_sha256": digest, "sha256": file_hash(output / "naive_bayes.npz"),
                "training_cells": int(model.class_counts.sum()), "validation": validation,
                "features": "nine categorical cells, row-major 3x3; center included",
                "training_split": "train"}
    write_json(output / "naive_bayes.json", metadata)
    return metadata


def load_naive_bayes(directory, expected_definition, expected_manifest_hash):
    directory = Path(directory)
    metadata = json.loads((directory / "naive_bayes.json").read_text(encoding="utf-8"))
    definition = automaton_from_dict(metadata["automaton"])
    if (metadata.get("format_version") != 1 or definition != expected_definition or
            metadata.get("automaton_fingerprint") != fingerprint(definition) or
            metadata.get("dataset_manifest_sha256") != expected_manifest_hash or
            file_hash(directory / "naive_bayes.npz") != metadata.get("sha256")):
        raise ValueError("Modelul Naive Bayes nu corespunde automatului/datasetului CNN.")
    model = NaiveBayes(definition, metadata["alpha"])
    with np.load(directory / "naive_bayes.npz", allow_pickle=False) as archive:
        for name, shape in (("class_counts", model.class_counts.shape),
                            ("feature_counts", model.feature_counts.shape)):
            values = archive[name]
            if values.shape != shape or values.dtype.kind not in "ui" or np.any(values < 0):
                raise ValueError("Tabel Naive Bayes invalid.")
            setattr(model, name, values.astype(np.int64))
    if not np.all(model.feature_counts.sum(axis=2) == model.class_counts[None, :]):
        raise ValueError("Numărători Naive Bayes inconsistente.")
    model._prepare()
    return model, metadata
