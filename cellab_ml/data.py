"""Citire verificată, fără pickle; partițiile păstrează simulările separate."""

import json
from pathlib import Path

import numpy as np

from cellab import automaton_from_dict
from .common import SPLITS, file_hash, fingerprint


def load_manifest(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("Versiune de dataset necunoscută.")
    definition = automaton_from_dict(manifest["automaton"])
    if fingerprint(definition) != manifest["automaton_fingerprint"]:
        raise ValueError("Definiția automatului nu corespunde amprentei datasetului.")
    seen = set()
    for split in SPLITS:
        info = manifest["splits"][split]
        ids = info["run_ids"]
        if not ids or len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError("Partițiile conțin simulări duplicate sau comune.")
        seen.update(ids)
        if file_hash(directory / f"{split}.npz") != info["sha256"]:
            raise ValueError(f"Fișierul {split}.npz a fost modificat sau este corupt.")
    return manifest, definition


def load_split(directory, split, manifest):
    if split not in SPLITS:
        raise ValueError("Partiție necunoscută.")
    with np.load(Path(directory) / f"{split}.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    x, y = arrays["x"], arrays["y"]
    size = manifest["config"]["size"]
    info = manifest["splits"][split]
    allowed = set(info["run_ids"])
    classes = len(manifest["automaton"]["states"])
    if (x.shape != y.shape or x.shape != (info["samples"], size, size)
            or arrays["initial"].shape != (len(allowed), size, size)):
        raise ValueError("Dimensiuni invalide în dataset.")
    for values in (x, y, arrays["initial"]):
        if values.dtype.kind not in "ui" or np.any(values < 0) or np.any(values >= classes):
            raise ValueError("Cod de stare invalid în dataset.")
    if (arrays["run_ids"].shape != (len(x),)
            or set(arrays["run_ids"].tolist()) != allowed
            or arrays["initial_run_ids"].tolist() != info["run_ids"]
            or arrays["generations"].shape != (len(x),)):
        raise ValueError("Identificatori de simulare invalizi în dataset.")
    return arrays


def count_classes(targets, classes):
    counts = np.zeros(classes, dtype=np.int64)
    batch_size = max(1, 1_000_000 // (targets.shape[1] * targets.shape[2]))
    for start in range(0, len(targets), batch_size):
        codes = targets[start:start + batch_size].ravel().astype(np.int64, copy=False)
        counts += np.bincount(codes, minlength=classes)
    return counts


class TransitionDataset:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


def torch_loader(arrays, batch_size, shuffle=False, seed=42):
    import torch
    from torch.utils.data import DataLoader

    def collate(samples):
        x, y = zip(*samples)
        return torch.from_numpy(np.stack(x, dtype=np.int64)), torch.from_numpy(np.stack(y, dtype=np.int64))

    dataset = TransitionDataset(arrays["x"], arrays["y"])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      collate_fn=collate, generator=torch.Generator().manual_seed(seed))
