"""CNN locale, one-hot; margini identice cu cele ale simulatorului exact."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from cellab import automaton_from_dict
from .common import DEVICE_CHOICES, fingerprint, to_array, to_state


class TransitionCNN(nn.Module):
    def __init__(self, definition, hidden=32):
        super().__init__()
        if definition.neighborhood.type != "moore" or definition.neighborhood.radius != 1:
            raise ValueError("Experimentul CNN suportă vecinătate Moore de rază 1.")
        if hidden < 1:
            raise ValueError("Numărul canalelor ascunse trebuie să fie pozitiv.")
        self.definition = definition
        self.hidden = hidden
        self.classes = len(definition.states)
        self.layers = nn.Sequential(nn.Conv2d(self.classes, hidden, 3), nn.ReLU(),
                                    nn.Conv2d(hidden, hidden, 1), nn.ReLU(),
                                    nn.Conv2d(hidden, self.classes, 1))

    def encode(self, codes):
        if codes.ndim != 3:
            raise ValueError("Intrarea CNN trebuie să aibă forma [lot, linii, coloane].")
        if self.definition.boundary.type == "wrap":
            codes = F.pad(codes, (1, 1, 1, 1), mode="circular")
        else:
            outside = self.definition.states.index(self.definition.boundary.outside_state)
            codes = F.pad(codes, (1, 1, 1, 1), value=outside)
        return F.one_hot(codes.long(), self.classes).permute(0, 3, 1, 2).float()

    def forward(self, codes):
        return self.layers(self.encode(codes))


def choose_device(name="auto"):
    if name not in DEVICE_CHOICES:
        raise ValueError(f"Dispozitive acceptate: {', '.join(DEVICE_CHOICES)}.")
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA nu este disponibilă; folosește --device cpu.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("PyTorch nu poate accesa un GPU Metal prin MPS în acest mediu. Alege Automat sau CPU.")
    return torch.device(name)


def load_model(path, expected_definition=None, device="cpu"):
    device = choose_device(device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Versiune de model necunoscută.")
    definition = automaton_from_dict(checkpoint["automaton"])
    if fingerprint(definition) != checkpoint["automaton_fingerprint"]:
        raise ValueError("Definiția modelului este inconsistentă.")
    if expected_definition is not None and definition != expected_definition:
        raise ValueError("Modelul aparține altui automat sau altor reguli. Selectează un model compatibil.")
    model = TransitionCNN(definition, checkpoint["hidden"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def predict_state(model, state):
    # Validare inclusiv înaintea convertirii către int64.
    state = to_state(to_array(state), model.definition)
    codes = torch.tensor(to_array(state).copy(), dtype=torch.long,
                         device=next(model.parameters()).device).unsqueeze(0)
    with torch.inference_mode():
        predicted = model(codes).argmax(1)[0].cpu().numpy()
    return to_state(predicted, model.definition)
