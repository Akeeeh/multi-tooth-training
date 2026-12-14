"""Shared prediction path for evaluation and standalone inference."""

import numpy as np
import torch

from .data import letterbox, restore_probability


@torch.inference_mode()
def predict_rgb(model, rgb, size, device):
    x, _, _, geometry = letterbox(rgb, size)
    tensor = torch.from_numpy(x).unsqueeze(0).to(device)
    probability = model(tensor).sigmoid()[0, 0].cpu().numpy()
    if not np.isfinite(probability).all():
        raise FloatingPointError("Non-finite model probabilities")
    return restore_probability(probability, geometry), geometry
