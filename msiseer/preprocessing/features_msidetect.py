"""
Tile features from the 9 MSIDETECT ResNet-18 models (Echle et al., Gastroenterology 2020).

The models are not distributed with MSI-SEER. Download Exp0_MODEL_Full ... Exp8_MODEL_Full from the
authors' release, https://zenodo.org/records/5151502 (CC BY 4.0), into one folder (--msidetect_dir).

Per tile: read at level 0 -> RGB -> Macenko normalization at full tile size -> resize to 224x224
(LANCZOS) -> ToTensor -> ResNet-18 without its classification head -> 512-d feature.
"""
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

N_MODELS = 9
INPUT_SIZE = 224


def load_msidetect_models(msidetect_dir, device):
    """The 9 MSIDETECT CNNs as feature extractors (classification head removed)."""
    models = []
    for i in range(N_MODELS):
        path = os.path.join(msidetect_dir, f'Exp{i}_MODEL_Full')
        if not os.path.isfile(path):
            raise FileNotFoundError(f'MSIDETECT model not found: {path}. Download Exp0-8_MODEL_Full from '
                                    'https://zenodo.org/records/5151502 and set --msidetect_dir.')
        full = torch.load(path, map_location=device, weights_only=False)
        feat = nn.Sequential(*list(full.children())[:-1], nn.Flatten())
        feat.eval().to(device)
        models.append(feat)
    return models


def read_tiles(wsi, tiles, tile_px, normalizer):
    """Read, normalize and resize the tiles. Returns a (N, 3, 224, 224) float tensor."""
    to_tensor = transforms.ToTensor()
    out = []
    for x, y in zip(tiles['x'], tiles['y']):
        img = np.array(wsi.read_region((int(x), int(y)), 0, (tile_px, tile_px)).convert('RGB'))
        try:
            img = normalizer.transform(img)
        except Exception:
            pass  # tile kept unnormalized (as in the pipeline used for the paper)
        img = Image.fromarray(img).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.LANCZOS)
        out.append(to_tensor(img))
    return torch.stack(out)


@torch.no_grad()
def extract_features(tile_tensor, models, device, batch_size=64):
    """List of 9 arrays (N_tiles, 512), one per MSIDETECT model."""
    feats = []
    for m in models:
        f = [m(tile_tensor[i:i + batch_size].to(device)).cpu().numpy()
             for i in range(0, tile_tensor.shape[0], batch_size)]
        feats.append(np.concatenate(f, axis=0).astype(np.float32))
    return feats
