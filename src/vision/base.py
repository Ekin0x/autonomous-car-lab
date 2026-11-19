"""Classe de base abstraite et utilitaires de plomberie pour tous les modèles de Vision (`src/vision/`).

Fournit la plomberie prête à l'emploi :
- Sauvegarde et chargement de checkpoints PyTorch (`.pt`) avec métadonnées.
- Prétraitement standardisé d'images RGB `uint8 (64, 64, 3)` vers `torch.Tensor (1, 3, 64, 64)`.
- Comptage du nombre de paramètres entraînables.
- Interface unifiée `forward`, `compute_loss` et `predict_state` à implémenter dans chaque architecture.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn


class BaseVisionModel(nn.Module, ABC):
    """Interface commune à toutes les architectures de perception visuelle du laboratoire."""

    def __init__(self, model_name: str, state_dim: int = 3) -> None:
        super().__init__()
        self.model_name = model_name
        self.state_dim = int(state_dim)

    @abstractmethod
    def forward(self, x: torch.Tensor) -> Any:
        """Passe avant du réseau.

        Args:
            x: Tensor image `(B, 3, 64, 64)` (ou séquence `(B, T, 3, 64, 64)` pour SpatioTemporal)
               normalisé en `float32` dans `[0, 1]`.
        """
        raise NotImplementedError("TODO: implémenter par Victor")

    @abstractmethod
    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule la fonction de perte sur un mini-batch issu de `VisionPerceptionDataset`.

        Args:
            batch: Dictionnaire contenant selon la tâche :
                - `"image"` : `(B, 3, 64, 64)` float32 dans `[0, 1]`
                - `"sequence"` : `(B, T, 3, 64, 64)` float32 dans `[0, 1]`
                - `"target_state"` : `(B, 3)` float32 `[lat_err_norm, head_err_norm, curv_1_norm]`
                - `"semantic_mask"` : `(B, 64, 64)` int64 (classes `{0, 1, 2, 3}`)

        Returns:
            Dictionnaire de tenseurs contenant au minimum la clé `"loss"` (scalaire différentiable).
        """
        raise NotImplementedError("TODO: implémenter par Victor")

    def predict_state(self, img_rgb_uint8: np.ndarray, device: str | torch.device = "cpu") -> np.ndarray:
        """Inférence temps réel d'un vecteur d'état à partir d'une image `(64, 64, 3)` uint8."""
        self.eval()
        with torch.no_grad():
            x = self.preprocess_image(img_rgb_uint8).to(device)
            out = self.forward(x)
            if isinstance(out, tuple):
                out = out[0]
            return out.detach().cpu().numpy()[0]

    @staticmethod
    def preprocess_image(img_rgb_uint8: np.ndarray) -> torch.Tensor:
        """Convertit une image RGB `(64, 64, 3)` uint8 en Tensor `(1, 3, 64, 64)` float32 dans `[0, 1]`."""
        chw = np.transpose(img_rgb_uint8, (2, 0, 1)).astype(np.float32) / 255.0
        return torch.from_numpy(chw).unsqueeze(0)

    def count_parameters(self) -> int:
        """Retourne le nombre total de paramètres entraînables du modèle."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(self, path: str | Path, extra_meta: Dict[str, Any] | None = None) -> Path:
        """Sauvegarde les poids du modèle et ses métadonnées dans un fichier `.pt`."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "state_dim": self.state_dim,
            "state_dict": self.state_dict(),
            "meta": extra_meta or {},
        }
        torch.save(payload, out_path)
        return out_path

    def load(self, path: str | Path, device: str | torch.device = "cpu") -> Dict[str, Any]:
        """Charge les poids depuis un checkpoint `.pt` et retourne les métadonnées associées."""
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            self.load_state_dict(ckpt["state_dict"])
            return ckpt.get("meta", {})
        self.load_state_dict(ckpt)
        return {}
