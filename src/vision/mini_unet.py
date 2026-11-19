"""Architecture 4 : Mini U-Net pour Segmentation Sémantique (`src/vision/mini_unet.py`).

Objectif :
- Segmenter l'observation caméra `(B, 3, 64, 64)` pixel par pixel en `num_classes = 4` catégories :
  * Classe `0` : Fond / Herbe hors-piste
  * Classe `1` : Route / Asphalte praticable
  * Classe `2` : Bordures / Vibreurs rouge-blanc & ligne médiane
  * Classe `3` : Voiture (capot ego et/ou véhicule rival en mode 1v1)
- Optionnellement, prédire conjointement le vecteur d'état `(B, state_dim)` depuis le goulot d'étranglement (bottleneck).
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from src.vision.base import BaseVisionModel


class DoubleConv(nn.Module):
    """Bloc U-Net `(Conv2d 3x3 -> BatchNorm2d -> ReLU) x 2`."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        # TODO (Victor): Définir les deux convolutions 3x3 padding=1 suivies de BatchNorm2d et ReLU

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant `(B, C_in, H, W) -> (B, C_out, H, W)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class DownBlock(nn.Module):
    """Descente d'échelle U-Net : `MaxPool2d(2) -> DoubleConv`."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        # TODO (Victor): Initialiser MaxPool2d(2) et DoubleConv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Réduit la résolution spatiale d'un facteur 2."""
        raise NotImplementedError("TODO: implémenter par Victor")


class UpBlock(nn.Module):
    """Remontée d'échelle U-Net : `ConvTranspose2d` (ou `Upsample`) + concaténation skip + `DoubleConv`."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        # TODO (Victor): Initialiser l'opérateur d'upsampling et le DoubleConv après concaténation skip

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample `x`, concatène avec `skip` sur la dimension des canaux, puis applique `DoubleConv`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class MiniUNet(BaseVisionModel):
    """Architecture Mini U-Net `(B, 3, 64, 64) -> logits (B, num_classes, 64, 64)` (+ tête d'état optionnelle).

    Entrée :
        x: Tensor `(B, 3, 64, 64)` float32 dans `[0, 1]`.
    Sortie de `forward(x)` :
        logits: Tensor `(B, num_classes, 64, 64)` (ou tuple `(logits, pred_state)` si tête auxiliaire).
    """

    def __init__(self, num_classes: int = 4, state_dim: int = 3, base_channels: int = 24) -> None:
        super().__init__(model_name="mini_unet", state_dim=state_dim)
        self.num_classes = num_classes
        self.base_channels = base_channels
        # TODO (Victor): Assembler l'encodeur (inc, down1, down2, down3), le décodeur (up1, up2, up3) et out_conv 1x1

    def forward(self, x: torch.Tensor) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Retourne les logits de segmentation `(B, num_classes, 64, 64)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def predict_mask(self, img_rgb_uint8: torch.Tensor | object) -> torch.Tensor:
        """Retourne la carte de classes `argmax(logits, dim=1)` de forme `(B, 64, 64)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule la CrossEntropyLoss (et/ou Dice Loss) entre `logits` et `batch['semantic_mask']`."""
        raise NotImplementedError("TODO: implémenter par Victor")
