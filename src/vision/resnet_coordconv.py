"""Architecture 1 : ResNet-Mini + CoordConv (`src/vision/resnet_coordconv.py`).

Objectif :
- Briser l'invariance par translation pure des convolutions standards en concaténant deux
  canaux explicites de coordonnées spatiales normalisées `(X, Y) in [-1, 1]` à l'entrée
  (Liu et al., "An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution").
- Extraire les caractéristiques géométriques de la piste via des blocs résiduels légers pour
  prédire `[lateral_error_norm, heading_error_norm, curvature_ahead_1_norm]`.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.vision.base import BaseVisionModel


class CoordConv2d(nn.Module):
    """Couche CoordConv ajoutant les canaux `(x_coord, y_coord)` dans `[-1, 1]` avant une Conv2d.

    Entrée :
        x: Tensor `(B, C_in, H, W)`
    Sortie :
        out: Tensor `(B, C_out, H_out, W_out)` après concaténation `(B, C_in + 2, H, W)` et convolution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv = nn.Conv2d(
            in_channels + 2,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )

    def add_coord_channels(self, x: torch.Tensor) -> torch.Tensor:
        """Génère et concatène les grilles `x_grid` et `y_grid` normalisées dans `[-1, 1]`.

        Args:
            x: Tensor `(B, C, H, W)`

        Returns:
            Tensor `(B, C + 2, H, W)`
        """
        raise NotImplementedError("TODO: implémenter par Victor")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant de la couche CoordConv2d."""
        raise NotImplementedError("TODO: implémenter par Victor")


class ResidualBlock(nn.Module):
    """Bloc résiduel 2D standard avec connexion skip (et projection 1x1 si `stride != 1` ou `C_in != C_out`)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        # TODO (Victor): Définir conv1, bn1, conv2, bn2 et la branche shortcut si besoin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Calcule `ReLU(F(x) + shortcut(x))`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class ResNetCoordConv(BaseVisionModel):
    """Modèle ResNet-Mini équipé d'une entrée CoordConv pour la régression d'état `(B, state_dim)`.

    Entrée :
        x: Tensor `(B, 3, 64, 64)` float32 dans `[0, 1]`.
    Sortie :
        pred_state: Tensor `(B, state_dim)` float32.
    """

    def __init__(self, state_dim: int = 3) -> None:
        super().__init__(model_name="resnet_coordconv", state_dim=state_dim)
        # TODO (Victor): Instancier CoordConv2d initial + empilement de ResidualBlocks + tête MLP

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant `(B, 3, 64, 64) -> (B, state_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule la perte de régression (ex: SmoothL1Loss / MSE) entre `forward(image)` et `target_state`."""
        raise NotImplementedError("TODO: implémenter par Victor")
