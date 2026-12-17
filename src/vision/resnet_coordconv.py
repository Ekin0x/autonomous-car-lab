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
        B, C, H, W = x.shape
        x_grid = torch.linspace(-1, 1, W, device=x.device)
        y_grid = torch.linspace(-1, 1, H, device=x.device)

        # FIX: Ordre inversé dans `torch.meshgrid` ! Avec `indexing="ij"`, le 1er argument est l'axe H (lignes)
        # et le 2ème est l'axe W (colonnes) -> écrire `y_grid, x_grid = torch.meshgrid(y_grid, x_grid, indexing="ij")`
        # (et ajouter `dtype=x.dtype` dans `torch.linspace` pour compatibilité FP16).
        y_grid, x_grid = torch.meshgrid(x_grid, y_grid, indexing="ij")  # (H, W)
        x_coord = x_grid.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)  # (B, 1, H, W)
        y_coord = y_grid.unsqueeze(0).unsqueeze(0).expand(B, 1, H, W)  # (B, 1, H, W)

        return torch.cat([x, x_coord, y_coord], dim=1)  # (B, C + 2, H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant de la couche CoordConv2d."""
        x_with_coords = self.add_coord_channels(x)
        return self.conv(x_with_coords)


class ResidualBlock(nn.Module):
    """Bloc résiduel 2D standard avec connexion skip (et projection 1x1 si `stride != 1` ou `C_in != C_out`)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.ReLU = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Calcule `ReLU(F(x) + shortcut(x))`."""
        out = self.ReLU(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = self.ReLU(out)
        return out


class ResNetCoordConv(BaseVisionModel):
    """Modèle ResNet-Mini équipé d'une entrée CoordConv pour la régression d'état `(B, state_dim)`.

    Entrée :
        x: Tensor `(B, 3, 64, 64)` float32 dans `[0, 1]`.
    Sortie :
        pred_state: Tensor `(B, state_dim)` float32.
    """

    def __init__(self, state_dim: int = 3) -> None:
        super().__init__(model_name="resnet_coordconv", state_dim=state_dim)
        # FIX: Comme `CoordConv2d.conv` a `bias=False`, ajouter `nn.BatchNorm2d(64)` + `nn.ReLU(inplace=True)`
        # après `self.coordconv` (sinon deux couches linéaires s'enchaînent sans non-linéarité).
        self.coordconv = CoordConv2d(3, 64, kernel_size=3, stride=1, padding=1) #entrée de l'image 3 canaux
        self.residual_blocks = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 256, stride=2),
        )
        self.fc = nn.Linear(256, state_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant `(B, 3, 64, 64) -> (B, state_dim)`."""
        x = self.coordconv(x)
        x = self.residual_blocks(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))  # (B, 256, 1, 1)
        x = torch.flatten(x, 1)  # (B, 256)
        pred_state = self.fc(x)  # (B, state_dim)
        return pred_state

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule la perte de régression (ex: SmoothL1Loss / MSE) entre `forward(image)` et `target_state`."""
        pred = self.forward(batch["image"])
        target = batch["target_state"]
        loss = F.smooth_l1_loss(pred, target)
        return {"loss": loss}
