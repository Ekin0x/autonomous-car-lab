r"""IMPALA CNN + Spatial Softmax (`src/rl/online/visual_rl/impala_spatial_softmax.py`).

Références :
- Espeholt et al., 2018 — *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures*.
- Levine et al., 2016 — *End-to-End Training of Deep Visuomotor Policies* (Spatial Softmax / Spatial Argmax).

Principe :
- Remplacer le `Flatten()` ou `GlobalAvgPool` final d'un CNN par une couche **Spatial Softmax** qui
  calcule, pour chaque carte d'activation $c \in \{1, \dots, C\}$, l'espérance des coordonnées 2D
  $(\mathbb{E}[x_c], \mathbb{E}[y_c]) \in [-1, 1]^2$ des points saillants (vibreurs, point de corde, voiture rivale).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImpalaResidualBlock(nn.Module):
    """Bloc résiduel IMPALA : `Conv2d(C, C, 3x3) -> MaxPool2d(3x3, stride=2) -> 2x [ReLU -> Conv -> ReLU -> Conv + skip]`."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        # TODO (Victor): Définir la conv d'entrée, le maxpool 3x3 stride 2 et les deux sous-blocs résiduels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant `(B, C_in, H, W) -> (B, C_out, H/2, W/2)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class SpatialSoftmax(nn.Module):
    """Couche Spatial Softmax extrayant les coordonnées attendues `(x_c, y_c)` pour chaque canal $c$.

    Entrée :
        features: Tensor `(B, C, H, W)`
    Sortie :
        expected_xy: Tensor `(B, 2 * C)` contenant `[E[x_1], E[y_1], ..., E[x_C], E[y_C]]` dans `[-1, 1]`.
    """

    def __init__(self, height: int, width: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(float(temperature))))

        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Applique `softmax(features / T)` sur `H*W` et calcule le barycentre `(pos_x, pos_y)` de chaque canal."""
        raise NotImplementedError("TODO: implémenter par Victor")


class ImpalaSpatialSoftmaxEncoder(nn.Module):
    """Encodeur visuel combinant des blocs IMPALA et une tête Spatial Softmax.

    Entrée :
        obs: Tensor `(B, C_in, 64, 64)`
    Sortie :
        features: Tensor `(B, out_dim)`
    """

    def __init__(
        self,
        in_channels: int = 9,
        channels: tuple[int, int, int] = (16, 32, 32),
        out_dim: int = 128,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.out_dim = out_dim
        # TODO (Victor): Empiler les ImpalaResidualBlocks, SpatialSoftmax(8, 8) et Linear(2 * channels[-1], out_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Retourne le vecteur de caractéristiques géométriques `(B, out_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")
