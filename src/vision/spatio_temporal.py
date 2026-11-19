"""Architecture 5 : Vision Spatio-Temporelle (`src/vision/spatio_temporal.py`).

Objectif :
- Exploiter une séquence temporelle de $T$ images consécutives `(B, T, 3, 64, 64)` afin d'estimer
  non seulement la géométrie statique (`lateral_error`, `heading_error`, `curvature`), mais aussi
  des quantités dynamiques inobservables sur une seule frame (`v`, `yaw_rate`, `slip_angle` / glisse).
- Supporte deux variantes au choix : **Frame-Stacking 3D/2D** ou **ConvLSTM / GRU Récurrent**.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from src.vision.base import BaseVisionModel


class ConvLSTMCell(nn.Module):
    """Cellule ConvLSTM 2D maintenant un état caché spatial `(h_t, c_t)` de forme `(B, C_hidden, H, W)`."""

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.gates_conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

    def forward(
        self,
        x_t: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Met à jour `(h_t, c_t)` à partir de la carte de caractéristiques courante `x_t` `(B, C_in, H, W)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class SpatioTemporalVisionModel(BaseVisionModel):
    """Modèle de perception spatio-temporelle prenant une séquence `(B, T, 3, 64, 64)`.

    Entrée :
        x_seq: Tensor `(B, T, 3, 64, 64)` float32 dans `[0, 1]` (ex: $T = 4$ frames successives).
    Sortie :
        pred_state: Tensor `(B, state_dim)` float32 (ex: `[v, yaw_rate, lat_err, head_err, curv_1]`).
    """

    def __init__(self, seq_len: int = 4, state_dim: int = 5, hidden_dim: int = 128) -> None:
        super().__init__(model_name="spatio_temporal", state_dim=state_dim)
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        # TODO (Victor): Définir l'extracteur CNN par frame + module temporel (ConvLSTMCell ou nn.GRU) + tête MLP

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Passe avant sur une séquence `(B, T, 3, 64, 64) -> (B, state_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule la perte de prédiction sur `batch['sequence']` et `batch['target_full_state']`."""
        raise NotImplementedError("TODO: implémenter par Victor")
