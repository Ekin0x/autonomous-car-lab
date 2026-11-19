r"""DrQ-v2 — Data-Regularized Q-v2 pour le RL Visuel Continu (`src/rl/online/visual_rl/drq_v2.py`).

Référence :
- Yarats et al., 2021 — *Mastering Visual Continuous Control: Improved Data-Augmented Reinforcement Learning*.

Principe :
- Appliquer une augmentation spatiale différentiable sur GPU (`RandomShiftsAug`, $\pm 4$ pixels par
  réplication des bords et interpolation bilinéaire `F.grid_sample`) à la fois sur $o_t$ et $o_{t+1}$.
- Partager l'encodeur CNN entre l'acteur DDPG/TD3 et le double critique, mais **bloquer le gradient
  de l'acteur** vers l'encodeur CNN (seul le critique met à jour les poids de l'encodeur).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RandomShiftsAug(nn.Module):
    r"""Augmentation GPU de décalage aléatoire $\pm \text{pad}$ pixels sur un batch d'images `(B, C, H, W)`."""

    def __init__(self, pad: int = 4) -> None:
        super().__init__()
        self.pad = int(pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applique un padding par réplication des bords puis échantillonne une grille décalée de taille `(H, W)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class DrQv2Encoder(nn.Module):
    """Encodeur CNN DrQ-v2 prenant un stack de frames `(B, 3 * frame_stack, 64, 64)`."""

    def __init__(self, in_channels: int = 9, repr_dim: int = 256) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.repr_dim = repr_dim
        # TODO (Victor): Définir les 4 couches Conv2d + ReLU + projection vers repr_dim + LayerNorm + Tanh

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Normalise `obs / 255.0 - 0.5` et retourne le vecteur latent `(B, repr_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class DrQv2Agent:
    """Agent DrQ-v2 combinant `RandomShiftsAug`, `DrQv2Encoder`, acteur déterministe à bruit programmé et double critique."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int] = (9, 64, 64),
        action_dim: int = 2,
        trunk_dim: int = 50,
        hidden_dim: int = 256,
        lr: float = 1e-4,
        gamma: float = 0.99,
        tau: float = 0.01,
        device: str = "cpu",
    ) -> None:
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        self.aug = RandomShiftsAug(pad=4).to(self.device)
        self.encoder = DrQv2Encoder(in_channels=obs_shape[0]).to(self.device)
        # TODO (Victor): Initialiser actor, critic, critic_target et les deux optimiseurs (encoder+critic, actor)

    def select_action(self, obs: np.ndarray, step: int, eval_mode: bool = False) -> np.ndarray:
        r"""Encode l'image `(C, 64, 64)` et calcule l'action avec bruit d'exploration décroissant $\sigma(t)$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, batch: Dict[str, torch.Tensor], step: int) -> Dict[str, float]:
        """Augmente `obs` et `next_obs` avec `self.aug`, met à jour `encoder + critic`, puis `actor` (avec `z.detach()`)."""
        raise NotImplementedError("TODO: implémenter par Victor")
