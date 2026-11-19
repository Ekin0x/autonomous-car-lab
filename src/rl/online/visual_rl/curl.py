r"""CURL — Contrastive Unsupervised Representations for RL (`src/rl/online/visual_rl/curl.py`).

Référence :
- Laskin et al., 2020 — *CURL: Contrastive Unsupervised Representations for Reinforcement Learning*.

Principe :
- Générer deux vues augmentées aléatoires (random crop) $x_q$ (query) et $x_k$ (key) d'un même batch d'observations.
- Encoder $q = f_\theta(x_q)$ avec l'encodeur en ligne et $k = \text{sg}[f_{\bar{\theta}}(x_k)]$ avec l'encodeur
  cible (mis à jour par moyenne mobile exponentielle EMA).
- Maximiser la similarité bilinéaire $q^T W k$ via la perte contrastive **InfoNCE** conjointement avec SAC.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn


class CURLEncoder(nn.Module):
    """Encodeur convolutif produisant un vecteur latent `(B, z_dim)` avec `LayerNorm` finale."""

    def __init__(self, in_channels: int = 9, z_dim: int = 50) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.z_dim = z_dim
        # TODO (Victor): Définir les couches Conv2d, projection linéaire vers z_dim et LayerNorm

    def forward(self, obs: torch.Tensor, detach_conv: bool = False) -> torch.Tensor:
        """Encode un batch d'images `(B, C, H, W)` en `(B, z_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class CURLHead(nn.Module):
    """Tête contrastive bilinéaire calculant les logits $q^T W k$ pour la perte InfoNCE."""

    def __init__(self, z_dim: int = 50) -> None:
        super().__init__()
        self.W = nn.Parameter(torch.rand(z_dim, z_dim))

    def compute_logits(self, z_anchor: torch.Tensor, z_pos: torch.Tensor) -> torch.Tensor:
        r"""Calcule la matrice de logits `(B, B)` : $\text{logits}_{i,j} = z_i^T W z_j^+$, soustrait le max par ligne pour stabilité."""
        raise NotImplementedError("TODO: implémenter par Victor")


class CURLSACAgent:
    """Agent couplant SAC sur pixels et perte contrastive auxiliaire CURL (InfoNCE)."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int] = (9, 64, 64),
        action_dim: int = 2,
        z_dim: int = 50,
        encoder_tau: float = 0.05,
        device: str = "cpu",
    ) -> None:
        self.obs_shape = obs_shape
        self.action_dim = action_dim
        self.z_dim = z_dim
        self.encoder_tau = encoder_tau
        self.device = torch.device(device)

        self.encoder = CURLEncoder(in_channels=obs_shape[0], z_dim=z_dim).to(self.device)
        self.encoder_target = CURLEncoder(in_channels=obs_shape[0], z_dim=z_dim).to(self.device)
        self.curl_head = CURLHead(z_dim=z_dim).to(self.device)

    def compute_infonce_loss(self, obs_anchor: torch.Tensor, obs_pos: torch.Tensor) -> torch.Tensor:
        """Calcule la CrossEntropyLoss sur les logits `compute_logits(z_a, z_pos)` avec labels `0..B-1`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update_momentum_encoder(self) -> None:
        r"""Met à jour `self.encoder_target` par EMA : $\bar{\theta} \leftarrow (1 - \tau)\bar{\theta} + \tau \theta$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sélectionne une action à partir de l'observation image."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Optimise conjointement la perte SAC et la perte contrastive InfoNCE."""
        raise NotImplementedError("TODO: implémenter par Victor")
