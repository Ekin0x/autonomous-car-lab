r"""Algorithmes Haute Efficacité d'Échantillonnage : DroQ & CrossQ (`src/rl/online/droq_crossq.py`).

Objectifs :
1. **DroQ** (Hiraoka et al., 2022 — *Dropout Q-Functions for Doubly Efficient Reinforcement Learning*) :
   - Injecter du `nn.Dropout(p)` suivi de `nn.LayerNorm` dans un petit ensemble de critiques ($M=2$).
   - Permettre un ratio **UTD (Update-To-Data)** très élevé ($G = 20$ mises à jour de gradient par pas d'environnement) sans divergence des valeurs Q.
2. **CrossQ** (Bhatt et al., 2024 — *CrossQ: Batch Normalization in Deep Reinforcement Learning for Greater Sample Efficiency and Simplicity*) :
   - Supprimer complètement les réseaux cibles (`target_networks`) !
   - Utiliser `BatchRenorm1d` (ou BatchNorm conjointe) en faisant passer **simultanément** le batch courant $(s, a)$ et le batch suivant $(s', a' \sim \pi(\cdot|s'))$ concaténés `torch.cat([sa, next_sa], dim=0)` dans le critique.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.rl.online.continuous_algos import ContinuousReplayBuffer, SquashedGaussianActor


class DroQCritic(nn.Module):
    """Double Critique DroQ équipé de `Dropout(p)` + `LayerNorm` à chaque couche cachée."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        hidden_dim: int = 256,
        dropout_p: float = 0.01,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.dropout_p = dropout_p
        # TODO (Victor): Construire q1 et q2 avec [Linear -> Dropout(dropout_p) -> LayerNorm -> ReLU] x 2 -> Linear(1)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retourne `(q1, q2)` avec bruit de dropout actif (y compris lors du calcul de la cible TD)."""
        raise NotImplementedError("TODO: implémenter par Victor")


class DroQAgent:
    """Agent DroQ à ratio Update-To-Data élevé (`utd_ratio = 20`)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        utd_ratio: int = 20,
        dropout_p: float = 0.01,
        gamma: float = 0.99,
        tau: float = 0.005,
        buffer_capacity: int = 100_000,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.utd_ratio = int(utd_ratio)
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        self.actor = SquashedGaussianActor(state_dim, action_dim).to(self.device)
        self.critic = DroQCritic(state_dim, action_dim, dropout_p=dropout_p).to(self.device)
        self.critic_target = DroQCritic(state_dim, action_dim, dropout_p=dropout_p).to(self.device)
        self.buffer = ContinuousReplayBuffer(buffer_capacity, state_dim, action_dim)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sélectionne une action via `self.actor`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, batch_size: int = 256) -> Dict[str, float]:
        """Exécute `self.utd_ratio` mises à jour du critique DroQ pour 1 mise à jour de l'acteur."""
        raise NotImplementedError("TODO: implémenter par Victor")


class BatchRenorm1d(nn.Module):
    """Couche Batch Renormalization 1D (Ioffe, 2017) stabilisant les statistiques sur distributions non-stationnaires."""

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.01,
        r_max: float = 3.0,
        d_max: float = 5.0,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.r_max = r_max
        self.d_max = d_max
        # TODO (Victor): Initialiser weight (gamma), bias (beta) et les buffers running_mean / running_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applique la Batch Renormalization sur `x` `(B, num_features)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class CrossQCritic(nn.Module):
    """Critique CrossQ sans réseau cible, évaluant conjointement `(s, a)` et `(s', a')`."""

    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 512) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        # TODO (Victor): Définir deux réseaux Q utilisant BatchRenorm1d entre les couches linéaires

    def forward_joint(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        next_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Passe avant conjointe alignant les statistiques de batch de `(s, a)` et `(s', a')`.

        Étapes à coder :
            1. Concaténer `cat_s = torch.cat([state, next_state], dim=0)` et `cat_a = torch.cat([action, next_action], dim=0)`.
            2. Évaluer `q1_all, q2_all` en mode `train()`.
            3. Découper (`torch.chunk(..., 2, dim=0)`) pour retourner `(q1, q2, q1_next.detach(), q2_next.detach())`.
        """
        raise NotImplementedError("TODO: implémenter par Victor")


class CrossQAgent:
    """Agent CrossQ (Bhatt et al., 2024) : UTD=1, pas de réseau cible, convergence ultra-rapide."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        gamma: float = 0.99,
        buffer_capacity: int = 100_000,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.device = torch.device(device)

        self.actor = SquashedGaussianActor(state_dim, action_dim).to(self.device)
        self.critic = CrossQCritic(state_dim, action_dim).to(self.device)
        self.buffer = ContinuousReplayBuffer(buffer_capacity, state_dim, action_dim)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sélectionne une action via `self.actor`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, batch_size: int = 256) -> Dict[str, float]:
        """Met à jour `critic` via `forward_joint` (sans target network) puis `actor`."""
        raise NotImplementedError("TODO: implémenter par Victor")
