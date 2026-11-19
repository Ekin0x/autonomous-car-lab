r"""TD-MPC2 — Temporal Difference Model Predictive Control (`src/rl/online/model_based/td_mpc2.py`).

Référence :
- Hansen et al., 2022/2024 — *TD-MPC2: Scalable, Robust World Models for Continuous Control*.

Principe :
- Apprendre un modèle latent implicite sans reconstruction de pixels (**TOLD** — *Task-Oriented Latent Dynamics*) :
  1. Encodeur : $z_t = h_\theta(s_t)$
  2. Dynamique latente : $\hat{z}_{t+1} = d_\theta(z_t, a_t)$
  3. Récompense instantanée : $\hat{r}_t = R_\theta(z_t, a_t)$
  4. Valeur terminale : $\hat{Q}_t = Q_\theta(z_t, a_t)$
  5. Politique a priori : $\hat{a}_t \sim \pi_\theta(\cdot | z_t)$
- À la décision (`select_action`), planifier une séquence d'actions optimale sur un court horizon
  $H = 5$ par **MPPI** (*Model Predictive Path Integral*) guidé par la politique $\pi_\theta$ et la valeur terminale $Q_\theta$.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


class TOLDModel(nn.Module):
    """Modèle TOLD (Task-Oriented Latent Dynamics) à 5 composants couplés dans l'espace latent `z_dim`."""

    def __init__(self, obs_dim: int = 7, action_dim: int = 2, latent_dim: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        # TODO (Victor): Définir _encoder, _dynamics, _reward, _pi et un ensemble de critiques _Qs

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Projette l'observation `obs` `(B, obs_dim)` dans l'espace latent `z` `(B, latent_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def next_latent(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        r"""Prédit l'état latent suivant $\hat{z}_{t+1} = d_\theta(z_t, a_t)$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def reward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        r"""Prédit la récompense instantanée $\hat{r}_t = R_\theta(z_t, a_t)$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def policy_prior(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Échantillonne une action a priori $\hat{a} \sim \pi_\theta(\cdot | z)$ pour initialiser MPPI."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def q_value(self, z: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Évalue le double critique $(Q_1(z, a), Q_2(z, a))$."""
        raise NotImplementedError("TODO: implémenter par Victor")


class MPPIPlanner:
    """Planificateur par échantillonnage de trajectoires MPPI (Model Predictive Path Integral) dans l'espace latent."""

    def __init__(
        self,
        model: TOLDModel,
        horizon: int = 5,
        num_samples: int = 256,
        num_elites: int = 32,
        num_iterations: int = 6,
        temperature: float = 0.5,
        gamma: float = 0.99,
    ) -> None:
        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.num_iterations = num_iterations
        self.temperature = temperature
        self.gamma = gamma
        self._prev_mean: torch.Tensor | None = None

    @torch.no_grad()
    def plan(self, z0: torch.Tensor, eval_mode: bool = False) -> np.ndarray:
        r"""Exécute `num_iterations` d'optimisation MPPI/CEM à partir de l'état latent `z0` `(1, latent_dim)`.

        Étapes à coder :
            1. Initialiser la moyenne et l'écart-type de la séquence d'actions `(H, action_dim)` (warm-start avec `_prev_mean` décalé).
            2. Mélanger des trajectoires issues du `policy_prior` et de la gaussienne courante $\mathcal{N}(\mu, \sigma^2)$.
            3. Dérouler `model.next_latent` et `model.reward` sur $t = 0 \dots H-1$ + valeur terminale $\gamma^H \min Q(z_H, \pi(z_H))$.
            4. Sélectionner les `num_elites` meilleures trajectoires et mettre à jour $(\mu, \sigma)$ par moyenne pondérée $\exp(\tau \cdot G_i)$.
        """
        raise NotImplementedError("TODO: implémenter par Victor")


class TDMPC2Agent:
    """Agent TD-MPC2 complet combinant `TOLDModel` et `MPPIPlanner`."""

    def __init__(self, obs_dim: int = 7, action_dim: int = 2, latent_dim: int = 64, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.model = TOLDModel(obs_dim=obs_dim, action_dim=action_dim, latent_dim=latent_dim).to(self.device)
        self.model_target = TOLDModel(obs_dim=obs_dim, action_dim=action_dim, latent_dim=latent_dim).to(self.device)
        self.planner = MPPIPlanner(self.model)

    def select_action(self, obs: np.ndarray, eval_mode: bool = False) -> np.ndarray:
        """Encode `obs` en `z0` puis appelle `self.planner.plan(z0, eval_mode=eval_mode)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, trajectory_batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        r"""Optimise la cohérence latente $\sum_{h=1}^H \lambda^h (\|d_\theta(z_h, a_h) - \text{sg}[h_{\bar{\theta}}(s_{h+1})]\|_2^2 + L_R + L_Q)$."""
        raise NotImplementedError("TODO: implémenter par Victor")
