r"""DAgger — Dataset Aggregation pour l'Apprentissage par Imitation (`src/rl/offline/dagger.py`).

Référence :
- Ross, Gordon & Bagnell, 2011 — *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*.

Principe :
- Au lieu d'entraîner une politique uniquement sur les trajectoires parfaites de l'expert (Behavioral
  Cloning sujet à la dérive covariée en $O(T^2 \epsilon)$), DAgger déroule à l'itération $i$ une politique
  mixte $\pi_i = \beta_i \pi^* + (1 - \beta_i) \hat{\pi}_i$, interroge l'expert $\pi^*(s_t)$ sur **tous les
  états réellement visités** par l'apprenant, agrège $\mathcal{D} \leftarrow \mathcal{D} \cup \mathcal{D}_i$,
  puis ré-entraîne $\hat{\pi}_{i+1}$ sur l'ensemble du dataset agrégé $\mathcal{D}$.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class ImitationPolicyNetwork(nn.Module):
    r"""Réseau de politique d'imitation $\hat{\pi}_\theta(s) \in [-1, 1]^2$."""

    def __init__(self, state_dim: int = 11, action_dim: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        # TODO (Victor): Définir l'architecture MLP (ou CNN+MLP) produisant une action dans [-1, 1]^2

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Prédit l'action experte `(B, action_dim)` à partir de `state` `(B, state_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class DAggerTrainer:
    """Orchestrateur de la boucle d'agrégation interactive de dataset DAgger."""

    def __init__(
        self,
        state_dim: int,
        expert_controller: Any,
        action_dim: int = 2,
        lr: float = 1e-3,
        beta_decay: float = 0.7,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.expert = expert_controller
        self.beta_decay = beta_decay
        self.device = torch.device(device)

        self.policy = ImitationPolicyNetwork(state_dim=state_dim, action_dim=action_dim).to(self.device)
        self.aggregated_states: List[np.ndarray] = []
        self.aggregated_expert_actions: List[np.ndarray] = []

    def compute_beta(self, dagger_iter: int) -> float:
        r"""Calcule le coefficient de mélange $\beta_i \in [0, 1]$ à l'itération `dagger_iter` (ex: $\beta_0 = 1$, $\beta_i = p^i$)."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def collect_and_query_expert(
        self,
        env: Any,
        num_steps: int,
        beta: float,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        r"""Déroule la politique mixte $\beta \pi^* + (1 - \beta) \hat{\pi}_\theta$ dans `env` et collecte $(s_t, \pi^*(s_t))$.

        Étapes à coder :
            1. Pour chaque pas $t$, calculer `a_expert = self.expert.predict(obs)[0]` et `a_learner = self.select_action(obs['state'])`.
            2. Appliquer dans l'environnement `a_exec = a_expert` avec probabilité `beta`, sinon `a_learner`.
            3. Stocker `(obs['state'], a_expert)` dans `self.aggregated_states` et `self.aggregated_expert_actions`.
        """
        raise NotImplementedError("TODO: implémenter par Victor")

    def train_policy_epoch(self, batch_size: int = 64) -> float:
        """Entraîne `self.policy` par régression supervisée sur l'intégralité du buffer agrégé."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def select_action(self, state: np.ndarray) -> np.ndarray:
        r"""Inférence de la politique apprise $\hat{\pi}_\theta(s)$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"policy": self.policy.state_dict(), "n_samples": len(self.aggregated_states)}, out)
        return out
