r"""IQL (Implicit Q-Learning) & CQL (Conservative Q-Learning) (`src/rl/offline/iql_cql.py`).

Références :
1. **IQL** (Kostrikov et al., 2022 — *Offline Reinforcement Learning with Implicit Q-Learning*) :
   - Évite complètement d'évaluer $Q(s', a')$ sur des actions hors-distribution (OOD) !
   - Apprend une fonction de valeur d'état $V_\psi(s)$ par **régression d'expectile asymétrique** ($\tau_{\text{exp}} \in (0.5, 1)$, ex: $0.7$) :
     $$L_V(\psi) = \mathbb{E}_{(s,a)\sim\mathcal{D}}\big[L_2^{\tau_{\text{exp}}}\big(\min(Q_{\bar{\theta}_1}(s,a), Q_{\bar{\theta}_2}(s,a)) - V_\psi(s)\big)\big]$$
     où $L_2^\tau(u) = |\tau - \mathbb{I}(u < 0)| u^2$.
   - Met à jour le critique par MSE standard avec $V_\psi(s')$ :
     $$L_Q(\theta) = \mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\big[\big(r + \gamma V_\psi(s') - Q_\theta(s,a)\big)^2\big]$$
   - Extrait la politique par **Advantage Weighted Regression (AWR)** :
     $$L_\pi(\phi) = -\mathbb{E}_{(s,a)\sim\mathcal{D}}\big[\exp\big(\beta_{\text{awr}}(Q_{\bar{\theta}}(s,a) - V_\psi(s))\big) \log \pi_\phi(a|s)\big]$$

2. **CQL** (Kumar et al., 2020 — *Conservative Q-Learning for Offline Reinforcement Learning*) :
   - Ajoute un terme de régularisation conservateur pénalisant les valeurs Q des actions échantillonnées hors du dataset
     tout en poussant vers le haut les valeurs Q des actions du dataset :
     $$L_{\text{CQL}}(\theta) = \frac{1}{2} L_{\text{TD}}(\theta) + \alpha_{\text{cql}} \mathbb{E}_{s \sim \mathcal{D}}\Big[\log \sum_a \exp(Q_\theta(s, a)) - \mathbb{E}_{a \sim \hat{\pi}_\beta(a|s)}[Q_\theta(s, a)]\Big]$$
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from src.rl.online.continuous_algos import SquashedGaussianActor, TwinQCritic


def expectile_loss(diff: torch.Tensor, expectile: float = 0.7) -> torch.Tensor:
    r"""Calcule la perte d'expectile asymétrique $L_2^\tau(u) = |\tau - \mathbb{I}(u < 0)| \cdot u^2$.

    Args:
        diff: Tensor `u = target_q - v_pred` de forme `(B, 1)`.
        expectile: Scalaire $\tau \in (0, 1)$ (typiquement $0.7$ ou $0.8$).
    """
    raise NotImplementedError("TODO: implémenter par Victor")


class ValueNetwork(nn.Module):
    r"""Réseau de valeur d'état $V_\psi(s) \in \mathbb{R}$ utilisé par IQL."""

    def __init__(self, state_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        # TODO (Victor): Définir un MLP state_dim -> hidden_dim -> hidden_dim -> 1

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        r"""Retourne $V_\psi(s)$ de forme `(B, 1)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class IQLAgent:
    """Agent Implicit Q-Learning (Kostrikov et al., 2022) pour l'Offline RL."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        expectile: float = 0.7,
        beta_awr: float = 3.0,
        max_weight_clip: float = 100.0,
        gamma: float = 0.99,
        tau: float = 0.005,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.expectile = expectile
        self.beta_awr = beta_awr
        self.max_weight_clip = max_weight_clip
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        self.v_net = ValueNetwork(state_dim).to(self.device)
        self.critic = TwinQCritic(state_dim, action_dim).to(self.device)
        self.critic_target = TwinQCritic(state_dim, action_dim).to(self.device)
        self.actor = SquashedGaussianActor(state_dim, action_dim).to(self.device)

    def update_v(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        r"""Met à jour $V_\psi(s)$ via `expectile_loss(min(Q_target(s, a)) - V(s), self.expectile)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update_q(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        r"""Met à jour $(Q_1, Q_2)$ vers la cible $y = r + \gamma (1 - d) \text{sg}[V_\psi(s')]$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update_actor_awr(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        r"""Met à jour l'acteur par Advantage Weighted Regression avec poids $\text{clip}(\exp(\beta (Q - V)), \le 100)$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Exécute `update_v -> update_q -> update_actor_awr -> Polyak target update`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def select_action(self, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Sélectionne une action à partir de `self.actor`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "v_net": self.v_net.state_dict(),
                "critic": self.critic.state_dict(),
                "actor": self.actor.state_dict(),
            },
            out,
        )
        return out


class CQLAgent:
    r"""Agent Conservative Q-Learning (Kumar et al., 2020) basé sur SAC + pénalité logsumexp CQL($\mathcal{H}$)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        cql_alpha: float = 5.0,
        num_cql_random_actions: int = 10,
        gamma: float = 0.99,
        tau: float = 0.005,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.cql_alpha = cql_alpha
        self.num_cql_random_actions = num_cql_random_actions
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        self.critic = TwinQCritic(state_dim, action_dim).to(self.device)
        self.critic_target = TwinQCritic(state_dim, action_dim).to(self.device)
        self.actor = SquashedGaussianActor(state_dim, action_dim).to(self.device)

    def compute_cql_penalty(self, states: torch.Tensor, dataset_actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Échantillonne des actions aléatoires uniformes et selon $\pi_\phi(\cdot|s)$ pour calculer $\log\sum\exp Q(s, a) - Q(s, a_{\mathcal{D}})$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Optimise `L_TD + cql_alpha * L_CQL` sur le critique puis met à jour l'acteur SAC."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def select_action(self, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Sélectionne une action à partir de `self.actor`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"critic": self.critic.state_dict(), "actor": self.actor.state_dict()}, out)
        return out
