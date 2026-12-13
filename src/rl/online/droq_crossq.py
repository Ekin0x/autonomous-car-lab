r"""Algorithmes Haute Efficacité d'Échantillonnage : DroQ & CrossQ (`src/rl/online/droq_crossq.py`).

Objectifs :
1. **DroQ** (Hiraoka et al., 2022 — *Dropout Q-Functions for Doubly Efficient Reinforcement Learning*) :
   - Injecter du `nn.Dropout(p)` suivi de `nn.LayerNorm` dans un petit ensemble de critiques ($M=2$).
   - Permettre un ratio **UTD (Update-To-Data)** très élevé ($G = 20$ mises à jour de gradient du critique
     par pas d'environnement) sans divergence des valeurs Q.
2. **CrossQ** (Bhatt et al., 2024 — *CrossQ: Batch Normalization in Deep Reinforcement Learning for Greater Sample Efficiency and Simplicity*) :
   - Supprimer complètement les réseaux cibles (`target_networks`) !
   - Utiliser `BatchRenorm1d` en faisant passer **simultanément** le batch courant $(s, a)$ et le batch
     suivant $(s', a' \sim \pi(\cdot|s'))$ concaténés `torch.cat([sa, next_sa], dim=0)` dans le critique.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
        self.hidden_dim = hidden_dim
        self.dropout_p = dropout_p

        def _make_q() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim),
                nn.Dropout(p=dropout_p),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(p=dropout_p),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        self.q1 = _make_q()
        self.q2 = _make_q()

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retourne `(q1, q2)` avec bruit de dropout actif (y compris lors du calcul de la cible TD)."""
        state_action = torch.cat([state, action], dim=-1)
        return self.q1(state_action), self.q2(state_action)


class DroQAgent:
    """Agent DroQ à ratio Update-To-Data élevé (`utd_ratio = 5` par défaut pour vitesse Colab T4)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        utd_ratio: int = 5,
        dropout_p: float = 0.01,
        lr: float = 3e-4,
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
        self.target_entropy = -float(action_dim)

        self.actor = SquashedGaussianActor(state_dim, action_dim).to(self.device)
        self.critic = DroQCritic(state_dim, action_dim, dropout_p=dropout_p).to(self.device)
        self.critic_target = DroQCritic(state_dim, action_dim, dropout_p=dropout_p).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        # Dans DroQ, le dropout reste actif (mode train) sur critic et critic_target !
        self.critic.train()
        self.critic_target.train()

        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        self.buffer = ContinuousReplayBuffer(buffer_capacity, state_dim, action_dim)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sélectionne une action continue dans `[-1, 1]^2` via `self.actor`."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.actor.sample(state_t, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, batch_size: int = 256) -> Dict[str, float]:
        """Exécute `self.utd_ratio` mises à jour du critique DroQ pour 1 mise à jour de l'acteur."""
        alpha = self.log_alpha.exp().detach()
        critic_loss_val = 0.0

        # 1 seul transfert CPU -> GPU pour tous les UTD mini-batches (beaucoup plus rapide sur T4 !)
        big_batch = self.buffer.sample(batch_size * self.utd_ratio, device=self.device)
        all_states = big_batch["states"]
        all_actions = big_batch["actions"]
        all_rewards = big_batch["rewards"]
        all_next_states = big_batch["next_states"]
        all_dones = big_batch["dones"]

        # 1. UTD mises à jour successives du critique + Polyak
        for u in range(self.utd_ratio):
            s0, s1 = u * batch_size, (u + 1) * batch_size
            states = all_states[s0:s1]
            actions = all_actions[s0:s1]
            rewards = all_rewards[s0:s1]
            next_states = all_next_states[s0:s1]
            dones = all_dones[s0:s1]

            with torch.no_grad():
                next_actions, next_log_prob = self.actor.sample(next_states)
                q1_next, q2_next = self.critic_target(next_states, next_actions)
                min_q_next = torch.min(q1_next, q2_next) - alpha * next_log_prob
                target_q = rewards + self.gamma * (1.0 - dones) * min_q_next

            q1_pred, q2_pred = self.critic(states, actions)
            loss_critic = F.mse_loss(q1_pred, target_q) + F.mse_loss(q2_pred, target_q)

            self.critic_optimizer.zero_grad(set_to_none=True)
            loss_critic.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
            self.critic_optimizer.step()

            with torch.no_grad():
                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.lerp_(param.data, self.tau)

            critic_loss_val = float(loss_critic.item())

        # 2. UNE seule mise à jour de l'acteur et de la température alpha après les UTD updates critiques
        last_states = all_states[-batch_size:]
        for p in self.critic.parameters():
            p.requires_grad = False

        new_actions, log_prob = self.actor.sample(last_states)
        q1_pi, q2_pi = self.critic(last_states, new_actions)
        loss_actor = (alpha * log_prob - torch.min(q1_pi, q2_pi)).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
        self.actor_optimizer.step()

        for p in self.critic.parameters():
            p.requires_grad = True

        loss_alpha = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.log_alpha_optimizer.zero_grad(set_to_none=True)
        loss_alpha.backward()
        self.log_alpha_optimizer.step()

        return {
            "loss_critic": critic_loss_val,
            "loss_actor": float(loss_actor.item()),
            "alpha": float(self.log_alpha.exp().item()),
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "state_dim": self.state_dim,
            },
            out,
        )
        return out

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        if "log_alpha" in ckpt:
            self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))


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

        self.gamma = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_std", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applique la Batch Renormalization sur `x` `(B, num_features)`."""
        if self.training and x.size(0) > 1:
            batch_mean = x.mean(dim=0)
            batch_std = torch.sqrt(x.var(dim=0, unbiased=False) + self.eps)

            # Facteurs de correction r et d figés (stop-gradient, papier Ioffe 2017)
            r = torch.clamp(batch_std.detach() / (self.running_std + self.eps), 1.0 / self.r_max, self.r_max)
            d = torch.clamp((batch_mean.detach() - self.running_mean) / (self.running_std + self.eps), -self.d_max, self.d_max)

            x_norm = ((x - batch_mean) / batch_std) * r + d

            with torch.no_grad():
                self.running_mean.mul_(1.0 - self.momentum).add_(self.momentum * batch_mean)
                self.running_std.mul_(1.0 - self.momentum).add_(self.momentum * batch_std)
        else:
            x_norm = (x - self.running_mean) / (self.running_std + self.eps)

        return self.gamma * x_norm + self.bias


class CrossQCritic(nn.Module):
    """Critique CrossQ sans réseau cible, évaluant conjointement `(s, a)` et `(s', a')`."""

    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 512) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        def _make_q() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim),
                BatchRenorm1d(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                BatchRenorm1d(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        self.q1 = _make_q()
        self.q2 = _make_q()

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Passe avant simple (utilisée en mode `eval()` lors de la mise à jour de l'acteur)."""
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)

    def forward_joint(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        next_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Passe avant conjointe alignant les statistiques de batch de `(s, a)` et `(s', a')`."""
        self.train()
        cat_s = torch.cat([state, next_state], dim=0)
        cat_a = torch.cat([action, next_action], dim=0)
        cat_sa = torch.cat([cat_s, cat_a], dim=-1)

        q1_all = self.q1(cat_sa)
        q2_all = self.q2(cat_sa)

        q1, q1_next = torch.chunk(q1_all, 2, dim=0)
        q2, q2_next = torch.chunk(q2_all, 2, dim=0)

        return q1, q2, q1_next.detach(), q2_next.detach()


class CrossQAgent:
    """Agent CrossQ (Bhatt et al., 2024) : UTD=1, pas de réseau cible, convergence ultra-rapide."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        buffer_capacity: int = 100_000,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.device = torch.device(device)
        self.target_entropy = -float(action_dim)

        self.actor = SquashedGaussianActor(state_dim, action_dim).to(self.device)
        self.critic = CrossQCritic(state_dim, action_dim).to(self.device)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        self.buffer = ContinuousReplayBuffer(buffer_capacity, state_dim, action_dim)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sélectionne une action continue dans `[-1, 1]^2` via `self.actor`."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.actor.sample(state_t, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, batch_size: int = 256) -> Dict[str, float]:
        """Met à jour `critic` via `forward_joint` (sans target network) puis `actor` et `alpha`."""
        batch = self.buffer.sample(batch_size, device=self.device)
        states = batch["states"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_states = batch["next_states"]
        dones = batch["dones"]

        alpha = self.log_alpha.exp().detach()

        # 1. Mise à jour du critique via passe conjointe (s, a) + (s', a') SANS réseau cible !
        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_states)

        q1, q2, q1_next, q2_next = self.critic.forward_joint(states, actions, next_states, next_actions)
        with torch.no_grad():
            target_q = rewards + self.gamma * (1.0 - dones) * (torch.min(q1_next, q2_next) - alpha * next_log_prob)

        loss_critic = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_optimizer.zero_grad()
        loss_critic.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
        self.critic_optimizer.step()

        # 2. Mise à jour de l'acteur en mode eval() sur le critique (ne modifie pas les running stats BatchRenorm)
        self.critic.eval()
        for p in self.critic.parameters():
            p.requires_grad = False

        new_actions, log_prob = self.actor.sample(states)
        q1_pi, q2_pi = self.critic(states, new_actions)
        loss_actor = (alpha * log_prob - torch.min(q1_pi, q2_pi)).mean()

        self.actor_optimizer.zero_grad()
        loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
        self.actor_optimizer.step()

        for p in self.critic.parameters():
            p.requires_grad = True
        self.critic.train()

        # 3. Ajustement automatique de la température alpha
        loss_alpha = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.log_alpha_optimizer.zero_grad()
        loss_alpha.backward()
        self.log_alpha_optimizer.step()

        return {
            "loss_critic": float(loss_critic.item()),
            "loss_actor": float(loss_actor.item()),
            "alpha": float(self.log_alpha.exp().item()),
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "state_dim": self.state_dim,
            },
            out,
        )
        return out

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "log_alpha" in ckpt:
            self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
