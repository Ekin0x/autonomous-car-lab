r"""Algorithmes de Contrôle Continu Standard : PPO, TD3, SAC (`src/rl/online/continuous_algos.py`).

Fournit :
- `ContinuousReplayBuffer` pour off-policy (TD3, SAC, DroQ, CrossQ).
- Implémentations complètes et corrigées de Victor :
  1. `PPOAgent` (Proximal Policy Optimization : GAE $\hat{A}_t$, ratio clippé $\text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)$).
  2. `TD3Agent` (Twin Delayed DDPG : double critique $Q_{\theta_1}, Q_{\theta_2}$, target policy smoothing,
     mise à jour retardée de l'acteur).
  3. `SACAgent` (Soft Actor-Critic : politique Gaussienne écrasée par $\tanh$ avec correction du Jacobien
     $\log \pi(a|s)$ et température d'entropie $\alpha$ auto-ajustée).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinuousReplayBuffer:
    """Buffer de rejeu off-policy fonctionnel pour actions continues `(state_dim,) -> (action_dim,)`."""

    def __init__(self, capacity: int, state_dim: int, action_dim: int = 2) -> None:
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Enregistre une transition dans le buffer circulaire."""
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr, 0] = float(reward)
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr, 0] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
        """Échantillonne un mini-batch aléatoire sur `device`."""
        idx = np.random.randint(0, self.size, size=batch_size)
        return {
            "states": torch.from_numpy(self.states[idx]).to(device),
            "actions": torch.from_numpy(self.actions[idx]).to(device),
            "rewards": torch.from_numpy(self.rewards[idx]).to(device),
            "next_states": torch.from_numpy(self.next_states[idx]).to(device),
            "dones": torch.from_numpy(self.dones[idx]).to(device),
        }


# ==============================================================================
# 1. PPO (Proximal Policy Optimization)
# ==============================================================================


class ActorCriticMLP(nn.Module):
    r"""Réseau Acteur-Critique gaussien pour PPO.

    Produit la distribution $\mathcal{N}(\mu_\theta(s), \text{diag}(\sigma^2))$ et la valeur d'état $V_\phi(s)$.
    """

    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 128) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.actor_mean = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), -0.5))

        self.critic_v = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retourne `(action_mean, action_log_std, state_value)`."""
        action_mean = self.actor_mean(state)
        action_log_std = self.actor_log_std.clamp(-5.0, 1.0).expand_as(action_mean)
        state_value = self.critic_v(state)
        return action_mean, action_log_std, state_value

    def evaluate_actions(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retourne `(log_probs, state_values, entropy)` de forme `(B,)` pour la perte PPO."""
        action_mean, action_log_std, state_values = self.forward(states)
        dist = torch.distributions.Normal(action_mean, action_log_std.exp())
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, state_values.squeeze(-1), entropy


class PPOAgent:
    """Agent PPO (Schulman et al., 2017) avec estimation d'avantage généralisée (GAE)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.device = torch.device(device)
        self.ac = ActorCriticMLP(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.ac.parameters(), lr=lr)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, float, float]:
        """Échantillonne une action et retourne `(action_clipped, log_prob, value)`."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action_mean, action_log_std, state_value = self.ac(state_t)
            dist = torch.distributions.Normal(action_mean, action_log_std.exp())
            action = action_mean if deterministic else dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1).item()
            action_np = np.clip(action.cpu().numpy().flatten(), -1.0, 1.0).astype(np.float32)
            return action_np, float(log_prob), float(state_value.item())

    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_value: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""Calcule les avantages $\hat{A}_t$ et les cibles de valeur $R_t = \hat{A}_t + V(s_t)$ via GAE($\gamma, \lambda$)."""
        rewards = np.asarray(rewards, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            next_value = float(last_value) if t == len(rewards) - 1 else float(values[t + 1])
            next_non_terminal = 1.0 - float(dones[t])
            delta = float(rewards[t]) + self.gamma * next_value * next_non_terminal - float(values[t])
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def update(self, rollout_batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        r"""Optimise l'objectif surrogate clippé $L^{\text{CLIP}} - c_1 L^{VF} + c_2 S[\pi_\theta]$ sur K époques."""
        states = rollout_batch["states"].to(self.device)
        actions = rollout_batch["actions"].to(self.device)
        old_log_probs = rollout_batch["log_probs"].to(self.device).view(-1)
        returns = rollout_batch["returns"].to(self.device).view(-1)
        advantages = rollout_batch["advantages"].to(self.device).view(-1)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n_samples = states.size(0)
        batch_size = min(64, n_samples)
        last_policy_loss, last_value_loss, last_entropy_loss = 0.0, 0.0, 0.0

        for _ in range(10):
            indices = torch.randperm(n_samples, device=self.device)
            for start in range(0, n_samples, batch_size):
                idx = indices[start : start + batch_size]
                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_old_log_probs = old_log_probs[idx]
                batch_returns = returns[idx]
                batch_advantages = advantages[idx]

                log_probs, state_values, entropy = self.ac.evaluate_actions(batch_states, batch_actions)
                ratios = torch.exp(log_probs - batch_old_log_probs)

                surr1 = ratios * batch_advantages
                surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(state_values, batch_returns)
                entropy_loss = -entropy.mean()

                loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.ac.parameters(), max_norm=0.5)
                self.optimizer.step()

                last_policy_loss = float(policy_loss.item())
                last_value_loss = float(value_loss.item())
                last_entropy_loss = float(entropy_loss.item())

        return {
            "policy_loss": last_policy_loss,
            "value_loss": last_value_loss,
            "entropy_loss": last_entropy_loss,
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"ac": self.ac.state_dict(), "state_dim": self.state_dim, "action_dim": self.action_dim}, out)
        return out

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.ac.load_state_dict(ckpt["ac"])


# ==============================================================================
# 2. TD3 (Twin Delayed Deep Deterministic Policy Gradient)
# ==============================================================================


class DeterministicActor(nn.Module):
    r"""Acteur déterministe $\mu_\phi(s) \in [-1, 1]^{\text{action\_dim}}$ (sortie `tanh`)."""

    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Retourne l'action continue dans `[-1, 1]` de forme `(B, action_dim)`."""
        return self.mlp(state)


class TwinQCritic(nn.Module):
    r"""Double Critique $(Q_{\theta_1}(s, a), Q_{\theta_2}(s, a))$ partagé par TD3 et SAC."""

    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.q1_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2_net = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retourne le couple `(q1, q2)` de forme `((B, 1), (B, 1))`."""
        sa = torch.cat([state, action], dim=-1)
        return self.q1_net(sa), self.q2_net(sa)

    def q1(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        r"""Évalue uniquement $Q_{\theta_1}(s, a)$ (utilisé pour le gradient de l'acteur dans TD3)."""
        sa = torch.cat([state, action], dim=-1)
        return self.q1_net(sa)


class TD3Agent:
    """Agent TD3 (Fujimoto et al., 2018)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        buffer_capacity: int = 100_000,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.device = torch.device(device)
        self.total_it = 0

        self.actor = DeterministicActor(state_dim, action_dim).to(self.device)
        self.actor_target = DeterministicActor(state_dim, action_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = TwinQCritic(state_dim, action_dim).to(self.device)
        self.critic_target = TwinQCritic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.buffer = ContinuousReplayBuffer(buffer_capacity, state_dim, action_dim)

    def select_action(self, state: np.ndarray, exploration_noise: float = 0.1) -> np.ndarray:
        r"""Retourne $\text{clip}(\mu_\phi(s) + \mathcal{N}(0, \sigma^2), -1, 1)$."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state_t).cpu().numpy().flatten()
        if exploration_noise > 0.0:
            action = action + np.random.normal(0.0, exploration_noise, size=self.action_dim)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def update(self, batch_size: int = 256) -> Dict[str, float]:
        """Met à jour le double critique avec target policy smoothing, puis l'acteur tous les `policy_delay` pas."""
        self.total_it += 1
        batch = self.buffer.sample(batch_size, device=self.device)
        state, action, reward, next_state, done = (
            batch["states"],
            batch["actions"],
            batch["rewards"],
            batch["next_states"],
            batch["dones"],
        )

        # 1. Calcul de la cible de Bellman sans gradient
        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-1.0, 1.0)
            q1_next, q2_next = self.critic_target(next_state, next_action)
            q_next = torch.min(q1_next, q2_next)
            q_target_bellman = reward + self.gamma * (1.0 - done) * q_next

        # 2. Mise à jour du double critique (AVEC gradients !)
        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, q_target_bellman) + F.mse_loss(q2, q_target_bellman)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
        self.critic_optimizer.step()

        metrics: Dict[str, float] = {"critic_loss": float(critic_loss.item())}

        # 3. Mise à jour retardée de l'acteur + Polyak des DEUX cibles (critique ET acteur)
        if self.total_it % self.policy_delay == 0:
            for p in self.critic.parameters():
                p.requires_grad = False
            actor_loss = -self.critic.q1(state, self.actor(state)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
            self.actor_optimizer.step()
            for p in self.critic.parameters():
                p.requires_grad = True

            with torch.no_grad():
                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
                for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

            metrics["actor_loss"] = float(actor_loss.item())

        return metrics

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "actor_target": self.actor_target.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "state_dim": self.state_dim,
            },
            out,
        )
        return out

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.actor_target.load_state_dict(ckpt["actor_target"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])


# ==============================================================================
# 3. SAC (Soft Actor-Critic)
# ==============================================================================


class SquashedGaussianActor(nn.Module):
    r"""Acteur stochastique SAC : $u \sim \mathcal{N}(\mu_\phi(s), \sigma_\phi(s)^2)$, $a = \tanh(u) \in [-1, 1]$.

    Correction du log-probabilité par changement de variable :
        log pi(a|s) = log N(u; mu, sigma) - sum_i log(1 - tanh(u_i)^2 + eps)
    """

    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def sample(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Échantillonne par reparamétrisation (`rsample`) et retourne `(action_tanh, log_prob)`."""
        x = self.trunk(state)
        mean = self.mean_head(x)
        log_std = self.log_std_head(x).clamp(-20.0, 2.0)
        std = log_std.exp()

        normal = torch.distributions.Normal(mean, std)
        if deterministic:
            action = torch.tanh(mean)
            log_prob = torch.zeros((state.size(0), 1), device=state.device, dtype=state.dtype)
        else:
            u = normal.rsample()  # Reparameterization trick : u = mu + sigma * eps
            action = torch.tanh(u)
            log_prob = normal.log_prob(u) - torch.log(1.0 - action.pow(2) + 1e-6)
            log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob

    def forward(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sample(state, deterministic=deterministic)


class SACAgent:
    r"""Agent Soft Actor-Critic (Haarnoja et al., 2018) avec réglage automatique de la température $\alpha$."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        buffer_capacity: int = 100_000,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)
        self.target_entropy = -float(action_dim)

        self.actor = SquashedGaussianActor(state_dim, action_dim).to(self.device)
        self.critic = TwinQCritic(state_dim, action_dim).to(self.device)
        self.critic_target = TwinQCritic(state_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
        self.buffer = ContinuousReplayBuffer(buffer_capacity, state_dim, action_dim)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sélectionne une action continue dans `[-1, 1]^2`."""
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.actor.sample(state_t, deterministic=deterministic)
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def update(self, batch_size: int = 256) -> Dict[str, float]:
        r"""Met à jour `(Q_1, Q_2)`, l'acteur $\pi_\phi$, la température $\alpha$ et le réseau cible Polyak."""
        assert self.buffer.size >= batch_size, "Pas assez de transitions dans le buffer pour l'échantillonnage."
        batch = self.buffer.sample(batch_size, device=self.device)
        states, actions, rewards, next_states, dones = (
            batch["states"],
            batch["actions"],
            batch["rewards"],
            batch["next_states"],
            batch["dones"],
        )

        alpha = self.log_alpha.exp().detach()

        # 1. Cible de Bellman douce (sans gradient)
        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_states)
            q1_next, q2_next = self.critic_target(next_states, next_actions)
            min_q_next = torch.min(q1_next, q2_next) - alpha * next_log_prob
            q_target = rewards + self.gamma * (1.0 - dones) * min_q_next

        # 2. Mise à jour du double critique
        q1_pred, q2_pred = self.critic(states, actions)
        critic_loss = F.mse_loss(q1_pred, q_target) + F.mse_loss(q2_pred, q_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
        self.critic_optimizer.step()

        # 3. Mise à jour de l'acteur (on gèle le critique AVANT l'appel, puis on le dégèle APRÈS !)
        for param in self.critic.parameters():
            param.requires_grad = False

        new_actions, log_prob = self.actor.sample(states)
        q1_actor, q2_actor = self.critic(states, new_actions)
        loss_actor = (alpha * log_prob - torch.min(q1_actor, q2_actor)).mean()

        self.actor_optimizer.zero_grad()
        loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
        self.actor_optimizer.step()

        for param in self.critic.parameters():
            param.requires_grad = True

        # 4. Ajustement automatique de la température alpha
        loss_alpha = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.log_alpha_optimizer.zero_grad()
        loss_alpha.backward()
        self.log_alpha_optimizer.step()

        # 5. Mise à jour douce (Polyak) du critique cible
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(loss_actor.item()),
            "alpha_loss": float(loss_alpha.item()),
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
