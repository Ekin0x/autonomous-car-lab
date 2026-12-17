r"""Algorithmes de Contrôle Continu Standard : PPO, TD3, SAC (`src/rl/online/continuous_algos.py`).

Fournit :
- La plomberie complète de buffers (`ContinuousReplayBuffer` pour off-policy TD3/SAC/DroQ/CrossQ,
  structure `RolloutBuffer` pour on-policy PPO) et de persistance (`save` / `load`).
- Les squelettes architecturaux typés à compléter par Victor :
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
        """Enregistre une transition dans le buffer circulaire (plomberie prête à l'emploi)."""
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
        )
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))  # log(σ) appris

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
        action_log_std = self.actor_log_std.expand_as(action_mean)
        state_value = self.critic_v(state)
        return action_mean, action_log_std, state_value

    def evaluate_actions(
        self, states: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retourne `(log_probs, state_values, entropy)` pour la perte PPO."""
        action_mean, action_log_std, state_values = self.forward(states)
        dist = torch.distributions.Normal(action_mean, action_log_std.exp())
        # FIX: Utiliser `keepdim=False` (forme `(B,)`) ou s'assurer que `batch_old_log_probs` et `batch_advantages`
        # ont exactement la même forme `(B, 1)` dans `update()`, sinon `(B, 1) * (B,)` fait un broadcasting `(B, B)` !
        log_probs = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True) #Je comprends pas bien de qu'on fait ici, que ce soit la méthode .entropy ou l'idée
        return log_probs, state_values, entropy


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
        """Échantillonne une action et retourne `(action, log_prob, value)`."""
        state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            action_mean, action_log_std, state_value = self.ac(state)
            dist = torch.distributions.Normal(action_mean, action_log_std.exp())
            if deterministic:
                action = action_mean
            else:
                action = dist.sample() #C'est quoi .sample ?
            log_prob = dist.log_prob(action).sum(dim=-1).item() #C'est quoi .item ?
            return action.cpu().numpy().flatten(), log_prob, state_value.item()
          
    def compute_gae(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_value: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""Calcule les avantages $\hat{A}_t$ et les cibles de valeur $R_t = \hat{A}_t + V(s_t)$ via GAE($\gamma, \lambda$)."""
        advantages = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
                next_non_terminal = 1.0 - dones[t]
            else:
                next_value = values[t + 1]
                # FIX: Doit être `1.0 - dones[t]` (car `dones[t]` indique si l'étape t mène à un état terminal s_{t+1})
                next_non_terminal = 1.0 - dones[t + 1]
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages[t] = gae
        returns = advantages + values
        return advantages, returns

    def update(self, rollout_batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        r"""Optimise l'objectif surrogate clippé $L^{\text{CLIP}} - c_1 L^{VF} + c_2 S[\pi_\theta]$ sur K époques."""
        # FIX: Envoyer les tenseurs du batch sur `self.device`
        advantages = rollout_batch["advantages"]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        states = rollout_batch["states"]
        actions = rollout_batch["actions"]
        old_log_probs = rollout_batch["log_probs"]
        returns = rollout_batch["returns"]

        batch_size = 64
        num_updates = states.size(0) // batch_size

        for _ in range(10):  # Nombre d'époques
            indices = torch.randperm(states.size(0))
            states = states[indices]
            actions = actions[indices]
            old_log_probs = old_log_probs[indices]
            returns = returns[indices]
            # FIX: Tu as oublié de mélanger `advantages = advantages[indices]` ici ! Sinon chaque état reçoit l'avantage d'un autre !

            for i in range(num_updates):
                start = i * batch_size
                end = start + batch_size
                #On définit un intervalle de batch qu'on va replay
                batch_states = states[start:end]
                batch_actions = actions[start:end]
                batch_old_log_probs = old_log_probs[start:end]
                batch_returns = returns[start:end]
                batch_advantages = advantages[start:end]

                log_probs, state_values, entropy = self.ac.evaluate_actions(batch_states, batch_actions)
                #On appelle le critic
                # FIX: Vérifier que `log_probs` et `batch_old_log_probs` ont la même shape (ex: `.squeeze(-1)`)
                ratios = torch.exp(log_probs - batch_old_log_probs)

                surr1 = ratios * batch_advantages #Premier terme du min dans le cours
                surr2 = torch.clamp(ratios, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * batch_advantages #Le terme dans le clip du cours
                policy_loss = -torch.min(surr1, surr2).mean() #On prend le min et on fait l'espérance empirique sur le batch
                value_loss = nn.functional.mse_loss(state_values.squeeze(-1), batch_returns)
                entropy_loss = -entropy.mean()

                loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss #la loss c'est ducoup celle de la politique 
                #qu'on cherche et celle du modèle critique on ajoute aussi l'entropie comme une loss L1 / L2

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy_loss": entropy_loss.item(), #La méthode .item() toujours pas claire
        }

    # FIX: Ajouter les méthodes `save(self, path)` et `load(self, path)` pour sauvegarder les checkpoints dans Colab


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
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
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
        q1 = self.q1_net(sa)
        q2 = self.q2_net(sa)
        return q1, q2        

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
        self.critic = TwinQCritic(state_dim, action_dim).to(self.device)
        self.critic_target = TwinQCritic(state_dim, action_dim).to(self.device)
        self.buffer = ContinuousReplayBuffer(buffer_capacity, state_dim, action_dim)
        # FIX: Copier les poids initiaux dans `actor_target` et `critic_target` (`load_state_dict`)
        # et créer `self.actor_optimizer` + `self.critic_optimizer` (Adam) !

    def select_action(self, state: np.ndarray, exploration_noise: float = 0.1) -> np.ndarray:
        r"""Retourne $\text{clip}(\mu_\phi(s) + \mathcal{N}(0, \sigma^2), -1, 1)$."""
        state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            action = self.actor(state).cpu().numpy().flatten()
            action = np.clip(action + np.random.normal(0, exploration_noise, size=self.action_dim), -1, 1)
            # FIX: `action` est déjà un np.ndarray clippé dans [-1, 1] ! Les 3 lignes ci-dessous cassent :
            # `action.clamp(action, -1, 1)` a un arg en trop et il faut retourner un `np.ndarray` (pas un Tensor GPU).
            action = torch.from_numpy(action).float()
            action = action.clamp(action, -1, 1)  # Clip pour rester dans l'espace d'action
        return action.unsqueeze(0).to(self.device)

    def update(self, batch_size: int = 256) -> Dict[str, float]:
        """Met à jour le double critique avec target policy smoothing, puis l'acteur tous les `policy_delay` pas."""
        self.total_it += 1
        batch = self.buffer.sample(batch_size, device=self.device)
        state, action, reward, next_state, done = batch["states"], batch["actions"], batch["rewards"], batch["next_states"], batch["dones"]
        # FIX: `with torch.no_grad():` ne doit entourer QUE le calcul de `q_target_bellman` (lignes ci-dessous) !
        # Ici il englobe `critic_loss.backward()` et `actor_loss.backward()`, ce qui fait planter PyTorch.
        with torch.no_grad():
            action_cible = self.actor_target(next_state)
            sigma_policy = self.policy_noise 
            c = self.noise_clip
            # FIX: Utiliser `torch.randn_like(action_cible)` (sinon crash sur GPU en ajoutant un array NumPy à un Tensor CUDA)
            noise = np.clip(sigma_policy * np.random.randn(*action_cible.shape), -c, c)
            action_cible += noise
            action_cible = torch.clamp(action_cible, -1, 1)
            (q1_next, q2_next) = self.critic_target(next_state, action_cible)
            q_next = torch.min(q1_next, q2_next)
            q_target_bellman = reward + self.gamma * (1 - done) * q_next

            # FIX: Désindenter tout ce bloc pour sortir de `with torch.no_grad():` !
            q1, q2 = self.critic(state, action)
            critic_loss_q1 = nn.functional.mse_loss(q1, q_target_bellman)
            critic_loss_q2 = nn.functional.mse_loss(q2, q_target_bellman)
            critic_loss = critic_loss_q1 + critic_loss_q2
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            self.critic_optimizer.step()

            if self.total_it % self.policy_delay == 0:
                actor_loss = - self.critic.q1(state, self.actor(state)).mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                # FIX: Mettre la mise à jour Polyak dans `with torch.no_grad():` ET ne pas oublier de mettre à jour `self.actor_target` aussi !
                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data) #Pas compris ce qu'il s'est passé ici

        # FIX: Quand `total_it % policy_delay != 0`, `actor_loss` n'est pas défini (`UnboundLocalError`) !
        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
        }

    # FIX: Ajouter `save(self, path)` et `load(self, path)`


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
        log_std = self.log_std_head(x).clamp(-20, 2)

        std = log_std.exp() # Je construis ma loi normale
        # FIX:
        # 1) Si `deterministic`: retourner `torch.tanh(mean)` et un `log_prob` de zéros.
        # 2) Sinon: garder `u = normal.rsample()`, `action = torch.tanh(u)`, puis calculer
        #    `log_prob = (normal.log_prob(u) - torch.log(1 - action.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)`
        #    sans écraser `action` ! Et retourner le tuple `(action, log_prob)` (plus définir `forward = sample`).
        if deterministic:
            action = mean
        else:
            action = torch.distributions.Normal(mean, std).rsample()  # Reparametrization trick
            action = torch.tanh(action)  # Squash to [-1, 1]
            action = log_std - torch.log(1-action.pow(2) + 1e-6)

        return action

class SACAgent:
    r"""Agent Soft Actor-Critic (Haarnoja et al., 2018) avec réglage automatique de la température $\alpha$."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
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
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.buffer = ContinuousReplayBuffer(buffer_capacity, state_dim, action_dim)
        # FIX: Copier `self.critic` dans `self.critic_target` (`load_state_dict`)
        # et créer `self.actor_optimizer`, `self.critic_optimizer`, `self.log_alpha_optimizer` !

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sélectionne une action continue dans `[-1, 1]^2`."""
        # FIX: Typo `.floate()` -> `.float()`, et appeler `action, _ = self.actor.sample(...)` (pas `self.sample`)
        state = torch.from_numpy(state).floate().unsqueeze(0).to(self.device)
        with torch.no_grad():
            x = self.sample(state, deterministic=deterministic).squeeze(0)
            return x.cpu().numpy()
            


    def update(self, batch_size: int = 256) -> Dict[str, float]:
        r"""Met à jour `(Q_1, Q_2)`, l'acteur $\pi_\phi$, la température $\alpha$ et le réseau cible Polyak."""
        assert(self.buffer.size >= batch_size), "Pas assez de transitions dans le buffer pour l'échantillonnage."
        batch = self.buffer.sample(batch_size, device=self.device)
        states, actions, rewards, next_states, dones = batch["states"], batch["actions"], batch["rewards"], batch["next_states"], batch["dones"]

        # FIX: Mettre le calcul de la cible Bellman (4 lignes ci-dessous) dans `with torch.no_grad():` !
        # FIX: Utiliser `next_action` au lieu de `x` (inexistant), `torch.min(q1, q2)` au lieu de `min(q1, q2)`,
        # et `alpha = self.log_alpha.exp().detach()` au lieu de `self.alpha` (inexistant).
        action, next_log_prob = self.actor(next_states)
        q1, q2 = self.critic_target(next_states, x)
        q = min(q1, q2) - self.alpha * next_log_prob
        q = rewards + self.gamma * (1 - dones) * q #cible de bellman pour le critic

        q1_pred, q2_pred = self.critic(states, actions)
        critic_loss = nn.functional.mse_loss(q1_pred, q) + nn.functional.mse_loss(q2_pred, q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        #maj de l'acteur
        # FIX: Geler `self.critic.parameters()` AVANT d'appeler `self.critic(states, action)`,
        # ET penser à les dégeler (`requires_grad = True`) juste après `self.actor_optimizer.step()` !
        action, log_prob = self.actor(states)
        q1_actor, q2_actor = self.critic(states, action)

        #on gel le critique pour ne pas propager le gradient à travers lui
        for param in self.critic.parameters():
            param.requires_grad = False

        # FIX: Formule SAC : `loss_actor = (alpha * log_prob - torch.min(q1_actor, q2_actor)).mean()`
        # (pas `action * log_prob`, et il faut `.mean()` pour obtenir un scalaire différentiable !)
        loss_actor = action * log_prob - torch.min(q1_actor, q2_actor)

        self.actor_optimizer.zero_grad()
        loss_actor.backward()
        self.actor_optimizer.step()

        loss_alpha = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.log_alpha_optimizer.zero_grad()
        loss_alpha.backward()
        self.log_alpha_optimizer.step()

        #mise à jour douce (FIX: entourer de `with torch.no_grad():`)
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": loss_actor.item(),
            "alpha_loss": loss_alpha.item(),
            "alpha": self.log_alpha.exp().item(),}

    # FIX: Ajouter `save(self, path)` et `load(self, path)`
