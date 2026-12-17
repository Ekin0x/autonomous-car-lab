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
        # FIX: Définir `self.hidden_dim = hidden_dim` ici, et corriger les typos `nn.Dropout` (majuscule) et `nn.ReLU` (majuscule)
        self.q1 = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, self.hidden_dim),
            nn.dropout(p=self.dropout_p),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLu(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.dropout(p=self.dropout_p),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLu(),
            nn.Linear(self.hidden_dim, 1)
        )

        self.q2 = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, self.hidden_dim),
            nn.dropout(p=self.dropout_p),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLu(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.dropout(p=self.dropout_p),
            nn.LayerNorm(self.hidden_dim),
            nn.ReLu(),
            nn.Linear(self.hidden_dim, 1)
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retourne `(q1, q2)` avec bruit de dropout actif (y compris lors du calcul de la cible TD)."""
        # FIX: `torch.cat([state, action], dim=-1)` (il faut des crochets `[]`) et `self.q1(state_action)` (pas `training=True`)
        state_action = torch.cat(state,action, dim=-1)
        q1 = self.q1(state_action, training=True)
        q2 = self.q2(state_action, training=True)
        return q1,q2


class DroQAgent:
    """Agent DroQ à ratio Update-To-Data élevé (`utd_ratio = 20`)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        utd_ratio: int = 20,  # ASTUCE: tu peux mettre 5 pour entraîner 4x plus vite sur Colab T4 !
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
        # FIX: Copier `critic` -> `critic_target`, définir `self.log_alpha`, `self.target_entropy = -float(action_dim)`,
        # et créer `self.actor_optimizer`, `self.critic_optimizer`, `self.log_alpha_optimizer` !

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sélectionne une action via `self.actor`."""
        state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            # FIX: `self.actor.sample(...)` renvoie un tuple `(action, log_prob)` et `torch.to_numpy` n'existe pas -> `action.squeeze(0).cpu().numpy()`
            action = self.actor(state, deterministic = deterministic).squeeze(0) #Je comprends pas pourquoi aussi souvent ou squeeze puis unsqueeze
            return torch.to_numpy(action.cpu())


    def update(self, batch_size: int = 256) -> Dict[str, float]:
        """Exécute `self.utd_ratio` mises à jour du critique DroQ pour 1 mise à jour de l'acteur."""
        # FIX:
        # 1) `self.buffer.sample(batch_size, device=self.device)` renvoie déjà des Tenseurs avec clés au pluriel (`"states"`, `"actions"`, `"rewards"`, `"next_states"`, `"dones"`).
        # 2) Dans la boucle `for i in range(self.utd_ratio):`, on ne met à jour QUE le critique + Polyak (et le calcul de `target_q = reward + gamma * (1 - done) * (torch.min(q1, q2) - alpha * next_log_prob)` doit être dans `with torch.no_grad():`).
        # 3) Sortir l'update de l'acteur (`loss_actor = (alpha * log_prob - torch.min(q1_pi, q2_pi)).mean()`), l'update de `log_alpha` et le `return` EN DEHORS de la boucle `for` (sinon la boucle s'arrête au 1er tour !).
        for i in range(self.utd_ratio):
            batch = self.buffer.sample(batch_size)
            
            next_state = torch.from_numpy(batch["next_state"]).float().to(self.device)
            next_action, log_prob = self.actor.sample(next_state)
            state = torch.from_numpy(batch["state"]).float().to(self.device)
            action = torch.from_numpy(batch["action"]).float().to(self.device)

            q1,q2 = self.critic_target(next_state, next_action)
            target_q = (min(q1,q2) - log_prob * self.gamma) * (1 - batch["done"]) #dans la formule c'est alpha mais je sais pas ou il est défini
            target = self.critic(state, action) 
            #Loss critic
            loss_critic = nn.MSELoss()(target, q1.detach()) + nn.MSELoss()(target, q2.detach())
            self.critic.optimizer.zero_grad()
            loss_critic.backward()
            self.critic.optimizer.step()
            #Loss Actor
            loss_actor = -log_prob * self.gamma #Pourquoi c'est ça ? J'ai pas compris ce que devait être la loss de l'actor
            self.actor.optimizer.zero_grad()
            loss_actor.backward()
            self.actor.optimizer.step()
            #J'ai toujours rien fait de target_q
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                #Ici je mets à jour chacun des poids du critic ? Je comprends pas bien ce qu'est censé faire l'acteur et le critic et pk on fait comme ça
                #Surtout qu'on retropropage la loss déjà avant.
            return {
                "loss_critic": loss_critic.item(),
                "loss_actor": loss_actor.item()
            }

    # FIX: Ajouter `save(self, path)` et `load(self, path)`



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
        # FIX: `gamma` et `bias` doivent être des `nn.Parameter(torch.ones/zeros(num_features))`,
        # et `running_mean`/`running_std` des `register_buffer` avec `running_std = torch.ones(num_features)` (pas 0 -> division par 0 !).
        self.gamma = 1
        self.bias = 0
        self.running_mean = 0
        self.running_std = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor: #Méthode à revoir un peu, pour comprendre bien ce qu'on fait
        """Applique la Batch Renormalization sur `x` `(B, num_features)`."""
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True)
        if self.training:
            # FIX: Utiliser `.detach()` sur `mean`/`std` dans `r` et `d`, et mettre la mise à jour des running stats dans `with torch.no_grad():`
            r = torch.clamp(std / self.running_std, 1 / self.r_max, self.r_max)
            d = torch.clamp((mean - self.running_mean) / self.running_std, -self.d_max, self.d_max)
            x = (x - mean) / (std + self.eps) * r + d

            self.running_mean = self.momentum * mean + (1 - self.momentum) * self.running_mean
            self.running_std = self.momentum * std + (1 - self.momentum) * self.running_std
        else:
            x = (x - self.running_mean) / (self.running_std + self.eps)
        return self.gamma * x + self.bias


class CrossQCritic(nn.Module):
    """Critique CrossQ sans réseau cible, évaluant conjointement `(s, a)` et `(s', a')`."""

    def __init__(self, state_dim: int, action_dim: int = 2, hidden_dim: int = 512) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.q1 = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, self.hidden_dim),
            BatchRenorm1d(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            BatchRenorm1d(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(self.state_dim + self.action_dim, self.hidden_dim),
            BatchRenorm1d(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            BatchRenorm1d(self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        ) #à quoi ça sert d'avoir ça dans les modèles, je sais pas ce que ça fait même de faire ça

    # FIX: Ajouter une méthode `forward(self, state, action)` simple pour évaluer le critique en mode `eval()` lors de l'update acteur !

    def forward_joint(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        next_state: torch.Tensor,
        next_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Passe avant conjointe alignant les statistiques de batch de `(s, a)` et `(s', a')`."""
        cat_s = torch.cat([state, next_state], dim=0)
        cat_a = torch.cat([action, next_action], dim=0)

        q1_all = self.q1(torch.cat([cat_s, cat_a], dim=-1))
        q2_all = self.q2(torch.cat([cat_s, cat_a], dim=-1))

        q1, q1_next = torch.chunk(q1_all, 2, dim=0)
        q2, q2_next = torch.chunk(q2_all, 2, dim=0)

        return q1, q2, q1_next.detach(), q2_next.detach() #Pourquoi .detach() ??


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
        # FIX: Ajouter `self.log_alpha`, `self.target_entropy`, `self.actor_optimizer`, `self.critic_optimizer`, `self.log_alpha_optimizer` !

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Sélectionne une action via `self.actor`."""
        state = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            # FIX: Déballer `action, _ = self.actor.sample(...)` et ne faire `.squeeze(0)` qu'une seule fois
            action = self.actor(state, deterministic=deterministic).squeeze(0)
            return action.cpu().numpy().squeeze(0)

    def update(self, batch_size: int = 256) -> Dict[str, float]:
        """Met à jour `critic` via `forward_joint` (sans target network) puis `actor`."""
        # FIX: Clés au pluriel (`"states"`, `"actions"`, `"rewards"`, `"next_states"`, `"dones"`) — il n'y a pas `"next_action"` dans le buffer !
        mini_batch = self.buffer.sample(batch_size)

        state, action, next_state, next_action = (
            torch.from_numpy(mini_batch["state"]).float().to(self.device),
            torch.from_numpy(mini_batch["action"]).float().to(self.device),
            torch.from_numpy(mini_batch["next_state"]).float().to(self.device),
            torch.from_numpy(mini_batch["next_action"]).float().to(self.device),
        )

        # FIX: `with torch.no_grad():` ne doit entourer QUE `next_action, next_log_prob = self.actor.sample(next_state)` et `target_q` !
        # FIX: Ne pas oublier `reward + self.gamma * (1 - done) * (...)` dans `target_q` (avec `alpha`, pas `self.gamma` devant `next_log_prob`).
        # FIX: Pour l'acteur : passer `self.critic.eval()`, geler les params du critique, calculer `(alpha * log_prob - torch.min(q1, q2)).mean()`,
        #      faire `backward()` + `step()`, puis dégeler et remettre `self.critic.train()`. Et mettre à jour `self.log_alpha` !
        with torch.no_grad(): #Je comprends pas la logique de l'update dans ces algos
            next_action, next_log_prob = self.actor.sample(next_state)
            q1,q2,q1_next,q2_next = self.critic.forward_joint(state, action, next_state, next_action)
            target_q = (torch.min(q1_next, q2_next) - next_log_prob * self.gamma) * (1 - mini_batch["done"])
            loss_critic = nn.MSELoss()(q1, target_q) + nn.MSELoss()(q2, target_q)
            self.critic.optimizer.zero_grad()
            loss_critic.backward()
            self.critic.optimizer.step()

            action, log_prob = self.actor.sample(state) #Pourquo je récupère next action et action et les log_prob de 
            #state et next_state je vois pas à quoi ça correspond
            action_loss = -log_prob * self.gamma
            self.actor.optimizer.zero_grad()
            action_loss.backward()
            self.actor.optimizer.step()

            #Pourquo ici on touche pas aux paramètres du critic avec tau et tout ?

        return {
            "loss_critic": loss_critic.item(),
            "loss_actor": action_loss.item()
        }

    # FIX: Ajouter `save(self, path)` et `load(self, path)`
