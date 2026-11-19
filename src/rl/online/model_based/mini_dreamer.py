r"""Mini-Dreamer — Apprentissage par Renforcement Basé Modèle dans l'Espace Latent (`src/rl/online/model_based/mini_dreamer.py`).

Référence :
- Hafner et al., 2020/2023 — *Dream to Control: Learning Behaviors by Latent Imagination* (DreamerV1/V2/V3).

Composants à implémenter :
1. `RSSM` (Recurrent State-Space Model) :
   - État récurrent déterministe : $h_t = f_\theta(h_{t-1}, z_{t-1}, a_{t-1})$ (via `nn.GRUCell`)
   - Prior de transition (imagination) : $\hat{z}_t \sim p_\theta(\hat{z}_t | h_t)$
   - Posterior de représentation (observation) : $z_t \sim q_\theta(z_t | h_t, e_t)$ où $e_t = \text{Encoder}(o_t)$
2. `WorldModel` : encodeur, RSSM, décodeur d'observation $\hat{o}_t$, prédicteur de récompense $\hat{r}_t$
   et prédicteur de continuation $\hat{c}_t \in [0, 1]$.
3. `DreamerBehavior` : imagination de trajectoires latentes sur un horizon $H = 15$ et mise à jour de
   l'acteur $\pi_\phi(a_t | s_t)$ et du critique $V_\psi(s_t)$ par $\lambda$-returns différentiables.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


class RSSM(nn.Module):
    """Recurrent State-Space Model (RSSM) avec état déterministe `h` `(B, deter_dim)` et stochastique `z` `(B, stoch_dim)`."""

    def __init__(
        self,
        embed_dim: int = 128,
        action_dim: int = 2,
        deter_dim: int = 128,
        stoch_dim: int = 32,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.rnn = nn.GRUCell(stoch_dim + action_dim, deter_dim)
        # TODO (Victor): Définir les têtes `prior_net(h) -> (mean, std)` et `posterior_net([h, embed]) -> (mean, std)`

    def initial_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retourne l'état latent initial `(h_0, z_0)` rempli de zéros."""
        return (
            torch.zeros(batch_size, self.deter_dim, device=device),
            torch.zeros(batch_size, self.stoch_dim, device=device),
        )

    def imagine_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Un pas d'imagination sans observation : retourne `(h_t, prior_z_t, prior_mean, prior_std)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def observe_step(
        self,
        prev_h: torch.Tensor,
        prev_z: torch.Tensor,
        prev_action: torch.Tensor,
        obs_embed: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Un pas de filtrage bayésien avec observation encodée `obs_embed`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class WorldModel(nn.Module):
    """Modèle du monde complet : `Encoder + RSSM + Decoder + RewardHead + ContinueHead`."""

    def __init__(
        self,
        obs_dim: int = 7,
        action_dim: int = 2,
        deter_dim: int = 128,
        stoch_dim: int = 32,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.rssm = RSSM(action_dim=action_dim, deter_dim=deter_dim, stoch_dim=stoch_dim)
        # TODO (Victor): Définir encoder, decoder, reward_head et continue_head

    def compute_world_model_loss(self, seq_batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule `L_WM = L_recon + L_reward + L_continue + beta * KL(posterior || prior)` sur une séquence `(B, T, ...)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class DreamerBehavior(nn.Module):
    """Acteur-Critique opérant purement sur l'état latent concaténé $s_t = [h_t, z_t]$."""

    def __init__(self, latent_dim: int = 160, action_dim: int = 2, horizon: int = 15) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.horizon = horizon
        # TODO (Victor): Définir actor_net et value_net sur latent_dim = deter_dim + stoch_dim

    def imagine_trajectories(
        self,
        rssm: RSSM,
        start_h: torch.Tensor,
        start_z: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Déroule l'acteur et le `rssm.imagine_step` sur `self.horizon` pas dans l'espace latent."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_actor_critic_loss(
        self,
        world_model: WorldModel,
        start_h: torch.Tensor,
        start_z: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        r"""Calcule les $\lambda$-returns sur les trajectoires imaginées et retourne `(actor_loss, value_loss)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class MiniDreamerAgent:
    """Agent Mini-Dreamer coordonnant l'entraînement du `WorldModel` et de `DreamerBehavior`."""

    def __init__(self, obs_dim: int = 7, action_dim: int = 2, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.world_model = WorldModel(obs_dim=obs_dim, action_dim=action_dim).to(self.device)
        self.behavior = DreamerBehavior(latent_dim=160, action_dim=action_dim).to(self.device)

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Met à jour l'état latent récurrent `(h_t, z_t)` avec `obs` et interroge l'acteur."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, seq_batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Effectue un pas de gradient sur `WorldModel` puis sur `DreamerBehavior`."""
        raise NotImplementedError("TODO: implémenter par Victor")
