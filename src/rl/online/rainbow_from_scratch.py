r"""DQN -> Rainbow-Lite From Scratch en PyTorch (`src/rl/online/rainbow_from_scratch.py`).

Contient :
- `ActionDiscretizer` & `DiscreteActionWrapper` (plomberie prête à l'emploi) : discrétisent l'espace
  d'action continu `[-1, 1]^2` (`[steer, throttle_brake]`) en une grille de $N = N_{\text{steer}} \times N_{\text{long}}$ actions.
- `ReplayBuffer` : buffer d'expérience uniforme standard.
- `PrioritizedReplayBuffer` (PER) : buffer à échantillonnage prioritisé $P(i) \propto (|\delta_i| + \epsilon)^\alpha$
  avec poids de correction d'Importance Sampling $w_i = (N \cdot P(i))^{-\beta}$.
- `QNetwork` (DQN) et `DuelingQNetwork` ($Q(s, a) = V(s) + A(s, a) - \frac{1}{|A|}\sum_{a'} A(s, a')$).
- `RainbowLiteAgent` : agent modulaire activant à la carte **DQN**, **Double DQN**, **Dueling DQN**,
  **PER** et **N-step returns**.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torch.nn as nn


class ActionDiscretizer:
    """Table de correspondance fonctionnelle entre indices discrets `0..N-1` et actions continues `[-1, 1]^2`."""

    def __init__(
        self,
        steer_bins: Tuple[float, ...] = (-0.85, -0.40, 0.0, 0.40, 0.85),
        long_bins: Tuple[float, ...] = (-0.70, 0.25, 0.90),
    ) -> None:
        grid = np.array(
            [[s, l] for s in steer_bins for l in long_bins],
            dtype=np.float32,
        )
        self.action_table = grid
        self.num_actions = len(grid)

    def index_to_action(self, action_idx: int) -> np.ndarray:
        """Convertit un indice discret `int` en vecteur continu `[steer, throttle_brake]`."""
        return self.action_table[int(action_idx)].copy()


class DiscreteActionWrapper(gym.ActionWrapper):
    """Wrapper Gymnasium transformant `AutonomousCarEnv` en environnement à actions discrètes `Discrete(N)`."""

    def __init__(self, env: gym.Env, discretizer: ActionDiscretizer | None = None) -> None:
        super().__init__(env)
        self.discretizer = discretizer or ActionDiscretizer()
        self.action_space = spaces.Discrete(self.discretizer.num_actions)

    def action(self, action: int | np.ndarray) -> np.ndarray:
        idx = int(np.asarray(action).item())
        return self.discretizer.index_to_action(idx)


class ReplayBuffer:
    """Buffer de rejeu uniforme standard pour DQN / Double DQN.

    Stocke les transitions `(s, a, r, s_next, done)` dans des tableaux NumPy pré-alloués.
    """

    def __init__(self, capacity: int, state_shape: Tuple[int, ...]) -> None:
        self.capacity = int(capacity)
        self.state_shape = state_shape
        self.ptr = 0
        self.size = 0

        self.states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Ajoute une transition au buffer circulaire."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def sample(self, batch_size: int, device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
        """Échantillonne uniformément un mini-batch de taille `batch_size`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class PrioritizedReplayBuffer(ReplayBuffer):
    r"""Prioritized Experience Replay (PER — Schaul et al., 2016).

    Maintient un tableau de priorités $p_i = (|\delta_i| + \epsilon)^\alpha$.
    """

    def __init__(
        self,
        capacity: int,
        state_shape: Tuple[int, ...],
        alpha: float = 0.6,
        beta_start: float = 0.4,
    ) -> None:
        super().__init__(capacity=capacity, state_shape=state_shape)
        self.alpha = float(alpha)
        self.beta = float(beta_start)
        self.priorities = np.zeros((capacity,), dtype=np.float32)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        r"""Insère une transition avec la priorité maximale courante $\max_j p_j$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def sample(self, batch_size: int, device: str | torch.device = "cpu") -> Dict[str, torch.Tensor]:
        r"""Échantillonne selon $P(i) = p_i^\alpha / \sum_k p_k^\alpha$ et retourne aussi `indices` et `weights`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        r"""Met à jour les priorités $p_i \leftarrow (|\delta_i| + 10^{-6})$ des transitions échantillonnées."""
        raise NotImplementedError("TODO: implémenter par Victor")


class QNetwork(nn.Module):
    r"""Réseau Q standard (MLP sur vecteur `state` ou CNN sur `image`) : $s \mapsto Q(s, \cdot) \in \mathbb{R}^{|A|}$."""

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        # TODO (Victor): Définir les couches MLP/CNN produisant (B, num_actions)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Retourne les valeurs d'action `q_values` de forme `(B, num_actions)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class DuelingQNetwork(nn.Module):
    """Architecture Dueling DQN (Wang et al., 2016) séparant $V(s)$ et $A(s, a)$.

    Agrégation identifiée :
        Q(s, a) = V(s) + (A(s, a) - mean_{a'} A(s, a'))
    """

    def __init__(self, state_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        # TODO (Victor): Définir le tronc commun `feature_layer`, la branche `value_stream` (1) et `advantage_stream` (num_actions)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Calcule `V(s) + A(s, a) - A(s, .).mean(dim=-1, keepdim=True)` de forme `(B, num_actions)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class RainbowLiteAgent:
    """Agent Rainbow-Lite modulaire supportant DQN, Double DQN, Dueling DQN et PER."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        double_dqn: bool = True,
        dueling: bool = True,
        use_per: bool = True,
        gamma: float = 0.99,
        lr: float = 3e-4,
        tau: float = 0.005,
        buffer_capacity: int = 50_000,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.double_dqn = double_dqn
        self.dueling = dueling
        self.use_per = use_per
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)

        net_cls = DuelingQNetwork if dueling else QNetwork
        self.q_net = net_cls(state_dim, num_actions).to(self.device)
        self.target_q_net = net_cls(state_dim, num_actions).to(self.device)
        self.buffer: ReplayBuffer = (
            PrioritizedReplayBuffer(buffer_capacity, (state_dim,))
            if use_per
            else ReplayBuffer(buffer_capacity, (state_dim,))
        )
        self.optimizer: torch.optim.Optimizer | None = None

    def select_action(self, state: np.ndarray, epsilon: float = 0.05) -> int:
        r"""Politique $\epsilon$-greedy : exploration uniforme avec prob $\epsilon$, sinon $\arg\max_a Q_\theta(s, a)$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_td_loss(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, np.ndarray]:
        """Calcule la perte TD (DQN ou Double DQN) pondérée par les poids IS si PER est actif.

        Cible DQN classique :
            y = r + gamma * (1 - done) * max_{a'} Q_{target}(s', a')
        Cible Double DQN :
            a* = argmax_{a'} Q_{online}(s', a')
            y  = r + gamma * (1 - done) * Q_{target}(s', a*)
        """
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, batch_size: int = 64) -> Dict[str, float]:
        r"""Échantillonne un batch, met à jour `q_net`, les priorités PER et `target_q_net` (Polyak $\tau$)."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def save(self, path: str | Path) -> Path:
        """Sauvegarde les poids du réseau Q et de sa cible."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_q_net": self.target_q_net.state_dict(),
                "config": {
                    "double_dqn": self.double_dqn,
                    "dueling": self.dueling,
                    "use_per": self.use_per,
                },
            },
            out,
        )
        return out

    def load(self, path: str | Path) -> None:
        """Charge un checkpoint `.pt`."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_q_net.load_state_dict(ckpt["target_q_net"])
