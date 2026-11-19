r"""Decision Transformer — Offline RL par Modélisation Causale de Séquences (`src/rl/offline/decision_transformer.py`).

Référence :
- Chen et al., 2021 — *Decision Transformer: Reinforcement Learning via Sequence Modeling*.

Principe :
- Représenter une trajectoire de longueur $K$ comme une séquence de $3K$ tokens entrelacés :
  $$\tau = (\hat{R}_1, s_1, a_1, \hat{R}_2, s_2, a_2, \dots, \hat{R}_K, s_K, a_K)$$
  où $\hat{R}_t = \sum_{k=t}^T r_k$ est le **Return-To-Go (RTG)** désiré.
- Appliquer un Transformer à masque causal (style GPT) pour prédire de manière autorégressive
  l'action $\hat{a}_t$ à partir du préfixe $(\hat{R}_{\le t}, s_{\le t}, a_{< t})$.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn


class DecisionTransformer(nn.Module):
    """Architecture Decision Transformer pour le contrôle continu de la voiture autonome.

    Entrées de `forward` :
        - `states`         : `(B, K, state_dim)` float32
        - `actions`        : `(B, K, action_dim)` float32
        - `returns_to_go`  : `(B, K, 1)` float32
        - `timesteps`      : `(B, K)` int64
        - `attention_mask` : `(B, K)` float32 (1 pour les vrais pas, 0 pour le padding à gauche)

    Sortie :
        - `action_preds`   : `(B, K, action_dim)` float32 dans `[-1, 1]` prédites à partir des tokens d'état $s_t$.
    """

    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 2,
        hidden_dim: int = 128,
        context_len: int = 20,
        n_layers: int = 3,
        n_heads: int = 4,
        max_timestep: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.context_len = context_len

        self.embed_timestep = nn.Embedding(max_timestep, hidden_dim)
        self.embed_return = nn.Linear(1, hidden_dim)
        self.embed_state = nn.Linear(state_dim, hidden_dim)
        self.embed_action = nn.Linear(action_dim, hidden_dim)
        self.embed_ln = nn.LayerNorm(hidden_dim)
        # TODO (Victor): Définir les couches d'attention causales (TransformerEncoder avec masque causal 3K x 3K) et la tête `predict_action`

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Entrelace les tokens `(R_t, s_t, a_t)` en séquence `(B, 3*K, hidden_dim)`, applique le Transformer causal et retourne `action_preds` `(B, K, action_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule la perte MSE masquée par `batch['attention_mask']` entre `action_preds` et `batch['actions']`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    @torch.no_grad()
    def get_action(
        self,
        states_hist: np.ndarray,
        actions_hist: np.ndarray,
        rtg_hist: np.ndarray,
        timesteps_hist: np.ndarray,
    ) -> np.ndarray:
        """Prédit l'action courante $a_t$ en ligne conditionnée sur l'historique récent et le Return-To-Go cible."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out)
        return out
