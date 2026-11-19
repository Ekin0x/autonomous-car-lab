r"""Diffusion Policy — Génération de Séquences d'Actions par Diffusion Conditionnelle (`src/rl/offline/diffusion_policy.py`).

Référence :
- Chi et al., 2023 — *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (RSS / IJRR).

Principe :
- Au lieu de prédire une seule action $a_t$, le modèle génère un **chunk d'actions futures**
  $\mathbf{A}_t = (a_t, a_{t+1}, \dots, a_{t+T_p-1}) \in [-1, 1]^{T_p \times 2}$ par débruitage itératif
  (DDPM ou DDIM) à partir d'un bruit gaussien $\mathbf{A}_t^{(K)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$,
  conditionné sur l'observation courante $s_t$ :
  $$\mathbf{A}_t^{(k-1)} = \frac{1}{\sqrt{\alpha_k}}\Big(\mathbf{A}_t^{(k)} - \frac{1 - \alpha_k}{\sqrt{1 - \bar{\alpha}_k}} \epsilon_\theta(\mathbf{A}_t^{(k)}, k, s_t)\Big) + \sigma_k \mathbf{z}$$
- Les $T_a \le T_p$ premières actions sont exécutées en horizon fuyant (*receding horizon*).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    r"""Encodage positionnel sinusoïdal de l'étape de diffusion $k \in \{0, \dots, K-1\}$."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        """Transforme un vecteur d'indices de pas de diffusion `(B,)` en embeddings `(B, dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class ConditionalNoisePredictor1D(nn.Module):
    r"""Réseau de débruitage $\epsilon_\theta(\mathbf{A}^{(k)}, k, s_t)$ (U-Net 1D temporel ou MLP résiduel FiLM).

    Entrées :
        - `noisy_action_chunk` : `(B, pred_horizon, action_dim)`
        - `diffusion_step`     : `(B,)` int64 ou float32
        - `global_cond`        : `(B, state_dim)` observation conditionnelle $s_t$
    Sortie :
        - `pred_noise`         : `(B, pred_horizon, action_dim)` bruit prédit $\hat{\epsilon}$
    """

    def __init__(
        self,
        action_dim: int = 2,
        pred_horizon: int = 12,
        state_dim: int = 11,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.time_mlp = SinusoidalPosEmb(dim=64)
        # TODO (Victor): Définir les blocs Conv1d / FiLM ou MLP résiduel conditionnés sur [time_emb, global_cond]

    def forward(
        self,
        noisy_action_chunk: torch.Tensor,
        diffusion_step: torch.Tensor,
        global_cond: torch.Tensor,
    ) -> torch.Tensor:
        r"""Prédit le bruit $\epsilon$ de même forme `(B, pred_horizon, action_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class DiffusionPolicyAgent:
    r"""Agent Diffusion Policy avec ordonnanceur de variance DDPM ($\beta_1 \dots \beta_K$)."""

    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 2,
        pred_horizon: int = 12,
        action_horizon: int = 4,
        num_diffusion_iters: int = 50,
        device: str = "cpu",
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.pred_horizon = pred_horizon
        self.action_horizon = action_horizon
        self.num_diffusion_iters = num_diffusion_iters
        self.device = torch.device(device)

        self.noise_pred_net = ConditionalNoisePredictor1D(
            action_dim=action_dim,
            pred_horizon=pred_horizon,
            state_dim=state_dim,
        ).to(self.device)

        # Calendrier linéaire de betas pré-calculé (plomberie DDPM)
        betas = torch.linspace(1e-4, 0.02, num_diffusion_iters, device=self.device)
        alphas = 1.0 - betas
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)

    def forward_diffusion_sample(
        self,
        clean_actions: torch.Tensor,
        k: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Bruite un chunk d'actions propre : $\mathbf{A}^{(k)} = \sqrt{\bar{\alpha}_k} \mathbf{A}^{(0)} + \sqrt{1 - \bar{\alpha}_k} \epsilon$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        r"""Tire $k \sim \mathcal{U}\{0, K-1\}$ et $\epsilon \sim \mathcal{N}(0, I)$, puis minimise $\|\epsilon - \epsilon_\theta(\mathbf{A}^{(k)}, k, s)\|_2^2$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    @torch.no_grad()
    def sample_action_chunk(self, state: np.ndarray) -> np.ndarray:
        r"""Boucle de débruitage inverse $k = K-1 \dots 0$ retournant un chunk `(pred_horizon, action_dim)` dans `[-1, 1]`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def select_action(self, state: np.ndarray) -> np.ndarray:
        """Planifie un chunk via `sample_action_chunk` et retourne la première action $a_t$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.noise_pred_net.state_dict(), out)
        return out
