r"""Architecture 6 : VQ-VAE — Vector Quantized Variational Autoencoder (`src/vision/vq_vae.py`).

Objectif :
- Compresser l'image caméra `(B, 3, 64, 64)` en une grille discrète de tokens latents `(B, H_z, W_z)`
  indexés dans un dictionnaire appris (**Codebook** $\mathcal{E} \in \mathbb{R}^{K \times D}$)
  (van den Oord et al., "Neural Discrete Representation Learning").
- Fournir des représentations latentes compactes utilisables par un World Model (type Dreamer)
  ou un contrôleur RL en aval.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from src.vision.base import BaseVisionModel


class VectorQuantizer(nn.Module):
    """Couche de quantification vectorielle avec estimateur de gradient Straight-Through (STE).

    Équation de perte VQ :
        L_VQ = || sg[z_e(x)] - e ||_2^2 + beta * || z_e(x) - sg[e] ||_2^2
    où `sg[.]` désigne l'opérateur `detach()` (stop-gradient).
    """

    def __init__(self, num_embeddings: int = 256, embedding_dim: int = 64, commitment_cost: float = 0.25) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, z_e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantifie les représentations continues `z_e` `(B, D, H_z, W_z)`.

        Args:
            z_e: Sortie continue de l'encodeur `(B, D, H_z, W_z)`.

        Returns:
            z_q: Tensor quantifié `(B, D, H_z, W_z)` avec gradient straight-through `z_e + (z_q - z_e).detach()`.
            vq_loss: Scalaire contenant `codebook_loss + commitment_cost * commitment_loss`.
            encoding_indices: Indices discrets du codebook `(B, H_z, W_z)` en `int64`.
        """
        raise NotImplementedError("TODO: implémenter par Victor")


class VQVAE(BaseVisionModel):
    """Auto-encodeur VQ-VAE sur images `(B, 3, 64, 64)`.

    Méthodes à compléter :
    - `encode(x)` -> `z_e` `(B, D, 16, 16)`
    - `quantize(z_e)` -> `(z_q, vq_loss, indices)`
    - `decode(z_q)` -> `x_recon` `(B, 3, 64, 64)` dans `[0, 1]`
    - `forward(x)` -> `(x_recon, vq_loss, indices)`
    """

    def __init__(
        self,
        embedding_dim: int = 64,
        num_embeddings: int = 256,
        commitment_cost: float = 0.25,
        state_dim: int = 3,
    ) -> None:
        super().__init__(model_name="vq_vae", state_dim=state_dim)
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.quantizer = VectorQuantizer(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            commitment_cost=commitment_cost,
        )
        # TODO (Victor): Définir self.encoder (64x64 -> 16x16) et self.decoder (16x16 -> 64x64)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode l'image `(B, 3, 64, 64)` en carte latente continue `z_e` `(B, D, H_z, W_z)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        """Reconstruit l'image `x_recon` `(B, 3, 64, 64)` à partir de la carte quantifiée `z_q`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exécute `encode -> quantizer -> decode` et retourne `(x_recon, vq_loss, indices)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule `loss = recon_loss + vq_loss` sur `batch['image']`."""
        raise NotImplementedError("TODO: implémenter par Victor")
