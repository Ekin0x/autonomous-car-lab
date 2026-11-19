"""Architecture 3 : TinyViT (`src/vision/tiny_vit.py`).

Objectif :
- Découper l'image `(64, 64, 3)` en une grille de patchs (ex: `8x8` patchs de taille `8x8` -> $N = 64$ tokens),
  ajouter un token `[CLS]` et un encodage positionnel apprenable, puis appliquer un `nn.TransformerEncoder`.
- Évaluer la robustesse de l'attention globale face aux masques d'occlusion noirs (`VisualPerturbationWrapper`).
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from src.vision.base import BaseVisionModel


class PatchEmbedding(nn.Module):
    """Projection d'une image `(B, C, H, W)` en une séquence de tokens `(B, N, D)` via Conv2d."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 8,
        in_channels: int = 3,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        assert img_size % patch_size == 0, "img_size doit être divisible par patch_size."
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim
        # TODO (Victor): Définir la projection Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transforme `(B, 3, 64, 64)` en `(B, num_patches, embed_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class TinyViT(BaseVisionModel):
    """Vision Transformer compact pour l'estimation d'état sur images `64x64`.

    Entrée :
        x: Tensor `(B, 3, 64, 64)` float32 dans `[0, 1]`.
    Sortie :
        pred_state: Tensor `(B, state_dim)` float32.
    """

    def __init__(
        self,
        state_dim: int = 3,
        patch_size: int = 8,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(model_name="tiny_vit", state_dim=state_dim)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        # TODO (Victor): Initialiser PatchEmbedding, cls_token, pos_embed, nn.TransformerEncoder et la tête MLP

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant `(B, 3, 64, 64) -> (B, state_dim)` à partir de la représentation du token `[CLS]`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule la perte de régression d'état sur un batch d'images."""
        raise NotImplementedError("TODO: implémenter par Victor")
