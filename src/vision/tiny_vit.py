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
        self.projection = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transforme `(B, 3, 64, 64)` en `(B, num_patches, embed_dim)`."""
        x = self.projection(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2)  # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (B, num_patches, embed_dim)
        return x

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
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout
        self.patch_embedding = PatchEmbedding(img_size=64, patch_size=patch_size, in_channels=3, embed_dim=embed_dim)
        self.num_patches = self.patch_embedding.num_patches

        # FIX (recommandé): Initialiser `cls_token` et `pos_embed` avec `nn.init.trunc_normal_(..., std=0.02)`
        # plutôt qu'à 0 pour briser la symétrie initiale entre les patchs.
        self.cls_token = nn.Parameter(torch.zeros(1,1,embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.num_patches, embed_dim))
        # FIX (recommandé): Ajouter `norm_first=True` dans TransformerEncoderLayer (Pre-LN, plus stable pour ViT)
        # et `enable_nested_tensor=False` dans TransformerEncoder pour supprimer le warning PyTorch.
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=int(embed_dim * mlp_ratio), dropout=dropout, activation="gelu", batch_first=True),
            num_layers=depth
        )
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, state_dim)
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant `(B, 3, 64, 64) -> (B, state_dim)` à partir de la représentation du token `[CLS]`."""
        x = self.patch_embedding(x)  # (B, num_patches, embed_dim)
        cls_token = self.cls_token.expand(x.size(0), -1, -1)  # (B, 1, embed_dim)
        x = torch.cat((cls_token, x), dim=1)  # (B, 1 + num_patches, embed_dim)
        x = x + self.pos_embed  # (B, 1 + num_patches, embed_dim)
        x = self.transformer_encoder(x)  # (B, 1 + num_patches, embed_dim)
        cls_token_final = x[:,0]
        pred_state = self.mlp_head(cls_token_final)  # (B, state_dim)
        return pred_state
        
        

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule la perte de régression d'état sur un batch d'images."""
        x = batch["image"]
        target_state = batch["target_state"]
        pred_state = self.forward(x)
        loss = nn.functional.smooth_l1_loss(pred_state, target_state)
        return {"loss": loss}
