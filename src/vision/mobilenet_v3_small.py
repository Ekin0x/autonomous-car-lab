"""Architecture 2 : MobileNetV3-Small (`src/vision/mobilenet_v3_small.py`).

Objectif :
- Concevoir un extracteur ultra-léger basé sur les **Inverted Residuals** (expansion 1x1 ->
  Depthwise Conv 3x3 -> Squeeze-and-Excitation -> projection linéaire 1x1) et l'activation `Hardswish`.
- Optimiser le compromis précision / latence CPU en vue d'un export ONNX et d'une quantization INT8.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from src.vision.base import BaseVisionModel


class SqueezeExcitation(nn.Module):
    """Module d'attention de canal Squeeze-and-Excitation (SE) avec activation Hardsigmoid."""

    def __init__(self, channels: int, squeeze_factor: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.squeeze_factor = squeeze_factor
        # TODO (Victor): Définir AdaptiveAvgPool2d(1), fc1, ReLU, fc2, Hardsigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Repondère les canaux de `x` `(B, C, H, W)` par le vecteur d'attention `(B, C, 1, 1)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class InvertedResidualBlock(nn.Module):
    """Bloc Inverted Residual (MobileNetV3) : Pointwise Expansion -> Depthwise Conv -> SE -> Pointwise Projection."""

    def __init__(
        self,
        in_channels: int,
        exp_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        use_se: bool = True,
        use_hswish: bool = True,
    ) -> None:
        super().__init__()
        self.use_res_connect = (stride == 1) and (in_channels == out_channels)
        # TODO (Victor): Construire les couches d'expansion, depthwise (groups=exp_channels), SE et projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant du bloc Inverted Residual avec connexion résiduelle conditionnelle."""
        raise NotImplementedError("TODO: implémenter par Victor")


class MobileNetV3Small(BaseVisionModel):
    """Architecture MobileNetV3-Small adaptée aux images `(B, 3, 64, 64)` pour l'embarqué.

    Entrée :
        x: Tensor `(B, 3, 64, 64)` float32 dans `[0, 1]`.
    Sortie :
        pred_state: Tensor `(B, state_dim)` float32.
    """

    def __init__(self, state_dim: int = 3, width_mult: float = 1.0) -> None:
        super().__init__(model_name="mobilenet_v3_small", state_dim=state_dim)
        self.width_mult = width_mult
        # TODO (Victor): Assembler la stem Conv2d, la séquence d'InvertedResidualBlock et le régresseur final

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant `(B, 3, 64, 64) -> (B, state_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Calcule la perte supervisée sur `batch['image']` et `batch['target_state']`."""
        raise NotImplementedError("TODO: implémenter par Victor")
