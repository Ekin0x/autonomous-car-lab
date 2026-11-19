"""Runner unifié d'entraînement Vision (`src/vision/train_vision.py`).

Permet de lancer en ligne de commande ou sur Google Colab l'une des 6 architectures :
1. `resnet_coordconv`  -> `ResNetCoordConv`
2. `mobilenet_v3`      -> `MobileNetV3Small`
3. `tiny_vit`          -> `TinyViT`
4. `mini_unet`         -> `MiniUNet`
5. `spatio_temporal`   -> `SpatioTemporalVisionModel`
6. `vq_vae`            -> `VQVAE`

Gère automatiquement la collecte ou le chargement du dataset `.npz`, le split Train/Val,
la boucle d'optimisation AdamW + CosineAnnealingLR, le logging des métriques et la sauvegarde `.pt`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from src.vision.base import BaseVisionModel
from src.vision.dataset_utils import VisionPerceptionDataset, collect_vision_dataset
from src.vision.mini_unet import MiniUNet
from src.vision.mobilenet_v3_small import MobileNetV3Small
from src.vision.resnet_coordconv import ResNetCoordConv
from src.vision.spatio_temporal import SpatioTemporalVisionModel
from src.vision.tiny_vit import TinyViT
from src.vision.vq_vae import VQVAE

VisionModelChoice = Literal[
    "resnet_coordconv",
    "mobilenet_v3",
    "tiny_vit",
    "mini_unet",
    "spatio_temporal",
    "vq_vae",
]


def build_vision_model(model_type: VisionModelChoice) -> BaseVisionModel:
    """Instancie l'une des 6 architectures de perception visuelle."""
    if model_type == "resnet_coordconv":
        return ResNetCoordConv(state_dim=3)
    if model_type == "mobilenet_v3":
        return MobileNetV3Small(state_dim=3)
    if model_type == "tiny_vit":
        return TinyViT(state_dim=3)
    if model_type == "mini_unet":
        return MiniUNet(num_classes=4, state_dim=3)
    if model_type == "spatio_temporal":
        return SpatioTemporalVisionModel(seq_len=4, state_dim=5)
    if model_type == "vq_vae":
        return VQVAE(embedding_dim=64, num_embeddings=256)
    raise ValueError(f"Modèle vision inconnu : {model_type}")


def run_vision_training(
    model_type: VisionModelChoice = "resnet_coordconv",
    dataset_path: str | Path = "data/vision_dataset.npz",
    num_samples: int = 4000,
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    save_dir: str | Path = "checkpoints/vision",
    seed: int = 42,
) -> Dict[str, float]:
    """Exécute le pipeline complet d'entraînement supervisé / auto-supervisé pour `model_type`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_file = Path(dataset_path)
    if not ds_file.exists():
        print(f"[TrainVision] Collecte initiale du dataset ({num_samples} samples) -> {ds_file}")
        raw_data = collect_vision_dataset(num_samples=num_samples, save_path=ds_file, seed=seed)
    else:
        print(f"[TrainVision] Chargement du dataset existant : {ds_file}")
        raw_data = ds_file  # type: ignore[assignment]

    full_dataset = VisionPerceptionDataset(raw_data, seq_len=4)
    n_val = max(64, int(0.15 * len(full_dataset)))
    n_train = len(full_dataset) - n_val
    train_ds, val_ds = random_split(
        full_dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_vision_model(model_type).to(device)
    n_params = model.count_parameters()
    print(f"[TrainVision] Architecture : {model_type} | Device : {device} | Paramètres : {n_params:,}")

    if n_params == 0:
        raise NotImplementedError(
            f"TODO: implémenter par Victor — Les couches de '{model_type}' ne sont pas encore définies."
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history: Dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for batch in train_loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss_dict = model.compute_loss(batch_dev)
            loss = loss_dict["loss"]
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * batch_dev["image"].size(0)
        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                loss_dict = model.compute_loss(batch_dev)
                val_loss_sum += float(loss_dict["loss"].item()) * batch_dev["image"].size(0)

        train_loss = train_loss_sum / n_train
        val_loss = val_loss_sum / n_val
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            history = {"train_loss": train_loss, "val_loss": val_loss, "n_params": float(n_params)}
            ckpt_path = model.save(out_dir / f"{model_type}_best.pt", extra_meta=history)
            print(f"  -> Checkpoint sauvegardé : {ckpt_path}")

    metrics_file = out_dir / f"{model_type}_metrics.json"
    metrics_file.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner d'entraînement unifié Vision (6 architectures)")
    parser.add_argument(
        "--model",
        type=str,
        choices=[
            "resnet_coordconv",
            "mobilenet_v3",
            "tiny_vit",
            "mini_unet",
            "spatio_temporal",
            "vq_vae",
        ],
        default="resnet_coordconv",
        help="Architecture de vision à entraîner",
    )
    parser.add_argument("--dataset", type=str, default="data/vision_dataset.npz")
    parser.add_argument("--samples", type=int, default=4000, help="Taille du dataset si collecte requise")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-dir", type=str, default="checkpoints/vision")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_vision_training(
        model_type=args.model,  # type: ignore[arg-type]
        dataset_path=args.dataset,
        num_samples=args.samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.save_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
