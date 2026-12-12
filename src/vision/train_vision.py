"""Runner unifié d'entraînement Vision (`src/vision/train_vision.py`).

Permet de lancer en ligne de commande ou sur Google Colab l'une des 6 architectures :
1. `resnet_coordconv`  -> `ResNetCoordConv`
2. `mobilenet_v3`      -> `MobileNetV3Small`
3. `tiny_vit`          -> `TinyViT`
4. `mini_unet`         -> `MiniUNet`
5. `spatio_temporal`   -> `SpatioTemporalVisionModel`
6. `vq_vae`            -> `VQVAE`

Retourne un historique complet (`train_losses`, `val_losses`, `val_mae_lat_m`, `val_mae_head_deg`,
`val_mae_curv`, `best_val_loss`, `checkpoint_path`, `model`) et supporte un callback optionnel
`on_epoch_end(epoch, model, epoch_stats)` pour observer l'évolution en direct sur piste.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty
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
    difficulty: TrackDifficulty = "hard",
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    save_dir: str | Path = "checkpoints/vision",
    seed: int = 42,
    resume: bool = False,
    on_epoch_end: Callable[[int, BaseVisionModel, Dict[str, Any]], None] | None = None,
) -> Dict[str, Any]:
    """Exécute le pipeline complet d'entraînement pour `model_type` et retourne l'historique détaillé."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_file = Path(dataset_path)
    if not ds_file.exists():
        print(f"[TrainVision] Collecte initiale du dataset ({num_samples} samples, diff={difficulty}) -> {ds_file}")
        raw_data: Any = collect_vision_dataset(
            num_samples=num_samples,
            difficulty=difficulty,
            enable_opponent=True,
            save_path=ds_file,
            seed=seed,
        )
    else:
        print(f"[TrainVision] Chargement du dataset existant : {ds_file}")
        raw_data = ds_file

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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_epoch = 1
    best_ckpt_path = out_dir / f"{model_type}_best.pt"

    # Protection contre l'écrasement accidentel du meilleur modèle existant
    if best_ckpt_path.exists():
        try:
            old_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            old_meta = old_ckpt.get("meta", {}) if isinstance(old_ckpt, dict) else {}
            best_val_loss = float(old_meta.get("val_loss", float("inf")))
        except Exception:
            pass

    if resume and best_ckpt_path.exists():
        model.load(best_ckpt_path, device=device)
        print(f"[TrainVision] 🔄 Reprise depuis : {best_ckpt_path} (best_val_loss={best_val_loss:.5f})")
    elif best_ckpt_path.exists() and best_val_loss < float("inf"):
        print(f"[TrainVision] 🛡️ Protection active : '{best_ckpt_path.name}' ne sera écrasé que si val_loss < {best_val_loss:.5f}.")

    train_losses: List[float] = []
    val_losses: List[float] = []
    val_mae_lat_m: List[float] = []
    val_mae_head_deg: List[float] = []
    val_mae_curv: List[float] = []

    is_state_regressor = model_type in ("resnet_coordconv", "mobilenet_v3", "tiny_vit", "spatio_temporal")
    scales_3d = AutonomousCarEnv.STATE_SCALES[2:5]

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for batch in train_loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss_dict = model.compute_loss(batch_dev)
            loss = loss_dict["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss_sum += float(loss.item()) * batch_dev["image"].size(0)
        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        abs_errs_3d: List[np.ndarray] = []
        with torch.no_grad():
            for batch in val_loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                loss_dict = model.compute_loss(batch_dev)
                val_loss_sum += float(loss_dict["loss"].item()) * batch_dev["image"].size(0)

                if is_state_regressor:
                    inp = batch_dev["sequence"] if model_type == "spatio_temporal" else batch_dev["image"]
                    pred = model(inp)
                    if isinstance(pred, tuple):
                        pred = pred[0]
                    pred_3d = pred[:, 2:5] if model_type == "spatio_temporal" else pred[:, :3]
                    err = torch.abs(pred_3d - batch_dev["target_state"]).cpu().numpy()
                    abs_errs_3d.append(err)

        train_loss = train_loss_sum / n_train
        val_loss = val_loss_sum / n_val
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        epoch_stats: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
        }

        if abs_errs_3d:
            mae_norm = np.concatenate(abs_errs_3d, axis=0).mean(axis=0)
            mae_phys = mae_norm * scales_3d
            lat_m = float(mae_phys[0])
            head_deg = float(np.rad2deg(mae_phys[1]))
            curv_e = float(mae_phys[2])
            val_mae_lat_m.append(lat_m)
            val_mae_head_deg.append(head_deg)
            val_mae_curv.append(curv_e)
            epoch_stats.update({"mae_lat_m": lat_m, "mae_head_deg": head_deg, "mae_curv": curv_e})
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | Train: {train_loss:.5f} | Val: {val_loss:.5f} | "
                f"MAE [lat={lat_m:.3f}m, cap={head_deg:.2f}°, curv={curv_e:.4f}]"
            )
        else:
            print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            model.save(best_ckpt_path, extra_meta=epoch_stats)

        if on_epoch_end is not None:
            on_epoch_end(epoch, model, epoch_stats)

    model.save(out_dir / f"{model_type}_last.pt", extra_meta={"val_loss": val_losses[-1]})

    summary = {
        "model_type": model_type,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_mae_lat_m": val_mae_lat_m,
        "val_mae_head_deg": val_mae_head_deg,
        "val_mae_curv": val_mae_curv,
        "checkpoint_path": str(best_ckpt_path),
    }
    (out_dir / f"{model_type}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["model"] = model
    return summary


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
    parser.add_argument("--difficulty", type=str, choices=["easy", "medium", "hard", "mixed"], default="hard")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save-dir", type=str, default="checkpoints/vision")
    parser.add_argument("--resume", action="store_true", help="Reprend l'entraînement depuis le meilleur checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_vision_training(
        model_type=args.model,  # type: ignore[arg-type]
        dataset_path=args.dataset,
        num_samples=args.samples,
        difficulty=args.difficulty,  # type: ignore[arg-type]
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_dir=args.save_dir,
        resume=args.resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
