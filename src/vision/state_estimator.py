"""Estimation d'état par CNN PyTorch à partir de la caméra embarquée (3, 64, 64).

Prédit les 3 variables géométriques clés du repère de Frenet :
    y = [lateral_error_norm, heading_error_norm, curvature_ahead_1_norm]

Inclut :
- `StateEstimatorCNN` : Architecture CNN légère (< 120k paramètres) rapide sur CPU/GPU.
- `collect_stanley_dataset` : Collecte automatique d'images et labels via le contrôleur Stanley
  avec bruit d'exploration (style DAgger) pour couvrir les états de récupération.
- `train_state_estimator` : Boucle d'entraînement supervisé (Smooth L1 / Huber Loss).
- `VisionGuidedStanleyController` : Couplage Perception CNN + Contrôle Stanley.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.controllers.stanley import StanleyController
from src.env.car_env import AutonomousCarEnv


class StateEstimatorCNN(nn.Module):
    """CNN léger prenant une image (B, 3, 64, 64) dans [0, 1] et prédisant 3 états normalisés."""

    def __init__(self, output_dim: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # (3, 64, 64) -> (24, 32, 32)
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            # (24, 32, 32) -> (36, 16, 16)
            nn.Conv2d(24, 36, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
            # (36, 16, 16) -> (48, 8, 8)
            nn.Conv2d(36, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            # (48, 8, 8) -> (64, 4, 4)
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant.

        Args:
            x: Tensor float32 de forme (B, 3, 64, 64) normalisé dans [0, 1].

        Returns:
            Tensor (B, 3) contenant [lateral_error_norm, heading_error_norm, curvature_1_norm].
        """
        feats = self.features(x)
        return self.head(feats)

    @staticmethod
    def preprocess_image(img_rgb_uint8: np.ndarray) -> torch.Tensor:
        """Convertit une image (64, 64, 3) uint8 en Tensor (1, 3, 64, 64) float32 dans [0, 1]."""
        chw = np.transpose(img_rgb_uint8, (2, 0, 1)).astype(np.float32) / 255.0
        return torch.from_numpy(chw).unsqueeze(0)


def collect_stanley_dataset(
    num_samples: int = 4000,
    noise_std: float = 0.18,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collecte un dataset supervisé `(images_chw_uint8, targets_norm_float32)` avec Stanley.

    Un bruit d'exploration corrélé est injecté sur le braquage appliqué à l'environnement
    (tandis que les labels correspondent à l'état exact de Frenet) afin d'enrichir la
    distribution avec des décalages latéraux et angulaires variés.
    """
    env = AutonomousCarEnv(render_mode=None, regenerate_track_on_reset=True, seed=seed)
    controller = StanleyController()
    rng = np.random.default_rng(seed)

    images = np.zeros((num_samples, 3, 64, 64), dtype=np.uint8)
    # Cibles : indices [2, 3, 4] du vecteur "state" normalisé -> [lat_err, head_err, curv_1]
    targets = np.zeros((num_samples, 3), dtype=np.float32)

    obs, _ = env.reset(seed=seed)
    controller.reset()
    ou_noise = 0.0

    for idx in range(num_samples):
        images[idx] = np.transpose(obs["image"], (2, 0, 1))
        targets[idx] = obs["state"][2:5]

        expert_action, _ = controller.predict(obs)
        # Processus d'Ornstein-Uhlenbeck pour visiter les bords de piste sans sortir
        ou_noise = 0.82 * ou_noise + noise_std * float(rng.normal())
        noisy_action = expert_action.copy()
        noisy_action[0] = float(np.clip(expert_action[0] + ou_noise, -1.0, 1.0))

        obs, _, terminated, truncated, _ = env.step(noisy_action)
        if terminated or truncated or (idx + 1) % 400 == 0:
            obs, _ = env.reset()
            controller.reset()
            ou_noise = 0.0

    env.close()
    return images, targets


def train_state_estimator(
    num_samples: int = 4000,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    save_path: str | Path = "checkpoints/state_estimator.pt",
    seed: int = 42,
) -> Tuple[StateEstimatorCNN, Dict[str, float]]:
    """Collecte les données, entraîne le `StateEstimatorCNN` et sauvegarde les poids."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Vision] Collecte de {num_samples} échantillons via le pilote Stanley...")
    images, targets = collect_stanley_dataset(num_samples=num_samples, seed=seed)

    # Split Train (85%) / Val (15%)
    n_val = max(64, int(0.15 * num_samples))
    n_train = num_samples - n_val

    x_tensor = torch.from_numpy(images).float() / 255.0
    y_tensor = torch.from_numpy(targets).float()

    train_ds = TensorDataset(x_tensor[:n_train], y_tensor[:n_train])
    val_ds = TensorDataset(x_tensor[n_train:], y_tensor[n_train:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = StateEstimatorCNN(output_dim=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.SmoothL1Loss(beta=0.1)

    best_val_loss = float("inf")
    metrics: Dict[str, float] = {}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * bx.size(0)
        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        abs_errors = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                val_loss_sum += float(criterion(pred, by).item()) * bx.size(0)
                abs_errors.append(torch.abs(pred - by).cpu().numpy())

        train_loss = train_loss_sum / n_train
        val_loss = val_loss_sum / n_val
        mae_vec = np.concatenate(abs_errors, axis=0).mean(axis=0)

        # Conversion en unités physiques pour lisibilité
        scales = AutonomousCarEnv.STATE_SCALES[2:5]
        mae_phys = mae_vec * scales
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | Train: {train_loss:.5f} | Val: {val_loss:.5f} | "
            f"MAE [lat={mae_phys[0]:.3f}m, head={np.rad2deg(mae_phys[1]):.2f}deg, curv={mae_phys[2]:.4f}]"
        )

        if val_loss <= best_val_loss:
            best_val_loss = val_loss
            metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "mae_lat_m": float(mae_phys[0]),
                "mae_head_deg": float(np.rad2deg(mae_phys[1])),
                "mae_curv": float(mae_phys[2]),
            }

    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.cpu().state_dict(), save_file)
    print(f"[Vision] Modèle sauvegardé dans : {save_file.resolve()}")
    return model, metrics


class VisionGuidedStanleyController:
    """Contrôleur hybride : estime `[lat_err, head_err, curv_1]` par CNN puis applique Stanley."""

    def __init__(self, model: StateEstimatorCNN, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.stanley = StanleyController()

    def reset(self) -> None:
        self.stanley.reset()

    def predict(
        self, observation: Dict[str, np.ndarray], deterministic: bool = True
    ) -> Tuple[np.ndarray, None]:
        del deterministic
        img = observation["image"]
        state_vec = observation["state"].copy()

        with torch.no_grad():
            inp = StateEstimatorCNN.preprocess_image(img).to(self.device)
            pred_norm = self.model(inp).cpu().numpy()[0]

        # Remplace les composantes géométriques Oracle par les prédictions du CNN
        # (la vitesse v_norm provient de l'odométrie roue `state_vec[0]`)
        estimated_state = state_vec.copy()
        estimated_state[2] = pred_norm[0]
        estimated_state[3] = pred_norm[1]
        estimated_state[4] = pred_norm[2]
        estimated_state[5] = pred_norm[2]
        estimated_state[6] = pred_norm[2]

        return self.stanley.predict(estimated_state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement du CNN d'estimation d'état.")
    parser.add_argument("--samples", type=int, default=4000, help="Nombre d'images à collecter")
    parser.add_argument("--epochs", type=int, default=15, help="Nombre d'époques")
    parser.add_argument("--batch-size", type=int, default=64, help="Taille de batch")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints/state_estimator.pt",
        help="Chemin de sauvegarde du modèle PyTorch",
    )
    args = parser.parse_args()

    train_state_estimator(
        num_samples=args.samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_path=args.output,
    )


if __name__ == "__main__":
    main()
