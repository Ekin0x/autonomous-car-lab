"""Plomberie de collecte et de chargement de datasets pour les 6 architectures Vision (`src/vision/`).

Fournit (100% fonctionnel) :
- `extract_semantic_mask_from_rgb` : génère automatiquement le masque de segmentation 4 classes
  `(64, 64)` (`0=herbe/fond`, `1=route/asphalte`, `2=bordures/vibreurs/lignes`, `3=voiture/rival`)
  à partir des couleurs déterministes du moteur de rendu OpenCV.
- `collect_vision_dataset` : collecte un dataset complet (`images`, `states`, `actions`,
  `semantic_masks`, `episode_ids`) via le pilote Stanley avec bruit d'exploration et le sauvegarde
  en `.npz` compressé.
- `VisionPerceptionDataset` : `torch.utils.data.Dataset` retournant pour chaque indice un dictionnaire
  complet prêt pour `ResNetCoordConv`, `MobileNetV3Small`, `TinyViT`, `MiniUNet`,
  `SpatioTemporalVisionModel` et `VQVAE`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset

from src.controllers.stanley import StanleyController
from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty


def extract_semantic_mask_from_rgb(img_rgb_uint8: np.ndarray) -> np.ndarray:
    """Extrait un masque sémantique `(H, W)` uint8 à 4 classes depuis une vue caméra RGB `(H, W, 3)`.

    Classes :
        - `0` : Herbe / Fond hors-piste (dominante verte)
        - `1` : Route / Asphalte gris sombre
        - `2` : Bordures / Vibreurs rouge-blanc & ligne centrale jaune
        - `3` : Voiture (châssis rouge/bleu saturé ou capot ego)
    """
    r = img_rgb_uint8[:, :, 0].astype(np.int16)
    g = img_rgb_uint8[:, :, 1].astype(np.int16)
    b = img_rgb_uint8[:, :, 2].astype(np.int16)

    mask = np.zeros(img_rgb_uint8.shape[:2], dtype=np.uint8)

    # Classe 1 : Asphalte gris (R, G, B proches autour de 45..95)
    is_asphalt = (np.abs(r - g) < 18) & (np.abs(g - b) < 18) & (r >= 25) & (r <= 110)
    mask[is_asphalt] = 1

    # Classe 2 : Lignes blanches / Vibreurs blancs & jaunes & rouges
    is_white_or_yellow = (r > 185) & (g > 175)
    is_curb_red = (r > 180) & (g < 75) & (b < 75)
    mask[is_white_or_yellow | is_curb_red] = 2

    # Classe 3 : Voiture rivale bleue ou capot ego en bas au centre
    is_blue_car = (b > 160) & (b - r > 60)
    mask[is_blue_car] = 3

    h, w = mask.shape
    uc, vc = w // 2, int(round(0.8125 * h))
    mask[max(0, vc - 6) : min(h, vc + 6), max(0, uc - 4) : min(w, uc + 4)] = 3
    return mask


def collect_vision_dataset(
    num_samples: int = 4000,
    difficulty: TrackDifficulty = "hard",
    enable_opponent: bool = True,
    noise_std: float = 0.16,
    save_path: str | Path | None = "data/vision_dataset.npz",
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Collecte un dataset multi-modal Vision (`images`, `states`, `actions`, `semantic_masks`)."""
    env = AutonomousCarEnv(
        render_mode=None,
        difficulty=difficulty,
        enable_opponent=enable_opponent,
        regenerate_track_on_reset=True,
        seed=seed,
    )
    controller = StanleyController(mode="aggressive")
    rng = np.random.default_rng(seed)

    state_dim = env.observation_space["state"].shape[0]
    images = np.zeros((num_samples, 3, 64, 64), dtype=np.uint8)
    masks = np.zeros((num_samples, 64, 64), dtype=np.uint8)
    states = np.zeros((num_samples, state_dim), dtype=np.float32)
    actions = np.zeros((num_samples, 2), dtype=np.float32)
    episode_ids = np.zeros((num_samples,), dtype=np.int32)

    obs, _ = env.reset(seed=seed)
    controller.reset()
    ou_noise = 0.0
    ep_id = 0

    for idx in range(num_samples):
        img_hwc = obs["image"]
        images[idx] = np.transpose(img_hwc, (2, 0, 1))
        masks[idx] = extract_semantic_mask_from_rgb(img_hwc)
        states[idx] = obs["state"]
        episode_ids[idx] = ep_id

        expert_action, _ = controller.predict(obs)
        ou_noise = 0.82 * ou_noise + noise_std * float(rng.normal())
        noisy_action = expert_action.copy()
        noisy_action[0] = float(np.clip(expert_action[0] + ou_noise, -1.0, 1.0))
        actions[idx] = noisy_action

        obs, _, terminated, truncated, _ = env.step(noisy_action)
        if terminated or truncated or (idx + 1) % 400 == 0:
            obs, _ = env.reset()
            controller.reset()
            ou_noise = 0.0
            ep_id += 1

    env.close()
    payload = {
        "images": images,
        "semantic_masks": masks,
        "states": states,
        "actions": actions,
        "episode_ids": episode_ids,
    }
    if save_path is not None:
        out_file = Path(save_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_file, **payload)
        print(f"[VisionDataset] Dataset sauvegardé dans : {out_file.resolve()} ({num_samples} samples)")
    return payload


class VisionPerceptionDataset(Dataset):
    """Dataset PyTorch unifié pour les 6 modèles de `src/vision/`."""

    def __init__(
        self,
        data: Dict[str, np.ndarray] | str | Path,
        seq_len: int = 4,
    ) -> None:
        super().__init__()
        if isinstance(data, (str, Path)):
            loaded = np.load(Path(data))
            data = {k: loaded[k] for k in loaded.files}

        self.images = data["images"]                  # (N, 3, 64, 64) uint8
        self.masks = data["semantic_masks"]           # (N, 64, 64) uint8
        self.states = data["states"]                  # (N, D) float32
        self.actions = data["actions"]                # (N, 2) float32
        self.episode_ids = data["episode_ids"]        # (N,) int32
        self.seq_len = int(seq_len)

    def __len__(self) -> int:
        return len(self.images)

    def _get_sequence(self, idx: int) -> np.ndarray:
        """Construit une séquence temporelle `(T, 3, 64, 64)` respectant les frontières d'épisode."""
        ep = self.episode_ids[idx]
        frames = []
        cur = idx
        for _ in range(self.seq_len):
            frames.append(self.images[cur])
            if cur > 0 and self.episode_ids[cur - 1] == ep:
                cur -= 1
        frames.reverse()
        return np.stack(frames, axis=0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img = torch.from_numpy(self.images[idx]).float() / 255.0
        seq = torch.from_numpy(self._get_sequence(idx)).float() / 255.0
        mask = torch.from_numpy(self.masks[idx]).long()
        full_state = torch.from_numpy(self.states[idx]).float()

        # Cibles géométriques standard 3D : [lat_err_norm, head_err_norm, curv_1_norm]
        target_state_3d = full_state[2:5]
        # Cibles dynamiques 5D pour SpatioTemporal : [v_norm, yaw_rate_norm, lat_err, head_err, curv_1]
        target_state_5d = full_state[:5]

        return {
            "image": img,
            "sequence": seq,
            "semantic_mask": mask,
            "target_state": target_state_3d,
            "target_full_state": target_state_5d,
            "action": torch.from_numpy(self.actions[idx]).float(),
        }
