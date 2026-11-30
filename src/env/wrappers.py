"""Wrappers Gymnasium pour la robustesse visuelle, l'augmentation DrQ-v2 et la sélection de modalité.

Contient :
- `VisualPerturbationWrapper` : Ajoute des masques d'occlusion noirs aléatoires (perte partielle ou
  totale de capteur) ainsi qu'un buffer FIFO de latence caméra (`delay_steps`).
- `RandomShiftWrapper` : Applique un décalage spatial aléatoire de ±`pad` pixels par réplication
  des bords (régularisation DrQ / DrQ-v2 pour l'apprentissage par renforcement sur images).
- `StateOnlyWrapper` / `ImageOnlyWrapper` : Exposent uniquement le vecteur `"state"` ou l'image
  `"image"` pour utiliser directement `MlpPolicy` ou `CnnPolicy` dans Stable-Baselines3.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class VisualPerturbationWrapper(gym.Wrapper[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray], np.ndarray]):
    """Simule des défauts matériels caméra : retard FIFO (`delay_steps`) et occlusions noires."""

    def __init__(
        self,
        env: gym.Env[Dict[str, np.ndarray], np.ndarray],
        delay_steps: int = 2,
        occlusion_prob: float = 0.25,
        blackout_prob: float = 0.03,
        max_cutout_patches: int = 2,
        min_patch_size: int = 8,
        max_patch_size: int = 22,
    ) -> None:
        super().__init__(env)
        if delay_steps < 0:
            raise ValueError("delay_steps doit être >= 0.")
        self.delay_steps = int(delay_steps)
        self.occlusion_prob = float(np.clip(occlusion_prob, 0.0, 1.0))
        self.blackout_prob = float(np.clip(blackout_prob, 0.0, 1.0))
        self.max_cutout_patches = int(max_cutout_patches)
        self.min_patch_size = int(min_patch_size)
        self.max_patch_size = int(max_patch_size)

        self._frame_buffer: Deque[np.ndarray] = deque(maxlen=self.delay_steps + 1)

    def _perturb_image(self, img: np.ndarray) -> np.ndarray:
        """Applique le buffer de retard FIFO puis les masques d'occlusion noirs aléatoires."""
        self._frame_buffer.append(img.copy())
        # La frame sortie du FIFO est la plus ancienne (retard de delay_steps)
        delayed_img = self._frame_buffer[0].copy()

        rng = self.unwrapped.np_random
        # Perte capteur complète ponctuelle (frame noire)
        if rng.random() < self.blackout_prob:
            delayed_img.fill(0)
            return delayed_img

        # Masques rectangulaires d'occlusion (Cutout noir)
        if rng.random() < self.occlusion_prob:
            h, w, _ = delayed_img.shape
            num_patches = int(rng.integers(1, self.max_cutout_patches + 1))
            for _ in range(num_patches):
                ph = int(rng.integers(self.min_patch_size, self.max_patch_size + 1))
                pw = int(rng.integers(self.min_patch_size, self.max_patch_size + 1))
                y0 = int(rng.integers(0, max(1, h - ph + 1)))
                x0 = int(rng.integers(0, max(1, w - pw + 1)))
                delayed_img[y0 : y0 + ph, x0 : x0 + pw, :] = 0

        return delayed_img

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Dict[str, Any] | None = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._frame_buffer.clear()
        for _ in range(self.delay_steps + 1):
            self._frame_buffer.append(obs["image"].copy())

        obs = dict(obs)
        obs["image"] = self._perturb_image(obs["image"])
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = dict(obs)
        obs["image"] = self._perturb_image(obs["image"])
        return obs, reward, terminated, truncated, info


class RandomShiftWrapper(gym.ObservationWrapper[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]):
    """Augmentation DrQ-v2 : décalage spatial aléatoire de ±`max_shift` pixels sur `"image"`."""

    def __init__(
        self,
        env: gym.Env[Dict[str, np.ndarray], np.ndarray],
        max_shift: int = 4,
    ) -> None:
        super().__init__(env)
        self.max_shift = int(max_shift)

    def observation(self, observation: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        if self.max_shift <= 0:
            return observation

        img = observation["image"]
        h, w, _ = img.shape
        pad = self.max_shift

        # Padding par réplication des bordures puis crop aléatoire de taille (h, w)
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        rng = self.unwrapped.np_random
        dy = int(rng.integers(0, 2 * pad + 1))
        dx = int(rng.integers(0, 2 * pad + 1))
        shifted = padded[dy : dy + h, dx : dx + w, :]

        out = dict(observation)
        out["image"] = shifted
        return out


class StateOnlyWrapper(gym.ObservationWrapper[np.ndarray, np.ndarray, Dict[str, np.ndarray]]):
    """Extrait uniquement le vecteur `"state"` (Oracle) pour entraîner une `MlpPolicy`."""

    def __init__(self, env: gym.Env[Dict[str, np.ndarray], np.ndarray]) -> None:
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Dict)
        self.observation_space = env.observation_space["state"]

    def observation(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        return observation["state"]


class ImageOnlyWrapper(gym.ObservationWrapper[np.ndarray, np.ndarray, Dict[str, np.ndarray]]):
    """Extrait uniquement l'observation `"image"` `(64, 64, 3)` pour entraîner une `CnnPolicy`."""

    def __init__(self, env: gym.Env[Dict[str, np.ndarray], np.ndarray]) -> None:
        super().__init__(env)
        assert isinstance(env.observation_space, spaces.Dict)
        self.observation_space = env.observation_space["image"]

    def observation(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        return observation["image"]


class VisionStateWrapper(gym.ObservationWrapper[Dict[str, np.ndarray], np.ndarray, Dict[str, np.ndarray]]):
    """Connecte un modèle de Vision PyTorch à n'importe quel agent RL ou contrôleur.

    À chaque pas, la caméra `obs["image"]` `(64, 64, 3)` est passée dans `vision_model` (figé,
    sans gradient) et ses prédictions remplacent les états géométriques Oracle dans `obs["state"]` :
    - Modèles 3D (`resnet_coordconv`, `tiny_vit`, `mobilenet_v3`, `state_estimator`) :
      remplacent `[lateral_error, heading_error, curvature_ahead_1]` (indices 2..4, et propagent
      `curvature_ahead_1` aux indices 5..6).
    - Modèle 5D (`spatio_temporal`, séquence de 4 frames) :
      remplace `[v, yaw_rate, lateral_error, heading_error, curvature_ahead_1]` (indices 0..4).
    """

    def __init__(
        self,
        env: gym.Env[Dict[str, np.ndarray], np.ndarray],
        vision_model: Any,
        is_temporal: bool = False,
        seq_len: int = 4,
        device: str = "cpu",
    ) -> None:
        super().__init__(env)
        self.vision_model = vision_model
        self.is_temporal = bool(is_temporal)
        self.seq_len = int(seq_len)
        self.device = device
        self._seq_buffer: Deque[np.ndarray] = deque(maxlen=self.seq_len)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Dict[str, Any] | None = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        self._seq_buffer.clear()
        return super().reset(seed=seed, options=options)

    def observation(self, observation: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        import torch

        img = observation["image"]
        chw = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0

        was_training = self.vision_model.training
        self.vision_model.eval()
        with torch.no_grad():
            if self.is_temporal:
                while len(self._seq_buffer) < self.seq_len:
                    self._seq_buffer.append(chw)
                self._seq_buffer.append(chw)
                inp = torch.from_numpy(np.stack(list(self._seq_buffer), axis=0)).unsqueeze(0).to(self.device)
            else:
                inp = torch.from_numpy(chw).unsqueeze(0).to(self.device)
            pred = self.vision_model(inp)
            if isinstance(pred, tuple):
                pred = pred[0]
            pred_np = pred.detach().cpu().numpy()[0]
        if was_training:
            self.vision_model.train()

        est_state = observation["state"].copy()
        if self.is_temporal and pred_np.shape[0] >= 5:
            est_state[:5] = pred_np[:5]
            est_state[5] = pred_np[4]
            est_state[6] = pred_np[4]
        else:
            est_state[2:5] = pred_np[:3]
            est_state[5] = pred_np[2]
            est_state[6] = pred_np[2]

        out = dict(observation)
        out["state"] = est_state.astype(np.float32)
        return out
