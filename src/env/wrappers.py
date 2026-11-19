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
