"""Entraînement et évaluation RL (PPO / SAC) avec Stable-Baselines3.

Modes supportés (`--mode`) :
- `state` : Apprentissage sur le vecteur `"state"` (7D en solo, 11D avec `--opponent`) avec `MlpPolicy`.
- `image` : Apprentissage End-to-End sur `"image"` `(64, 64, 3)` avec `CnnPolicy` et
  extracteur `CustomTinyCNN` adapté aux résolutions `64x64`.
- `image_drq` : Apprentissage End-to-End sur `"image"` enrichi par `RandomShiftWrapper` (±4 px,
  style DrQ-v2) et optionnellement `VisualPerturbationWrapper`.

Supporte également `--difficulty` (`easy`, `medium`, `hard`, `mixed`) et `--opponent` (duel 1v1).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, Literal

import cv2
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecTransposeImage
import torch
import torch.nn as nn

from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty
from src.env.wrappers import (
    ImageOnlyWrapper,
    RandomShiftWrapper,
    StateOnlyWrapper,
    VisualPerturbationWrapper,
)

RLMode = Literal["state", "image", "image_drq"]
RLAlgo = Literal["ppo", "sac"]


class CustomTinyCNN(BaseFeaturesExtractor):
    """Extracteur de caractéristiques CNN compact adapté aux observations `(C, 64, 64)`."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128) -> None:
        super().__init__(observation_space, features_dim)
        n_input_channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
        )
        with torch.no_grad():
            sample = torch.zeros(1, *observation_space.shape)
            n_flatten = int(self.cnn(sample).shape[1])

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))


def make_car_env(
    mode: RLMode = "state",
    difficulty: TrackDifficulty = "medium",
    enable_opponent: bool = False,
    visual_perturbations: bool = False,
    max_episode_steps: int = 800,
    seed: int = 0,
) -> Callable[[], gym.Env]:
    """Fabrique une fonction d'instanciation d'environnement compatible `DummyVecEnv`."""

    def _init() -> gym.Env:
        env: gym.Env = AutonomousCarEnv(
            render_mode="rgb_array",
            difficulty=difficulty,
            enable_opponent=enable_opponent,
            max_episode_steps=max_episode_steps,
            regenerate_track_on_reset=True,
            seed=seed,
        )
        if visual_perturbations:
            env = VisualPerturbationWrapper(env, delay_steps=1, occlusion_prob=0.2)
        if mode == "image_drq":
            env = RandomShiftWrapper(env, max_shift=4)

        if mode == "state":
            env = StateOnlyWrapper(env)
        elif mode in ("image", "image_drq"):
            env = ImageOnlyWrapper(env)
        else:
            raise ValueError(f"Mode RL inconnu: {mode}")

        return Monitor(env)

    return _init


def train_rl_agent(
    algo: RLAlgo = "ppo",
    mode: RLMode = "state",
    difficulty: TrackDifficulty = "medium",
    enable_opponent: bool = False,
    total_timesteps: int = 30_000,
    visual_perturbations: bool = False,
    save_dir: str | Path = "checkpoints/rl",
    seed: int = 42,
) -> PPO | SAC:
    """Lance l'entraînement PPO ou SAC selon la modalité et la difficulté choisies."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vec_env = DummyVecEnv(
        [
            make_car_env(
                mode=mode,
                difficulty=difficulty,
                enable_opponent=enable_opponent,
                visual_perturbations=visual_perturbations,
                seed=seed,
            )
        ]
    )

    if mode in ("image", "image_drq"):
        vec_env = VecTransposeImage(vec_env)
        vec_env = VecFrameStack(vec_env, n_stack=3, channels_order="first")
        policy_name = "CnnPolicy"
        policy_kwargs: Dict = {
            "features_extractor_class": CustomTinyCNN,
            "features_extractor_kwargs": {"features_dim": 128},
            "net_arch": [128, 64],
        }
    else:
        policy_name = "MlpPolicy"
        policy_kwargs = {"net_arch": [128, 128]}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"[RL] Entraînement {algo.upper()} | Mode: {mode} | Difficulty: {difficulty} | "
        f"Opponent: {enable_opponent} | Device: {device} | Steps: {total_timesteps}"
    )

    if algo.lower() == "ppo":
        model: PPO | SAC = PPO(
            policy=policy_name,
            env=vec_env,
            learning_rate=3e-4,
            n_steps=1024,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=device,
            verbose=1,
        )
    elif algo.lower() == "sac":
        model = SAC(
            policy=policy_name,
            env=vec_env,
            learning_rate=3e-4,
            buffer_size=25_000 if mode != "state" else 100_000,
            learning_starts=500,
            batch_size=64,
            tau=0.005,
            gamma=0.99,
            train_freq=1,
            gradient_steps=1,
            policy_kwargs=policy_kwargs,
            seed=seed,
            device=device,
            verbose=1,
        )
    else:
        raise ValueError(f"Algorithme non supporté: {algo}")

    model.learn(total_timesteps=total_timesteps, progress_bar=False)

    suffix = f"_{difficulty}{'_1v1' if enable_opponent else ''}"
    model_path = out_dir / f"{algo.lower()}_{mode}{suffix}"
    model.save(str(model_path))
    print(f"[RL] Modèle sauvegardé dans : {model_path}.zip")
    vec_env.close()
    return model


def record_evaluation_video(
    policy_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
    video_path: str | Path = "videos/eval_episode.mp4",
    difficulty: TrackDifficulty = "hard",
    enable_opponent: bool = False,
    num_steps: int = 400,
    seed: int = 123,
) -> Path:
    """Enregistre une vidéo MP4 du tableau de bord complet (100% headless via OpenCV)."""
    out_file = Path(video_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    env = AutonomousCarEnv(
        render_mode="rgb_array",
        difficulty=difficulty,
        enable_opponent=enable_opponent,
        regenerate_track_on_reset=False,
        seed=seed,
    )
    obs, _ = env.reset(seed=seed)

    first_frame = env.render()
    assert first_frame is not None
    h, w, _ = first_frame.shape

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_file), fourcc, 20.0, (w, h))

    total_reward = 0.0
    for _ in range(num_steps):
        frame_rgb = env.render()
        if frame_rgb is not None:
            writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

        action = policy_fn(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated or truncated:
            obs, _ = env.reset()

    writer.release()
    env.close()
    print(f"[RL] Vidéo MP4 générée : {out_file.resolve()} (Récompense cumulée: {total_reward:.1f})")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement RL (PPO / SAC) sur AutonomousCarEnv")
    parser.add_argument("--algo", type=str, choices=["ppo", "sac"], default="ppo")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["state", "image", "image_drq"],
        default="state",
        help="Modalité d'observation : state (Oracle), image (End-to-End), image_drq (+RandomShift)",
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        choices=["easy", "medium", "hard", "mixed"],
        default="medium",
        help="Difficulté du circuit généré",
    )
    parser.add_argument("--opponent", action="store_true", help="Active le mode course 1v1 avec rival")
    parser.add_argument("--timesteps", type=int, default=20_000)
    parser.add_argument("--perturb", action="store_true", help="Active VisualPerturbationWrapper")
    parser.add_argument("--save-dir", type=str, default="checkpoints/rl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_rl_agent(
        algo=args.algo,  # type: ignore[arg-type]
        mode=args.mode,  # type: ignore[arg-type]
        difficulty=args.difficulty,  # type: ignore[arg-type]
        enable_opponent=args.opponent,
        total_timesteps=args.timesteps,
        visual_perturbations=args.perturb,
        save_dir=args.save_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
