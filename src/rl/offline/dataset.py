r"""Plomberie de collecte et de chargement de trajectoires hors-ligne (`src/rl/offline/dataset.py`).

Fournit (100% fonctionnel) :
- `compute_returns_to_go` : calcule $\text{RTG}_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k$ par épisode.
- `collect_offline_trajectories` : collecte un dataset de trajectoires (`states`, `images`,
  `actions`, `rewards`, `next_states`, `dones`, `returns_to_go`, `timesteps`, `episode_ids`)
  en combinant des trajectoires expertes (Stanley Aggressive), sous-optimales (bruitées) et
  aléatoires pour offrir une distribution riche à IQL, CQL, Decision Transformer et Diffusion Policy.
- `OfflineTransitionDataset` : `Dataset` PyTorch de transitions `(s, a, r, s', done)` pour IQL / CQL.
- `SequenceTrajectoryDataset` : `Dataset` PyTorch de fenêtres causales de longueur $K$
  `(states, actions, returns_to_go, timesteps, attention_mask)` pour **Decision Transformer**.
- `ActionChunkDataset` : `Dataset` PyTorch de chunks d'actions futures `(state, action_chunk)` de
  longueur $T_p$ pour **Diffusion Policy**.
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


def compute_returns_to_go(rewards: np.ndarray, episode_ids: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Calcule la somme cumulée actualisée des récompenses futures au sein de chaque épisode."""
    rtg = np.zeros_like(rewards, dtype=np.float32)
    n = len(rewards)
    running = 0.0
    prev_ep = -1
    for i in range(n - 1, -1, -1):
        ep = int(episode_ids[i])
        if ep != prev_ep:
            running = 0.0
            prev_ep = ep
        running = float(rewards[i]) + gamma * running
        rtg[i] = running
    return rtg


def collect_offline_trajectories(
    num_steps: int = 10_000,
    difficulty: TrackDifficulty = "hard",
    enable_opponent: bool = True,
    save_path: str | Path | None = "data/offline_trajectories.npz",
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Collecte un dataset hors-ligne multi-qualité (Expert + Medium-Replay) et sauvegarde en `.npz`."""
    env = AutonomousCarEnv(
        render_mode=None,
        difficulty=difficulty,
        enable_opponent=enable_opponent,
        regenerate_track_on_reset=True,
        seed=seed,
    )
    expert = StanleyController(mode="aggressive")
    rng = np.random.default_rng(seed)

    state_dim = env.observation_space["state"].shape[0]
    states = np.zeros((num_steps, state_dim), dtype=np.float32)
    next_states = np.zeros((num_steps, state_dim), dtype=np.float32)
    actions = np.zeros((num_steps, 2), dtype=np.float32)
    rewards = np.zeros((num_steps,), dtype=np.float32)
    dones = np.zeros((num_steps,), dtype=np.float32)
    timesteps = np.zeros((num_steps,), dtype=np.int64)
    episode_ids = np.zeros((num_steps,), dtype=np.int32)

    obs, _ = env.reset(seed=seed)
    expert.reset()
    ep_id = 0
    t_in_ep = 0

    for idx in range(num_steps):
        states[idx] = obs["state"]
        timesteps[idx] = t_in_ep
        episode_ids[idx] = ep_id

        exp_act, _ = expert.predict(obs)
        # Mélange : 60% expert pur, 30% expert bruité, 10% action exploratoire
        u_rand = rng.random()
        if u_rand < 0.60:
            act = exp_act
        elif u_rand < 0.90:
            noise = rng.normal(0.0, 0.22, size=2).astype(np.float32)
            act = np.clip(exp_act + noise, -1.0, 1.0)
        else:
            act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)

        next_obs, reward, terminated, truncated, _ = env.step(act)
        done = terminated or truncated

        actions[idx] = act
        rewards[idx] = float(reward)
        next_states[idx] = next_obs["state"]
        dones[idx] = float(done)

        obs = next_obs
        t_in_ep += 1
        if done:
            obs, _ = env.reset()
            expert.reset()
            ep_id += 1
            t_in_ep = 0

    env.close()
    rtg = compute_returns_to_go(rewards, episode_ids, gamma=1.0)

    payload = {
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "next_states": next_states,
        "dones": dones,
        "returns_to_go": rtg,
        "timesteps": timesteps,
        "episode_ids": episode_ids,
    }
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **payload)
        print(f"[OfflineDataset] Trajectoires sauvegardées dans : {out.resolve()} ({num_steps} transitions)")
    return payload


class OfflineTransitionDataset(Dataset):
    """Dataset de transitions `(state, action, reward, next_state, done)` pour IQL et CQL."""

    def __init__(self, data: Dict[str, np.ndarray] | str | Path) -> None:
        super().__init__()
        if isinstance(data, (str, Path)):
            loaded = np.load(Path(data))
            data = {k: loaded[k] for k in loaded.files}

        self.states = torch.from_numpy(data["states"]).float()
        self.actions = torch.from_numpy(data["actions"]).float()
        self.rewards = torch.from_numpy(data["rewards"]).float().unsqueeze(-1)
        self.next_states = torch.from_numpy(data["next_states"]).float()
        self.dones = torch.from_numpy(data["dones"]).float().unsqueeze(-1)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "states": self.states[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_states": self.next_states[idx],
            "dones": self.dones[idx],
        }


class SequenceTrajectoryDataset(Dataset):
    """Dataset de sous-séquences causales de longueur $K$ pour **Decision Transformer**."""

    def __init__(
        self,
        data: Dict[str, np.ndarray] | str | Path,
        context_len: int = 20,
        rtg_scale: float = 100.0,
    ) -> None:
        super().__init__()
        if isinstance(data, (str, Path)):
            loaded = np.load(Path(data))
            data = {k: loaded[k] for k in loaded.files}

        self.states = data["states"]
        self.actions = data["actions"]
        self.rtg = data["returns_to_go"] / float(rtg_scale)
        self.timesteps = data["timesteps"]
        self.episode_ids = data["episode_ids"]
        self.context_len = int(context_len)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        K = self.context_len
        D = self.states.shape[1]
        A = self.actions.shape[1]
        ep = self.episode_ids[idx]

        # Collecte jusqu'à K pas en arrière dans le même épisode
        start = idx
        while (idx - start + 1) < K and start > 0 and self.episode_ids[start - 1] == ep:
            start -= 1
        actual_len = idx - start + 1

        s_pad = np.zeros((K, D), dtype=np.float32)
        a_pad = np.zeros((K, A), dtype=np.float32)
        r_pad = np.zeros((K, 1), dtype=np.float32)
        t_pad = np.zeros((K,), dtype=np.int64)
        mask = np.zeros((K,), dtype=np.float32)

        s_pad[-actual_len:] = self.states[start : idx + 1]
        a_pad[-actual_len:] = self.actions[start : idx + 1]
        r_pad[-actual_len:, 0] = self.rtg[start : idx + 1]
        t_pad[-actual_len:] = np.clip(self.timesteps[start : idx + 1], 0, 2047)
        mask[-actual_len:] = 1.0

        return {
            "states": torch.from_numpy(s_pad),
            "actions": torch.from_numpy(a_pad),
            "returns_to_go": torch.from_numpy(r_pad),
            "timesteps": torch.from_numpy(t_pad),
            "attention_mask": torch.from_numpy(mask),
        }


class ActionChunkDataset(Dataset):
    """Dataset de chunks d'actions `(state_t, actions_{t : t+H})` pour **Diffusion Policy**."""

    def __init__(
        self,
        data: Dict[str, np.ndarray] | str | Path,
        pred_horizon: int = 12,
    ) -> None:
        super().__init__()
        if isinstance(data, (str, Path)):
            loaded = np.load(Path(data))
            data = {k: loaded[k] for k in loaded.files}

        self.states = data["states"]
        self.actions = data["actions"]
        self.episode_ids = data["episode_ids"]
        self.pred_horizon = int(pred_horizon)

    def __len__(self) -> int:
        return max(1, len(self.states) - self.pred_horizon)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        H = self.pred_horizon
        ep = self.episode_ids[idx]
        chunk = np.zeros((H, self.actions.shape[1]), dtype=np.float32)
        last_valid_act = self.actions[idx]
        for h in range(H):
            cur = min(idx + h, len(self.actions) - 1)
            if self.episode_ids[cur] == ep:
                last_valid_act = self.actions[cur]
            chunk[h] = last_valid_act

        return {
            "state": torch.from_numpy(self.states[idx]).float(),
            "action_chunk": torch.from_numpy(chunk).float(),
        }
