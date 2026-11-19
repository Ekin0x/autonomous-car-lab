"""Self-Play en Mode Course 1v1 (`src/rl/online/self_play.py`).

Objectif :
- Entraîner un agent de course et de dépassement en duel 1v1 (`AutonomousCarEnv(enable_opponent=True)`)
  contre un **pool évolutif d'adversaires historiques** (snapshots périodiques de la politique + baseline Stanley)
  afin d'éviter les cycles d'oubli catastrophique et d'apprendre à la fois l'attaque (dépassement) et la défense.

Plomberie fournie :
- `OpponentPool` : gère le répertoire de snapshots `.pt`, l'enregistrement de nouveaux checkpoints
  et le suivi des scores / taux de victoire (Elo / Win-Rate).
Méthodes à compléter par Victor :
- `sample_opponent_strategy` (échantillonnage prioritisé / PFSP des adversaires du pool)
- `should_snapshot_policy` (critère de promotion d'un nouveau snapshot dans le pool)
- `compute_self_play_reward_shaping`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch


@dataclass
class OpponentEntry:
    """Métadonnées d'un adversaire stocké dans l'`OpponentPool`."""

    name: str
    checkpoint_path: Path | None
    elo_rating: float = 1200.0
    games_played: int = 0
    wins_against_ego: int = 0
    meta: Dict[str, Any] = field(default_factory=dict)


class OpponentPool:
    """Gestionnaire fonctionnel d'un pool de snapshots d'adversaires pour l'entraînement 1v1."""

    def __init__(self, pool_dir: str | Path = "checkpoints/self_play_pool", max_pool_size: int = 15) -> None:
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.max_pool_size = int(max_pool_size)
        self.entries: List[OpponentEntry] = [
            OpponentEntry(name="stanley_standard", checkpoint_path=None, elo_rating=1150.0),
            OpponentEntry(name="stanley_aggressive", checkpoint_path=None, elo_rating=1300.0),
        ]

    def register_snapshot(self, model_state_dict: Dict[str, Any], step: int, elo: float = 1200.0) -> OpponentEntry:
        """Sauvegarde un snapshot `.pt` de l'agent courant et l'ajoute au pool d'adversaires."""
        snap_name = f"snapshot_step_{step:07d}"
        ckpt_file = self.pool_dir / f"{snap_name}.pt"
        torch.save(model_state_dict, ckpt_file)

        entry = OpponentEntry(name=snap_name, checkpoint_path=ckpt_file, elo_rating=elo)
        self.entries.append(entry)
        if len(self.entries) > self.max_pool_size:
            # Conserve toujours les deux baselines Stanley à l'indice 0 et 1
            removed = self.entries.pop(2)
            if removed.checkpoint_path and removed.checkpoint_path.exists():
                removed.checkpoint_path.unlink(missing_ok=True)
        return entry

    def sample_opponent(self, mode: str = "pfsp") -> OpponentEntry:
        """Sélectionne un adversaire dans `self.entries` (ex: Uniforme, Dernier snapshot, ou Prioritized Fictitious Self-Play).

        Args:
            mode: `"uniform"`, `"latest"`, ou `"pfsp"` (pondéré par le taux de défaite ou la proximité Elo).
        """
        raise NotImplementedError("TODO: implémenter par Victor")

    def update_elo(self, ego_elo: float, opponent_entry: OpponentEntry, ego_won: bool, k_factor: float = 32.0) -> float:
        """Met à jour le classement Elo de l'agent Ego et de `opponent_entry` après un duel 1v1."""
        raise NotImplementedError("TODO: implémenter par Victor")


class SelfPlayTrainer:
    """Orchestrateur d'entraînement Self-Play 1v1 sur `AutonomousCarEnv(enable_opponent=True)`."""

    def __init__(
        self,
        pool: OpponentPool | None = None,
        snapshot_freq_episodes: int = 25,
        win_rate_threshold: float = 0.65,
    ) -> None:
        self.pool = pool or OpponentPool()
        self.snapshot_freq_episodes = snapshot_freq_episodes
        self.win_rate_threshold = win_rate_threshold
        self.ego_elo = 1200.0

    def should_promote_to_pool(self, recent_win_rate: float, episode_idx: int) -> bool:
        """Décide si la politique courante doit être figée et ajoutée à `self.pool`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def run_self_play_episode(
        self,
        env: Any,
        ego_policy_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
        opponent_policy_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
    ) -> Dict[str, float]:
        """Déroule un duel complet via `env.step_duel(ego_act, opp_act)` et collecte les transitions."""
        raise NotImplementedError("TODO: implémenter par Victor")
