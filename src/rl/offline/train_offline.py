"""Script CLI unifié d'entraînement Imitation & Offline RL (`src/rl/offline/train_offline.py`).

Supporte les 5 algorithmes :
1. `dagger`    -> `DAggerTrainer`
2. `dt`        -> `DecisionTransformer`
3. `iql`       -> `IQLAgent`
4. `cql`       -> `CQLAgent`
5. `diffusion` -> `DiffusionPolicyAgent`

Retourne un dictionnaire d'historique (`epoch_losses`, `checkpoint_path`, `agent`) et supporte
un callback `on_epoch_end(epoch, model_or_agent, loss)` pour le suivi live.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.controllers.stanley import StanleyController
from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty
from src.rl.offline.dagger import DAggerTrainer
from src.rl.offline.dataset import (
    ActionChunkDataset,
    OfflineTransitionDataset,
    SequenceTrajectoryDataset,
    collect_offline_trajectories,
)
from src.rl.offline.decision_transformer import DecisionTransformer
from src.rl.offline.diffusion_policy import DiffusionPolicyAgent
from src.rl.offline.iql_cql import CQLAgent, IQLAgent

OfflineAlgoChoice = Literal["dagger", "dt", "iql", "cql", "diffusion"]


def run_offline_training(
    algo: OfflineAlgoChoice = "iql",
    dataset_path: str | Path = "data/offline_trajectories.npz",
    num_collect_steps: int = 10_000,
    difficulty: TrackDifficulty = "hard",
    enable_opponent: bool = True,
    epochs: int = 20,
    batch_size: int = 64,
    save_dir: str | Path = "checkpoints/offline_rl",
    seed: int = 42,
    on_epoch_end: Callable[[int, Any, float], None] | None = None,
) -> Dict[str, Any]:
    """Exécute le pipeline d'entraînement pour l'algorithme Offline RL / Imitation choisi."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_dir / f"{algo}_best.pt"
    epoch_losses: List[float] = []

    if algo == "dagger":
        env = AutonomousCarEnv(
            render_mode=None,
            difficulty=difficulty,
            enable_opponent=enable_opponent,
            seed=seed,
        )
        state_dim = env.observation_space["state"].shape[0]
        expert = StanleyController(mode="aggressive")
        trainer = DAggerTrainer(state_dim=state_dim, expert_controller=expert, device=device)

        print(f"[OfflineRL] Lancement de DAgger ({epochs} itérations) | StateDim={state_dim} | Device={device}")
        for it in range(epochs):
            beta = trainer.compute_beta(it)
            trainer.collect_and_query_expert(env, num_steps=1000, beta=beta)
            loss = float(trainer.train_policy_epoch(batch_size=batch_size))
            epoch_losses.append(loss)
            print(f"DAgger Iter {it + 1:02d}/{epochs:02d} | Beta: {beta:.3f} | Loss: {loss:.5f}")
            trainer.save(ckpt_file)
            if on_epoch_end is not None:
                on_epoch_end(it + 1, trainer, loss)
        env.close()
        return {"algo": algo, "epoch_losses": epoch_losses, "checkpoint_path": str(ckpt_file), "agent": trainer}

    ds_file = Path(dataset_path)
    if not ds_file.exists():
        print(f"[OfflineRL] Collecte initiale du dataset ({num_collect_steps} transitions) -> {ds_file}")
        raw_data = collect_offline_trajectories(
            num_steps=num_collect_steps,
            difficulty=difficulty,
            enable_opponent=enable_opponent,
            save_path=ds_file,
            seed=seed,
        )
    else:
        print(f"[OfflineRL] Chargement du dataset existant : {ds_file}")
        loaded = np.load(ds_file)
        raw_data = {k: loaded[k] for k in loaded.files}

    state_dim = int(raw_data["states"].shape[1])
    print(f"[OfflineRL] Algo: {algo.upper()} | StateDim: {state_dim} | Device: {device} | Epochs: {epochs}")

    trained_obj: Any = None
    if algo == "dt":
        dataset: Any = SequenceTrajectoryDataset(raw_data, context_len=20)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        model = DecisionTransformer(state_dim=state_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        for ep in range(1, epochs + 1):
            losses = []
            for batch in loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad()
                loss_dict = model.compute_loss(batch_dev)
                loss_dict["loss"].backward()
                optimizer.step()
                losses.append(float(loss_dict["loss"].item()))
            mean_l = float(np.mean(losses))
            epoch_losses.append(mean_l)
            print(f"DT Epoch {ep:02d}/{epochs:02d} | Loss: {mean_l:.5f}")
            model.save(ckpt_file)
            if on_epoch_end is not None:
                on_epoch_end(ep, model, mean_l)
        trained_obj = model

    elif algo in ("iql", "cql"):
        dataset = OfflineTransitionDataset(raw_data)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        agent = (
            IQLAgent(state_dim=state_dim, device=device)
            if algo == "iql"
            else CQLAgent(state_dim=state_dim, device=device)
        )
        for ep in range(1, epochs + 1):
            losses = []
            for batch in loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                upd = agent.update(batch_dev)
                if isinstance(upd, dict) and upd:
                    losses.append(float(next(iter(upd.values()))))
            mean_l = float(np.mean(losses)) if losses else 0.0
            epoch_losses.append(mean_l)
            print(f"{algo.upper()} Epoch {ep:02d}/{epochs:02d} | Loss: {mean_l:.5f}")
            agent.save(ckpt_file)
            if on_epoch_end is not None:
                on_epoch_end(ep, agent, mean_l)
        trained_obj = agent

    elif algo == "diffusion":
        dataset = ActionChunkDataset(raw_data, pred_horizon=12)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        agent = DiffusionPolicyAgent(state_dim=state_dim, pred_horizon=12, device=device)
        optimizer = torch.optim.AdamW(agent.noise_pred_net.parameters(), lr=3e-4, weight_decay=1e-4)
        for ep in range(1, epochs + 1):
            losses = []
            for batch in loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad()
                loss_dict = agent.compute_loss(batch_dev)
                loss_dict["loss"].backward()
                optimizer.step()
                losses.append(float(loss_dict["loss"].item()))
            mean_l = float(np.mean(losses))
            epoch_losses.append(mean_l)
            print(f"Diffusion Policy Epoch {ep:02d}/{epochs:02d} | Loss: {mean_l:.5f}")
            agent.save(ckpt_file)
            if on_epoch_end is not None:
                on_epoch_end(ep, agent, mean_l)
        trained_obj = agent

    summary = {"algo": algo, "epoch_losses": epoch_losses, "checkpoint_path": str(ckpt_file)}
    (out_dir / f"{algo}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["agent"] = trained_obj
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner unifié Imitation & Offline RL")
    parser.add_argument("--algo", type=str, choices=["dagger", "dt", "iql", "cql", "diffusion"], default="iql")
    parser.add_argument("--dataset", type=str, default="data/offline_trajectories.npz")
    parser.add_argument("--collect-steps", type=int, default=10_000)
    parser.add_argument("--difficulty", type=str, choices=["easy", "medium", "hard", "mixed"], default="hard")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--save-dir", type=str, default="checkpoints/offline_rl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_offline_training(
        algo=args.algo,  # type: ignore[arg-type]
        dataset_path=args.dataset,
        num_collect_steps=args.collect_steps,
        difficulty=args.difficulty,  # type: ignore[arg-type]
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_dir=args.save_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
