"""Script CLI unifié d'entraînement Online RL (`src/rl/online/train_online.py`).

Permet de lancer en ligne de commande ou depuis Google Colab n'importe lequel des algorithmes :
- Discrets (From Scratch) : `dqn`, `double_dqn`, `dueling_dqn`, `rainbow_lite`
- Continus Standards      : `ppo`, `td3`, `sac`
- Haute Efficacité UTD    : `droq`, `crossq`
- RL Visuel (Caméra 64x64): `drq_v2`, `curl`
- Model-Based RL          : `mini_dreamer`, `td_mpc2`
- Duel 1v1                : `self_play`
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty
from src.rl.online.continuous_algos import PPOAgent, SACAgent, TD3Agent
from src.rl.online.droq_crossq import CrossQAgent, DroQAgent
from src.rl.online.model_based.mini_dreamer import MiniDreamerAgent
from src.rl.online.model_based.td_mpc2 import TDMPC2Agent
from src.rl.online.rainbow_from_scratch import DiscreteActionWrapper, RainbowLiteAgent
from src.rl.online.self_play import SelfPlayTrainer
from src.rl.online.visual_rl.curl import CURLSACAgent
from src.rl.online.visual_rl.drq_v2 import DrQv2Agent

OnlineAlgoChoice = Literal[
    "dqn",
    "double_dqn",
    "dueling_dqn",
    "rainbow_lite",
    "ppo",
    "td3",
    "sac",
    "droq",
    "crossq",
    "drq_v2",
    "curl",
    "mini_dreamer",
    "td_mpc2",
    "self_play",
]


def build_online_agent(
    algo: OnlineAlgoChoice,
    state_dim: int,
    num_discrete_actions: int,
    device: str,
) -> Any:
    """Instancie l'agent Online RL correspondant à `algo`."""
    if algo == "dqn":
        return RainbowLiteAgent(state_dim, num_discrete_actions, double_dqn=False, dueling=False, use_per=False, device=device)
    if algo == "double_dqn":
        return RainbowLiteAgent(state_dim, num_discrete_actions, double_dqn=True, dueling=False, use_per=False, device=device)
    if algo == "dueling_dqn":
        return RainbowLiteAgent(state_dim, num_discrete_actions, double_dqn=True, dueling=True, use_per=False, device=device)
    if algo == "rainbow_lite":
        return RainbowLiteAgent(state_dim, num_discrete_actions, double_dqn=True, dueling=True, use_per=True, device=device)
    if algo == "ppo":
        return PPOAgent(state_dim=state_dim, device=device)
    if algo == "td3":
        return TD3Agent(state_dim=state_dim, device=device)
    if algo == "sac":
        return SACAgent(state_dim=state_dim, device=device)
    if algo == "droq":
        return DroQAgent(state_dim=state_dim, device=device)
    if algo == "crossq":
        return CrossQAgent(state_dim=state_dim, device=device)
    if algo == "drq_v2":
        return DrQv2Agent(obs_shape=(9, 64, 64), device=device)
    if algo == "curl":
        return CURLSACAgent(obs_shape=(9, 64, 64), device=device)
    if algo == "mini_dreamer":
        return MiniDreamerAgent(obs_dim=state_dim, device=device)
    if algo == "td_mpc2":
        return TDMPC2Agent(obs_dim=state_dim, device=device)
    if algo == "self_play":
        return SelfPlayTrainer()
    raise ValueError(f"Algorithme Online RL inconnu : {algo}")


def run_online_training(
    algo: OnlineAlgoChoice = "sac",
    difficulty: TrackDifficulty = "hard",
    enable_opponent: bool = False,
    total_steps: int = 50_000,
    batch_size: int = 128,
    save_dir: str | Path = "checkpoints/online_rl",
    seed: int = 42,
) -> None:
    """Boucle d'entraînement générique Online RL avec gestion de l'environnement et des checkpoints."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    is_discrete = algo in ("dqn", "double_dqn", "dueling_dqn", "rainbow_lite")
    use_opp = enable_opponent or (algo == "self_play")

    base_env = AutonomousCarEnv(
        render_mode=None,
        difficulty=difficulty,
        enable_opponent=use_opp,
        seed=seed,
    )
    env = DiscreteActionWrapper(base_env) if is_discrete else base_env

    state_dim = base_env.observation_space["state"].shape[0]
    num_disc = env.action_space.n if is_discrete else 15  # type: ignore[attr-defined]

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[OnlineRL] Algo: {algo} | Difficulty: {difficulty} | Opponent: {use_opp} | "
        f"StateDim: {state_dim} | Device: {device} | Steps: {total_steps}"
    )

    agent = build_online_agent(
        algo=algo,
        state_dim=state_dim,
        num_discrete_actions=num_disc,
        device=device,
    )

    obs, _ = env.reset(seed=seed)
    ep_reward = 0.0
    best_ep_reward = -float("inf")
    ep_idx = 0

    for step in range(1, total_steps + 1):
        # Décroissance linéaire d'epsilon pour les algos discrets (DQN / Rainbow-Lite)
        eps = max(0.05, 1.0 - 0.95 * (step / max(1, int(0.6 * total_steps))))

        if algo in ("drq_v2",):
            chw = np.transpose(obs["image"], (2, 0, 1))
            stacked = np.concatenate([chw, chw, chw], axis=0)
            action = agent.select_action(stacked, step=step)
        elif algo in ("curl",):
            chw = np.transpose(obs["image"], (2, 0, 1))
            stacked = np.concatenate([chw, chw, chw], axis=0)
            action = agent.select_action(stacked)
        elif algo == "self_play":
            raise NotImplementedError("TODO: implémenter par Victor dans SelfPlayTrainer.run_self_play_episode")
        elif is_discrete:
            action = agent.select_action(obs["state"], epsilon=eps)
        else:
            out_act = agent.select_action(obs["state"])
            action = out_act[0] if isinstance(out_act, tuple) else out_act

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        ep_reward += reward

        if hasattr(agent, "buffer"):
            agent.buffer.add(obs["state"], action, reward, next_obs["state"], done)
            if getattr(agent.buffer, "size", 0) >= batch_size:
                agent.update(batch_size=batch_size)

        obs = next_obs
        if done:
            ep_idx += 1
            if ep_reward > best_ep_reward and hasattr(agent, "save"):
                best_ep_reward = ep_reward
                agent.save(out_dir / f"{algo}_best.pt")
            if ep_idx % 5 == 0 or ep_idx == 1:
                print(
                    f"[OnlineRL] Step {step:6d}/{total_steps} | Ep {ep_idx:4d} | "
                    f"Reward: {ep_reward:+8.2f} | Best: {best_ep_reward:+8.2f}"
                )
            obs, _ = env.reset()
            ep_reward = 0.0

    if hasattr(agent, "save"):
        final_path = agent.save(out_dir / f"{algo}_last.pt")
        if not (out_dir / f"{algo}_best.pt").exists():
            agent.save(out_dir / f"{algo}_best.pt")
        print(f"[OnlineRL] Checkpoint sauvegardé : {final_path}")

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner unifié Online RL (14 algorithmes)")
    parser.add_argument(
        "--algo",
        type=str,
        choices=[
            "dqn",
            "double_dqn",
            "dueling_dqn",
            "rainbow_lite",
            "ppo",
            "td3",
            "sac",
            "droq",
            "crossq",
            "drq_v2",
            "curl",
            "mini_dreamer",
            "td_mpc2",
            "self_play",
        ],
        default="sac",
    )
    parser.add_argument("--difficulty", type=str, choices=["easy", "medium", "hard", "mixed"], default="hard")
    parser.add_argument("--opponent", action="store_true", help="Active l'adversaire 1v1")
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--save-dir", type=str, default="checkpoints/online_rl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_online_training(
        algo=args.algo,  # type: ignore[arg-type]
        difficulty=args.difficulty,  # type: ignore[arg-type]
        enable_opponent=args.opponent,
        total_steps=args.steps,
        batch_size=args.batch_size,
        save_dir=args.save_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
