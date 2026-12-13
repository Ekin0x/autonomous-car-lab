"""Script CLI unifié d'entraînement Online RL (`src/rl/online/train_online.py`).

Fonctionnalités :
- Supporte les 14 algorithmes Online RL (`dqn`, `double_dqn`, `dueling_dqn`, `rainbow_lite`,
  `ppo`, `td3`, `sac`, `droq`, `crossq`, `drq_v2`, `curl`, `mini_dreamer`, `td_mpc2`, `self_play`).
- Supporte le **couplage optionnel d'un modèle de Vision** (`vision_model_type` != `"none"`)
  via `VisionStateWrapper` : l'agent RL apprend alors directement à partir des prédictions de
  la caméra `64x64` (`resnet_coordconv`, `tiny_vit`, etc.) !
- Corrige proprement le masque de bootstrap (`terminated` uniquement, jamais `truncated`).
- Supporte un callback `on_progress_callback(step, agent, history)` pour observer en direct
  l'agent rouler sur le circuit pendant son entraînement !
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal

import numpy as np
import torch

from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty
from src.env.wrappers import VisionStateWrapper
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
    algo: OnlineAlgoChoice = "rainbow_lite",
    vision_model_type: str = "none",
    vision_checkpoint: str | Path | None = None,
    difficulty: TrackDifficulty = "hard",
    enable_opponent: bool = True,
    opponent_algo: str = "stanley_aggressive",
    opponent_vision: str = "none",
    opponent_checkpoint: str | Path | None = None,
    total_steps: int = 30_000,
    batch_size: int = 64,
    save_dir: str | Path = "checkpoints/online_rl",
    save_root: str | Path = "checkpoints",
    seed: int = 42,
    resume: bool = False,
    resume_path: str | Path | None = None,
    callback_every_steps: int = 0,
    on_progress_callback: Callable[[int, Any, Dict[str, Any]], None] | None = None,
) -> Dict[str, Any]:
    """Boucle d'entraînement Online RL avec couplage Vision, choix libre de l'adversaire 1v1 et callback live."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    is_discrete = algo in ("dqn", "double_dqn", "dueling_dqn", "rainbow_lite")
    use_opp = enable_opponent or (algo == "self_play")

    # Instanciation optionnelle d'un modèle adversaire personnalisé (au lieu du Stanley interne)
    opp_vis_clean = "none" if opponent_vision.strip().startswith("none") else opponent_vision.strip()
    custom_opp_policy = None
    if use_opp:
        from src.agent_factory import LabAgent

        custom_opp_policy = LabAgent(
            algo=opponent_algo,
            vision_algo=opp_vis_clean,
            state_dim=11,
            checkpoint_path=opponent_checkpoint,
            save_root=save_root,
            device=device,
        )

    base_env = AutonomousCarEnv(
        render_mode=None,
        difficulty=difficulty,
        enable_opponent=use_opp,
        opponent_speed_scale=1.0,
        opponent_policy=custom_opp_policy,
        seed=seed,
    )
    env: Any = base_env

    # Couplage optionnel d'un modèle de Vision en entrée de l'agent RL
    vis_clean = vision_model_type.strip()
    if vis_clean.startswith("none"):
        vis_clean = "none"
    loaded_vision_model = None
    if vis_clean != "none":
        if algo in ("drq_v2", "curl"):
            print(f"[OnlineRL] Info: '{algo}' est déjà End-to-End sur pixels, le modèle de vision externe est ignoré.")
        else:
            from src.agent_factory import load_vision_model

            loaded_vision_model, is_temp = load_vision_model(
                vis_clean,
                checkpoint_path=vision_checkpoint,
                save_root=save_root,
                device=device,
            )
            env = VisionStateWrapper(env, loaded_vision_model, is_temporal=is_temp, device=device)

    if is_discrete:
        env = DiscreteActionWrapper(env)

    state_dim = base_env.observation_space["state"].shape[0]
    num_disc = env.action_space.n if is_discrete else 15

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = out_dir / f"{algo}_best.pt"
    last_ckpt_path = out_dir / f"{algo}_last.pt"

    print(
        f"[OnlineRL] Algo: {algo} | Vision: {vis_clean} | Difficulty: {difficulty} | "
        f"Opponent: {custom_opp_policy.display_name if custom_opp_policy is not None else 'None'} | "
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
    ep_len = 0
    best_ep_reward = -float("inf")
    ep_idx = 0
    eps_start = 1.0

    # Protection contre l'écrasement accidentel : on lit toujours le record précédent s'il existe
    prev_metrics_file = out_dir / f"{algo}_metrics.json"
    if best_ckpt_path.exists() and prev_metrics_file.exists():
        try:
            prev_m = json.loads(prev_metrics_file.read_text(encoding="utf-8"))
            best_ep_reward = float(prev_m.get("best_ep_reward", -float("inf")))
        except Exception:
            pass

    # Reprise d'un entraînement existant si `resume=True`
    if resume:
        cand = Path(resume_path) if resume_path else (last_ckpt_path if last_ckpt_path.exists() else best_ckpt_path)
        if cand.exists() and hasattr(agent, "load"):
            agent.load(cand)
            eps_start = 0.25  # Exploration modérée pour affiner sans casser les poids appris
            print(f"[OnlineRL] 🔄 Reprise depuis : {cand} (eps_start={eps_start}, record_best={best_ep_reward:+.1f})")
        else:
            print(f"[OnlineRL] ⚠️ Reprise demandée mais aucun checkpoint trouvé à {cand} — démarrage à zéro.")
    elif best_ckpt_path.exists():
        print(f"[OnlineRL] 🛡️ Protection active : '{best_ckpt_path.name}' ne sera écrasé que si le record ({best_ep_reward:+.1f}) est battu.")

    episode_rewards: List[float] = []
    episode_lengths: List[int] = []
    episode_steps: List[int] = []
    losses_log: List[float] = []

    # Buffer rollout on-policy dédié à PPO
    ppo_rollout_steps = 1024
    ppo_states, ppo_actions, ppo_rewards, ppo_values, ppo_log_probs, ppo_dones = [], [], [], [], [], []

    # Warmup aléatoire SOTA (remplit le replay buffer avec des transitions variées avant les 1ères updates off-policy)
    is_off_policy_cont = algo in ("td3", "sac", "droq", "crossq")
    learning_starts = 0 if resume else (500 if is_off_policy_cont else max(batch_size, 256))

    for step in range(1, total_steps + 1):
        eps = max(0.05, eps_start - (eps_start - 0.05) * (step / max(1, int(0.65 * total_steps))))
        ppo_logp, ppo_val = 0.0, 0.0

        if is_off_policy_cont and step <= learning_starts:
            action = env.action_space.sample()
        elif algo == "drq_v2":
            chw = np.transpose(obs["image"], (2, 0, 1))
            stacked = np.concatenate([chw, chw, chw], axis=0)
            action = agent.select_action(stacked, step=step)
        elif algo == "curl":
            chw = np.transpose(obs["image"], (2, 0, 1))
            stacked = np.concatenate([chw, chw, chw], axis=0)
            action = agent.select_action(stacked)
        elif algo == "self_play":
            raise NotImplementedError("TODO: implémenter par Victor dans SelfPlayTrainer.run_self_play_episode")
        elif is_discrete:
            action = agent.select_action(obs["state"], epsilon=eps)
        elif algo == "ppo":
            action, ppo_logp, ppo_val = agent.select_action(obs["state"], deterministic=False)
        else:
            out_act = agent.select_action(obs["state"])
            action = out_act[0] if isinstance(out_act, tuple) else out_act

        next_obs, reward, terminated, truncated, _ = env.step(action)
        ep_done = bool(terminated or truncated)
        ep_reward += float(reward)
        ep_len += 1

        if algo == "ppo":
            ppo_states.append(obs["state"].copy())
            ppo_actions.append(np.asarray(action, dtype=np.float32).copy())
            ppo_rewards.append(float(reward))
            ppo_values.append(float(ppo_val))
            ppo_log_probs.append(float(ppo_logp))
            ppo_dones.append(float(terminated))

            if len(ppo_states) >= ppo_rollout_steps or step == total_steps:
                _, _, last_val = agent.select_action(next_obs["state"], deterministic=True)
                advs, rets = agent.compute_gae(
                    np.array(ppo_rewards, dtype=np.float32),
                    np.array(ppo_values, dtype=np.float32),
                    np.array(ppo_dones, dtype=np.float32),
                    0.0 if terminated else float(last_val),
                )
                rollout_batch = {
                    "states": torch.from_numpy(np.array(ppo_states, dtype=np.float32)),
                    "actions": torch.from_numpy(np.array(ppo_actions, dtype=np.float32)),
                    "log_probs": torch.from_numpy(np.array(ppo_log_probs, dtype=np.float32)),
                    "returns": torch.from_numpy(rets.astype(np.float32)),
                    "advantages": torch.from_numpy(advs.astype(np.float32)),
                }
                upd = agent.update(rollout_batch)
                losses_log.append(float(upd.get("policy_loss", 0.0)))
                ppo_states, ppo_actions, ppo_rewards, ppo_values, ppo_log_probs, ppo_dones = [], [], [], [], [], []
        elif hasattr(agent, "buffer"):
            # IMPORTANT RL : bootstrap mask = terminated uniquement (pas truncated !)
            agent.buffer.add(obs["state"], action, float(reward), next_obs["state"], bool(terminated))
            if getattr(agent.buffer, "size", 0) >= max(batch_size, learning_starts, 256):
                upd = agent.update(batch_size=batch_size)
                if isinstance(upd, dict):
                    first_val = next(iter(upd.values()), None)
                    if first_val is not None:
                        losses_log.append(float(first_val))

        obs = next_obs
        if ep_done:
            ep_idx += 1
            episode_rewards.append(ep_reward)
            episode_lengths.append(ep_len)
            episode_steps.append(step)

            if ep_reward > best_ep_reward and hasattr(agent, "save"):
                best_ep_reward = ep_reward
                agent.save(best_ckpt_path)

            if ep_idx % 5 == 0 or ep_idx == 1:
                avg10 = float(np.mean(episode_rewards[-10:]))
                print(
                    f"[OnlineRL] Step {step:6d}/{total_steps} | Ep {ep_idx:4d} | "
                    f"Rew: {ep_reward:+7.1f} | Avg10: {avg10:+7.1f} | Best: {best_ep_reward:+7.1f} | Len: {ep_len:3d}"
                )
            obs, _ = env.reset()
            ep_reward = 0.0
            ep_len = 0

        if (
            on_progress_callback is not None
            and callback_every_steps > 0
            and step % callback_every_steps == 0
        ):
            if hasattr(agent, "save"):
                agent.save(last_ckpt_path)
            on_progress_callback(
                step,
                agent,
                {
                    "episode_rewards": list(episode_rewards),
                    "episode_lengths": list(episode_lengths),
                    "episode_steps": list(episode_steps),
                    "vision_model_instance": loaded_vision_model,
                },
            )

    if hasattr(agent, "save"):
        agent.save(last_ckpt_path)
        if not best_ckpt_path.exists():
            agent.save(best_ckpt_path)
        print(f"[OnlineRL] Checkpoints sauvegardés : {best_ckpt_path} & {last_ckpt_path}")

    env.close()

    history: Dict[str, Any] = {
        "algo": algo,
        "vision_model_type": vis_clean,
        "total_steps": total_steps,
        "num_episodes": len(episode_rewards),
        "best_ep_reward": float(best_ep_reward) if episode_rewards else 0.0,
        "mean_last_10_reward": float(np.mean(episode_rewards[-10:])) if episode_rewards else 0.0,
        "mean_ep_length": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "episode_steps": episode_steps,
        "mean_loss": float(np.mean(losses_log[-200:])) if losses_log else 0.0,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
    }
    (out_dir / f"{algo}_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    history["agent"] = agent
    history["vision_model_instance"] = loaded_vision_model
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner unifié Online RL (14 algorithmes + couplage Vision)")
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
        default="rainbow_lite",
    )
    parser.add_argument("--vision-model", type=str, default="none", help="Modèle de vision à brancher en entrée (ou 'none')")
    parser.add_argument("--vision-ckpt", type=str, default=None, help="Chemin optionnel du checkpoint vision")
    parser.add_argument("--difficulty", type=str, choices=["easy", "medium", "hard", "mixed"], default="hard")
    parser.add_argument("--opponent", action="store_true", help="Active l'adversaire 1v1")
    parser.add_argument("--opponent-algo", type=str, default="stanley_aggressive", help="Modèle adversaire (ex: sac, td3, ppo, rainbow_lite, stanley_aggressive)")
    parser.add_argument("--opponent-vision", type=str, default="none", help="Modèle vision de l'adversaire (ou 'none')")
    parser.add_argument("--opponent-ckpt", type=str, default=None, help="Checkpoint optionnel du modèle adversaire")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--save-dir", type=str, default="checkpoints/online_rl")
    parser.add_argument("--resume", action="store_true", help="Reprend l'entraînement depuis le dernier checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_online_training(
        algo=args.algo,  # type: ignore[arg-type]
        vision_model_type=args.vision_model,
        vision_checkpoint=args.vision_ckpt,
        difficulty=args.difficulty,  # type: ignore[arg-type]
        enable_opponent=args.opponent,
        opponent_algo=args.opponent_algo,
        opponent_vision=args.opponent_vision,
        opponent_checkpoint=args.opponent_ckpt,
        total_steps=args.steps,
        batch_size=args.batch_size,
        save_dir=args.save_dir,
        resume=args.resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
