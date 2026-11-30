"""Fabrique universelle d'agents (`src/agent_factory.py`).

Plomberie permettant d'instancier et de charger n'importe quel algorithme du laboratoire
(Contrôle classique, Vision + Stanley, Online RL, Offline RL, Contrôle Optimal, Stable-Baselines3)
sous une interface commune `LabAgent` utilisable directement dans :
- `scripts/race_arena.py` (Duel 1v1 entre deux algorithmes quelconques)
- `scripts/eval_suite.py` (Benchmark comparatif)
- `notebooks/colab_lab_starter.ipynb` (Sélection par menu déroulant Colab)
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List

import numpy as np
import torch

from src.controllers.stanley import StanleyController, StanleyParams
from src.rl.online.rainbow_from_scratch import ActionDiscretizer, RainbowLiteAgent

# Liste exhaustive des identifiants d'algorithmes sélectionnables dans Colab & race_arena.py
ALL_LAB_ALGOS: List[str] = [
    # Contrôle classique (prêts à l'emploi)
    "stanley_aggressive",
    "stanley_standard",
    # Vision + Stanley (couplage perception -> contrôle)
    "vision:resnet_coordconv",
    "vision:tiny_vit",
    "vision:mobilenet_v3",
    "vision:spatio_temporal",
    "vision:state_estimator",
    # Online RL Discret (From Scratch)
    "dqn",
    "double_dqn",
    "dueling_dqn",
    "rainbow_lite",
    # Online RL Continu & Avancé
    "ppo",
    "td3",
    "sac",
    "droq",
    "crossq",
    "drq_v2",
    "curl",
    "mini_dreamer",
    "td_mpc2",
    # Offline RL & Imitation
    "dagger",
    "dt",
    "iql",
    "cql",
    "diffusion",
    # Contrôle Optimal & Sécurité
    "lqr",
    "ltv_mpc",
    "residual_cbf",
    # Baseline Stable-Baselines3 (.zip)
    "sb3_rl",
]


def _default_checkpoint_path(algo: str) -> Path | None:
    """Retourne le chemin de checkpoint par défaut pour un algorithme donné."""
    if algo.startswith("vision:"):
        model_name = algo.split(":", 1)[1]
        if model_name == "state_estimator":
            return Path("checkpoints/state_estimator.pt")
        return Path(f"checkpoints/vision/{model_name}_best.pt")
    if algo in ("dqn", "double_dqn", "dueling_dqn", "rainbow_lite", "ppo", "td3", "sac", "droq", "crossq", "drq_v2", "curl", "mini_dreamer", "td_mpc2"):
        return Path(f"checkpoints/online_rl/{algo}_best.pt")
    if algo in ("dagger", "dt", "iql", "cql", "diffusion"):
        return Path(f"checkpoints/offline_rl/{algo}_best.pt")
    return None


class LabAgent:
    """Enveloppe uniforme `reset()` / `act(obs) -> np.ndarray(2,)` pour tous les algos du labo."""

    def __init__(
        self,
        algo: str,
        state_dim: int = 11,
        checkpoint_path: str | Path | None = None,
        speed_scale: float = 1.0,
        device: str | None = None,
    ) -> None:
        self.algo = algo
        self.state_dim = int(state_dim)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else _default_checkpoint_path(algo)
        self.speed_scale = float(speed_scale)

        self.backend: Any = None
        self.discretizer = ActionDiscretizer()
        self._stanley_helper = StanleyController(
            StanleyParams(
                aggressive=True,
                v_max_target=31.0 * self.speed_scale,
                a_lat_comfort=10.2 * self.speed_scale,
            )
        )
        self._frame_stack: Deque[np.ndarray] = deque(maxlen=4)
        self._dt_states: Deque[np.ndarray] = deque(maxlen=20)
        self._dt_actions: Deque[np.ndarray] = deque(maxlen=20)
        self._dt_rtgs: Deque[float] = deque(maxlen=20)
        self._dt_timesteps: Deque[int] = deque(maxlen=20)
        self._step_idx: int = 0
        self._sb3_uses_image: bool = False

        self._build_backend()

    def _build_backend(self) -> None:
        algo = self.algo
        ckpt = self.checkpoint_path
        has_ckpt = ckpt is not None and ckpt.exists()

        # 1. Baselines classiques Stanley
        if algo in ("stanley", "stanley_aggressive"):
            self.backend = StanleyController(
                StanleyParams(
                    aggressive=True,
                    v_max_target=32.0 * self.speed_scale,
                    a_lat_comfort=10.5 * self.speed_scale,
                )
            )
            return
        if algo == "stanley_standard":
            self.backend = StanleyController(mode="standard")
            return

        # 2. Perception Vision + Stanley
        if algo.startswith("vision:"):
            model_name = algo.split(":", 1)[1]
            if model_name == "state_estimator":
                from src.vision.state_estimator import StateEstimatorCNN

                model: Any = StateEstimatorCNN(output_dim=3).to(self.device)
                if has_ckpt:
                    model.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=True))
            else:
                from src.vision.train_vision import build_vision_model

                model = build_vision_model(model_name).to(self.device)  # type: ignore[arg-type]
                if has_ckpt:
                    model.load(ckpt, device=self.device)
            model.eval()
            self.backend = model
            return

        # 3. Online RL Discret (Rainbow-Lite & variantes)
        if algo in ("dqn", "double_dqn", "dueling_dqn", "rainbow_lite"):
            agent = RainbowLiteAgent(
                state_dim=self.state_dim,
                num_actions=self.discretizer.num_actions,
                double_dqn=(algo != "dqn"),
                dueling=(algo in ("dueling_dqn", "rainbow_lite")),
                use_per=(algo == "rainbow_lite"),
                device=self.device,
            )
            if has_ckpt:
                agent.load(ckpt)
            self.backend = agent
            return

        # 4. Online RL Continu, Visuel & Model-Based
        if algo in ("ppo", "td3", "sac", "droq", "crossq", "drq_v2", "curl", "mini_dreamer", "td_mpc2"):
            from src.rl.online.train_online import build_online_agent

            agent = build_online_agent(
                algo=algo,  # type: ignore[arg-type]
                state_dim=self.state_dim,
                num_discrete_actions=self.discretizer.num_actions,
                device=self.device,
            )
            if has_ckpt and hasattr(agent, "load"):
                agent.load(ckpt)
            self.backend = agent
            return

        # 5. Offline RL & Imitation
        if algo == "dagger":
            from src.rl.offline.dagger import DAggerTrainer

            trainer = DAggerTrainer(
                state_dim=self.state_dim,
                expert_controller=self._stanley_helper,
                device=self.device,
            )
            if has_ckpt:
                payload = torch.load(ckpt, map_location=self.device, weights_only=False)
                trainer.policy.load_state_dict(payload["policy"])
            self.backend = trainer
            return

        if algo == "dt":
            from src.rl.offline.decision_transformer import DecisionTransformer

            dt = DecisionTransformer(state_dim=self.state_dim).to(self.device)
            if has_ckpt:
                dt.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=False))
            dt.eval()
            self.backend = dt
            return

        if algo in ("iql", "cql"):
            from src.rl.offline.iql_cql import CQLAgent, IQLAgent

            agent = (
                IQLAgent(state_dim=self.state_dim, device=self.device)
                if algo == "iql"
                else CQLAgent(state_dim=self.state_dim, device=self.device)
            )
            if has_ckpt:
                payload = torch.load(ckpt, map_location=self.device, weights_only=False)
                agent.actor.load_state_dict(payload["actor"])
                agent.critic.load_state_dict(payload["critic"])
            self.backend = agent
            return

        if algo == "diffusion":
            from src.rl.offline.diffusion_policy import DiffusionPolicyAgent

            agent = DiffusionPolicyAgent(state_dim=self.state_dim, device=self.device)
            if has_ckpt:
                agent.noise_pred_net.load_state_dict(
                    torch.load(ckpt, map_location=self.device, weights_only=False)
                )
            self.backend = agent
            return

        # 6. Contrôle Optimal & Sécurité CBF
        if algo == "lqr":
            from src.control.optimal_control import LQRController

            self.backend = LQRController()
            return
        if algo == "ltv_mpc":
            from src.control.optimal_control import LTVMPCController

            self.backend = LTVMPCController()
            return
        if algo == "residual_cbf":
            from src.control.residual_cbf import ControlBarrierFunctionFilter, ResidualCBFController

            self.backend = ResidualCBFController(
                base_controller=self._stanley_helper,
                cbf_filter=ControlBarrierFunctionFilter(),
            )
            return

        # 7. Stable-Baselines3 (.zip)
        if algo in ("rl", "sb3_rl"):
            if has_ckpt:
                from stable_baselines3 import PPO, SAC

                try:
                    self.backend = PPO.load(str(ckpt))
                except Exception:
                    self.backend = SAC.load(str(ckpt))
                self._sb3_uses_image = len(self.backend.observation_space.shape) == 3
            else:
                print(f"[AgentFactory] Checkpoint SB3 introuvable ({ckpt}), fallback sur Stanley Aggressive.")
                self.backend = self._stanley_helper
            return

        raise ValueError(f"Algorithme inconnu dans LabAgent : '{algo}'. Choix : {ALL_LAB_ALGOS}")

    def reset(self) -> None:
        """Réinitialise les états internes (buffers temporels, intégrateur PI, compteur)."""
        self._step_idx = 0
        self._frame_stack.clear()
        self._dt_states.clear()
        self._dt_actions.clear()
        self._dt_rtgs.clear()
        self._dt_timesteps.clear()
        self._stanley_helper.reset()
        if hasattr(self.backend, "reset"):
            self.backend.reset()

    def _fit_state_dim(self, state_vec: np.ndarray, expected_dim: int) -> np.ndarray:
        if state_vec.shape[0] > expected_dim:
            return state_vec[:expected_dim]
        if state_vec.shape[0] < expected_dim:
            return np.pad(state_vec, (0, expected_dim - state_vec.shape[0]))
        return state_vec

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Calcule l'action continue `[steer, throttle_brake]` dans `[-1, 1]^2`."""
        self._step_idx += 1
        algo = self.algo
        state_vec = np.asarray(obs["state"], dtype=np.float32)

        # 1. Stanley
        if algo in ("stanley", "stanley_aggressive", "stanley_standard"):
            action, _ = self.backend.predict(obs)
            return np.asarray(action, dtype=np.float32).flatten()

        # 2. Vision + Stanley
        if algo.startswith("vision:"):
            img = obs["image"]
            model_name = algo.split(":", 1)[1]
            if model_name == "spatio_temporal":
                chw = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
                while len(self._frame_stack) < 4:
                    self._frame_stack.append(chw)
                self._frame_stack.append(chw)
                seq = torch.from_numpy(np.stack(list(self._frame_stack), axis=0)).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    pred = self.backend(seq).cpu().numpy()[0]
                est_state = state_vec.copy()
                est_state[: len(pred)] = pred
            else:
                chw = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
                inp = torch.from_numpy(chw).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    pred = self.backend(inp).cpu().numpy()[0]
                est_state = state_vec.copy()
                est_state[2:5] = pred[:3]
                est_state[5] = pred[2]
                est_state[6] = pred[2]
            action, _ = self._stanley_helper.predict(est_state)
            return np.asarray(action, dtype=np.float32).flatten()

        # 3. Online RL Discret (Rainbow-Lite)
        if algo in ("dqn", "double_dqn", "dueling_dqn", "rainbow_lite"):
            s_in = self._fit_state_dim(state_vec, self.backend.state_dim)
            act_idx = self.backend.select_action(s_in, epsilon=0.0)
            return self.discretizer.index_to_action(act_idx)

        # 4. Online RL Visuel (DrQ-v2 / CURL)
        if algo in ("drq_v2", "curl"):
            chw = np.transpose(obs["image"], (2, 0, 1))
            while len(self._frame_stack) < 3:
                self._frame_stack.append(chw)
            self._frame_stack.append(chw)
            stacked = np.concatenate(list(self._frame_stack)[-3:], axis=0)
            if algo == "drq_v2":
                return np.asarray(self.backend.select_action(stacked, step=self._step_idx, eval_mode=True), dtype=np.float32).flatten()
            return np.asarray(self.backend.select_action(stacked, deterministic=True), dtype=np.float32).flatten()

        # 5. Online RL Continu & Model-Based
        if algo in ("ppo", "td3", "sac", "droq", "crossq", "mini_dreamer", "td_mpc2"):
            s_in = self._fit_state_dim(state_vec, getattr(self.backend, "state_dim", state_vec.shape[0]))
            if algo == "td3":
                act = self.backend.select_action(s_in, exploration_noise=0.0)
            elif algo == "td_mpc2":
                act = self.backend.select_action(s_in, eval_mode=True)
            else:
                out = self.backend.select_action(s_in, deterministic=True)
                act = out[0] if isinstance(out, tuple) else out
            return np.asarray(act, dtype=np.float32).flatten()

        # 6. Offline RL & Imitation
        if algo in ("dagger", "iql", "cql", "diffusion"):
            s_in = self._fit_state_dim(state_vec, self.backend.state_dim)
            return np.asarray(self.backend.select_action(s_in), dtype=np.float32).flatten()

        if algo == "dt":
            s_in = self._fit_state_dim(state_vec, self.backend.state_dim)
            self._dt_states.append(s_in)
            if len(self._dt_actions) < len(self._dt_states):
                self._dt_actions.append(np.zeros(2, dtype=np.float32))
            self._dt_rtgs.append(3.0)  # RTG cible élevé normalisé
            self._dt_timesteps.append(self._step_idx - 1)
            act = self.backend.get_action(
                np.stack(list(self._dt_states), axis=0),
                np.stack(list(self._dt_actions), axis=0),
                np.array(list(self._dt_rtgs), dtype=np.float32)[:, None],
                np.array(list(self._dt_timesteps), dtype=np.int64),
            )
            act_arr = np.asarray(act, dtype=np.float32).flatten()
            self._dt_actions[-1] = act_arr
            return act_arr

        # 7. Contrôle Optimal & Sécurité CBF
        if algo in ("lqr", "ltv_mpc", "residual_cbf"):
            action, _ = self.backend.predict(obs, deterministic=True)
            return np.asarray(action, dtype=np.float32).flatten()

        # 8. Stable-Baselines3
        if algo in ("rl", "sb3_rl"):
            if hasattr(self.backend, "observation_space"):
                if self._sb3_uses_image:
                    chw = np.transpose(obs["image"], (2, 0, 1))
                    while len(self._frame_stack) < 3:
                        self._frame_stack.append(chw)
                    self._frame_stack.append(chw)
                    stacked = np.concatenate(list(self._frame_stack)[-3:], axis=0)
                    action, _ = self.backend.predict(stacked, deterministic=True)
                else:
                    s_in = self._fit_state_dim(state_vec, self.backend.observation_space.shape[0])
                    action, _ = self.backend.predict(s_in, deterministic=True)
                return np.asarray(action, dtype=np.float32).flatten()
            action, _ = self.backend.predict(obs)
            return np.asarray(action, dtype=np.float32).flatten()

        raise ValueError(f"Algorithme non géré : {algo}")
