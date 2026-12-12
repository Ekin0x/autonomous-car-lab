"""Fabrique universelle d'agents & Couplage Modulaire Vision -> RL / Contrôle (`src/agent_factory.py`).

Permet d'assembler librement **n'importe quel modèle de Vision** avec **n'importe quel algorithme
de Pilotage (RL ou Contrôle)** sous une interface commune `LabAgent` :

    Image (64x64) ──► [Vision Model] ──► État estimé ──► [Pilot RL / Control] ──► Action [-1, 1]^2

Modes supportés :
- **Oracle** (`vision_algo="none"`) : le pilote utilise l'état exact `obs["state"]` du simulateur.
- **Modulaire Vision → Pilote** (`vision_algo="resnet_coordconv" | "tiny_vit" | ...`) :
  la caméra `64x64` est traitée par le réseau de vision qui estime `[lat_err, head_err, curv_1]`
  (ou 5D pour `spatio_temporal`) puis transmet cet état estimé au pilote (`rainbow_lite`, `sac`,
  `stanley_aggressive`, `lqr`, `iql`, etc.).
- **End-to-End Visuel** (`pilot_algo="drq_v2" | "curl"`) : le pilote traite directement les pixels
  via son propre encodeur CNN interne.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
import torch

from src.controllers.stanley import StanleyController, StanleyParams
from src.rl.online.rainbow_from_scratch import ActionDiscretizer, RainbowLiteAgent

VISION_CHOICES: List[str] = [
    "none",
    "resnet_coordconv",
    "tiny_vit",
    "mobilenet_v3",
    "spatio_temporal",
    "state_estimator",
]

PILOT_CHOICES: List[str] = [
    # Contrôle classique
    "stanley_aggressive",
    "stanley_standard",
    # Online RL Discret (From Scratch)
    "rainbow_lite",
    "dqn",
    "double_dqn",
    "dueling_dqn",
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

# Rétrocompatibilité avec les anciens noms plats (ex: "vision:tiny_vit")
ALL_LAB_ALGOS: List[str] = PILOT_CHOICES + [f"vision:{v}" for v in VISION_CHOICES if v != "none"]


def parse_agent_spec(spec: str) -> Tuple[str, str]:
    """Décompose une chaîne `'vision+pilot'` ou `'vision:model'` ou `'pilot'` en `(vision_algo, pilot_algo)`."""
    s = spec.strip()
    if "+" in s:
        vis, pil = s.split("+", 1)
        vis = vis.strip()
        if vis.startswith("none"):
            vis = "none"
        return vis, pil.strip()
    if s.startswith("vision:"):
        return s.split(":", 1)[1].strip(), "stanley_aggressive"
    if s == "stanley":
        return "none", "stanley_aggressive"
    if s == "rl":
        return "none", "sb3_rl"
    return "none", s


def find_default_checkpoint(
    algo_name: str,
    kind: str = "auto",
    save_root: str | Path = "checkpoints",
) -> Path | None:
    """Recherche le fichier `_best.pt` (ou `_last.pt`) pour un modèle dans `save_root` et `checkpoints/`."""
    roots = [Path(save_root)]
    if Path("checkpoints").resolve() != Path(save_root).resolve():
        roots.append(Path("checkpoints"))

    if kind == "vision":
        subdirs = ["vision", ""]
    elif kind == "pilot":
        subdirs = ["online_rl", "offline_rl", "rl", ""]
    else:
        subdirs = ["vision", "online_rl", "offline_rl", "rl", ""]

    candidates: List[str] = [f"{algo_name}_best.pt", f"{algo_name}_last.pt", f"{algo_name}.pt", f"{algo_name}.zip"]
    for root in roots:
        for sub in subdirs:
            folder = root / sub if sub else root
            for fname in candidates:
                p = folder / fname
                if p.exists():
                    return p
    return None


def list_available_checkpoints(save_root: str | Path = "checkpoints") -> Dict[str, List[str]]:
    """Inventorie tous les checkpoints `.pt` / `.zip` présents dans `save_root`."""
    root = Path(save_root)
    summary: Dict[str, List[str]] = {"vision": [], "online_rl": [], "offline_rl": [], "other": []}
    if not root.exists():
        return summary
    for p in sorted(root.rglob("*")):
        if p.suffix not in (".pt", ".zip"):
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        if rel.startswith("vision/"):
            summary["vision"].append(rel)
        elif rel.startswith("online_rl/"):
            summary["online_rl"].append(rel)
        elif rel.startswith("offline_rl/"):
            summary["offline_rl"].append(rel)
        else:
            summary["other"].append(rel)
    return summary


def load_vision_model(
    vision_algo: str,
    checkpoint_path: str | Path | None = None,
    save_root: str | Path = "checkpoints",
    device: str | None = None,
) -> Tuple[Any, bool]:
    """Charge un modèle de Vision PyTorch et indique `(model, is_temporal)`."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vis = vision_algo.strip()
    if vis.startswith("none") or vis == "":
        return None, False

    ckpt = Path(checkpoint_path) if checkpoint_path else find_default_checkpoint(vis, kind="vision", save_root=save_root)
    has_ckpt = ckpt is not None and ckpt.exists()

    if vis == "state_estimator":
        from src.vision.state_estimator import StateEstimatorCNN

        model: Any = StateEstimatorCNN(output_dim=3).to(dev)
        if has_ckpt:
            model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=True))
    else:
        from src.vision.train_vision import build_vision_model

        model = build_vision_model(vis).to(dev)  # type: ignore[arg-type]
        if has_ckpt:
            model.load(ckpt, device=dev)

    if not has_ckpt:
        print(f"[AgentFactory] ⚠️ Aucun checkpoint trouvé pour Vision '{vis}' — poids non entraînés utilisés.")
    else:
        print(f"[AgentFactory] ✅ Vision '{vis}' chargée depuis : {ckpt}")

    model.eval()
    return model, (vis == "spatio_temporal")


class LabAgent:
    """Enveloppe universelle `(vision_algo -> pilot_algo)` avec interface `reset()` et `act(obs)`."""

    def __init__(
        self,
        algo: str = "stanley_aggressive",
        vision_algo: str | None = None,
        state_dim: int = 11,
        checkpoint_path: str | Path | None = None,
        vision_checkpoint_path: str | Path | None = None,
        save_root: str | Path = "checkpoints",
        speed_scale: float = 1.0,
        device: str | None = None,
        vision_model_instance: Any = None,
        pilot_backend_instance: Any = None,
    ) -> None:
        parsed_vis, parsed_pilot = parse_agent_spec(algo)
        self.vision_algo = (vision_algo or parsed_vis or "none").strip()
        if self.vision_algo.startswith("none"):
            self.vision_algo = "none"
        self.pilot_algo = parsed_pilot
        self.algo = f"{self.vision_algo}+{self.pilot_algo}" if self.vision_algo != "none" else self.pilot_algo

        self.state_dim = int(state_dim)
        self.save_root = Path(save_root)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.speed_scale = float(speed_scale)

        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path
            else find_default_checkpoint(self.pilot_algo, kind="pilot", save_root=self.save_root)
        )
        self.vision_checkpoint_path = (
            Path(vision_checkpoint_path)
            if vision_checkpoint_path
            else (
                find_default_checkpoint(self.vision_algo, kind="vision", save_root=self.save_root)
                if self.vision_algo != "none"
                else None
            )
        )

        self.vision_model: Any = vision_model_instance
        self.vision_is_temporal: bool = self.vision_algo == "spatio_temporal"
        self.backend: Any = pilot_backend_instance
        self.discretizer = ActionDiscretizer()
        self._stanley_helper = StanleyController(
            StanleyParams(
                aggressive=True,
                v_max_target=42.0 * self.speed_scale,
                a_lat_comfort=13.8 * self.speed_scale,
            )
        )

        self._vis_seq_stack: Deque[np.ndarray] = deque(maxlen=4)
        self._rl_frame_stack: Deque[np.ndarray] = deque(maxlen=3)
        self._dt_states: Deque[np.ndarray] = deque(maxlen=20)
        self._dt_actions: Deque[np.ndarray] = deque(maxlen=20)
        self._dt_rtgs: Deque[float] = deque(maxlen=20)
        self._dt_timesteps: Deque[int] = deque(maxlen=20)
        self._step_idx: int = 0
        self._sb3_uses_image: bool = False

        if self.vision_model is None and self.vision_algo != "none":
            self.vision_model, self.vision_is_temporal = load_vision_model(
                self.vision_algo,
                checkpoint_path=self.vision_checkpoint_path,
                save_root=self.save_root,
                device=self.device,
            )

        if self.backend is None:
            self._build_pilot_backend()

    @property
    def display_name(self) -> str:
        """Nom lisible pour les tableaux de bord et la vidéo 1v1."""
        if self.vision_algo != "none":
            return f"{self.vision_algo}->{self.pilot_algo}"
        return self.pilot_algo

    def _build_pilot_backend(self) -> None:
        pilot = self.pilot_algo
        ckpt = self.checkpoint_path
        has_ckpt = ckpt is not None and ckpt.exists()

        if pilot in ("stanley", "stanley_aggressive"):
            self.backend = StanleyController(
                StanleyParams(
                    aggressive=True,
                    v_max_target=42.0 * self.speed_scale,
                    a_lat_comfort=13.8 * self.speed_scale,
                )
            )
            return
        if pilot == "stanley_standard":
            self.backend = StanleyController(mode="standard")
            return

        if pilot in ("dqn", "double_dqn", "dueling_dqn", "rainbow_lite"):
            inferred_state_dim = self.state_dim
            if has_ckpt and ckpt is not None:
                raw_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
                cfg = raw_ckpt.get("config", {}) if isinstance(raw_ckpt, dict) else {}
                if "state_dim" in cfg:
                    inferred_state_dim = int(cfg["state_dim"])
                else:
                    q_sd = raw_ckpt.get("q_net", raw_ckpt) if isinstance(raw_ckpt, dict) else {}
                    for w in q_sd.values():
                        if isinstance(w, torch.Tensor) and w.ndim == 2:
                            inferred_state_dim = int(w.shape[1])
                            break

            agent = RainbowLiteAgent(
                state_dim=inferred_state_dim,
                num_actions=self.discretizer.num_actions,
                double_dqn=(pilot != "dqn"),
                dueling=(pilot in ("dueling_dqn", "rainbow_lite")),
                use_per=(pilot == "rainbow_lite"),
                device=self.device,
            )
            if has_ckpt and ckpt is not None:
                agent.load(ckpt)
                print(f"[AgentFactory] ✅ Pilote '{pilot}' chargé depuis : {ckpt} (state_dim={inferred_state_dim})")
            else:
                print(f"[AgentFactory] ⚠️ Aucun checkpoint trouvé pour '{pilot}' — poids initialisés aléatoirement.")
            self.backend = agent
            return

        if pilot in ("ppo", "td3", "sac", "droq", "crossq", "drq_v2", "curl", "mini_dreamer", "td_mpc2"):
            from src.rl.online.train_online import build_online_agent

            inferred_dim = self.state_dim
            if has_ckpt and ckpt is not None:
                try:
                    raw_ckpt = torch.load(ckpt, map_location="cpu", weights_only=False)
                    if isinstance(raw_ckpt, dict) and "state_dim" in raw_ckpt:
                        inferred_dim = int(raw_ckpt["state_dim"])
                except Exception:
                    pass

            agent = build_online_agent(
                algo=pilot,  # type: ignore[arg-type]
                state_dim=inferred_dim,
                num_discrete_actions=self.discretizer.num_actions,
                device=self.device,
            )
            if has_ckpt and ckpt is not None and hasattr(agent, "load"):
                agent.load(ckpt)
                print(f"[AgentFactory] ✅ Pilote '{pilot}' chargé depuis : {ckpt} (state_dim={inferred_dim})")
            self.backend = agent
            return

        if pilot == "dagger":
            from src.rl.offline.dagger import DAggerTrainer

            trainer = DAggerTrainer(
                state_dim=self.state_dim,
                expert_controller=self._stanley_helper,
                device=self.device,
            )
            if has_ckpt and ckpt is not None:
                payload = torch.load(ckpt, map_location=self.device, weights_only=False)
                trainer.policy.load_state_dict(payload["policy"])
            self.backend = trainer
            return

        if pilot == "dt":
            from src.rl.offline.decision_transformer import DecisionTransformer

            dt = DecisionTransformer(state_dim=self.state_dim).to(self.device)
            if has_ckpt and ckpt is not None:
                dt.load_state_dict(torch.load(ckpt, map_location=self.device, weights_only=False))
            dt.eval()
            self.backend = dt
            return

        if pilot in ("iql", "cql"):
            from src.rl.offline.iql_cql import CQLAgent, IQLAgent

            agent = (
                IQLAgent(state_dim=self.state_dim, device=self.device)
                if pilot == "iql"
                else CQLAgent(state_dim=self.state_dim, device=self.device)
            )
            if has_ckpt and ckpt is not None:
                payload = torch.load(ckpt, map_location=self.device, weights_only=False)
                agent.actor.load_state_dict(payload["actor"])
                agent.critic.load_state_dict(payload["critic"])
            self.backend = agent
            return

        if pilot == "diffusion":
            from src.rl.offline.diffusion_policy import DiffusionPolicyAgent

            agent = DiffusionPolicyAgent(state_dim=self.state_dim, device=self.device)
            if has_ckpt and ckpt is not None:
                agent.noise_pred_net.load_state_dict(
                    torch.load(ckpt, map_location=self.device, weights_only=False)
                )
            self.backend = agent
            return

        if pilot == "lqr":
            from src.control.optimal_control import LQRController

            self.backend = LQRController()
            return
        if pilot == "ltv_mpc":
            from src.control.optimal_control import LTVMPCController

            self.backend = LTVMPCController()
            return
        if pilot == "residual_cbf":
            from src.control.residual_cbf import ControlBarrierFunctionFilter, ResidualCBFController

            self.backend = ResidualCBFController(
                base_controller=self._stanley_helper,
                cbf_filter=ControlBarrierFunctionFilter(),
            )
            return

        if pilot in ("rl", "sb3_rl"):
            if has_ckpt and ckpt is not None:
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

        raise ValueError(f"Pilote inconnu dans LabAgent : '{pilot}'. Choix : {PILOT_CHOICES}")

    def reset(self) -> None:
        self._step_idx = 0
        self._vis_seq_stack.clear()
        self._rl_frame_stack.clear()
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

    def _apply_vision_perception(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Si un modèle de Vision est branché, remplace les états géométriques par ses prédictions."""
        if self.vision_model is None:
            return obs

        img = obs["image"]
        chw = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0

        was_training = self.vision_model.training
        self.vision_model.eval()
        with torch.no_grad():
            if self.vision_is_temporal:
                while len(self._vis_seq_stack) < 4:
                    self._vis_seq_stack.append(chw)
                self._vis_seq_stack.append(chw)
                inp = torch.from_numpy(np.stack(list(self._vis_seq_stack), axis=0)).unsqueeze(0).to(self.device)
            else:
                inp = torch.from_numpy(chw).unsqueeze(0).to(self.device)
            pred = self.vision_model(inp)
            if isinstance(pred, tuple):
                pred = pred[0]
            pred_np = pred.detach().cpu().numpy()[0]
        if was_training:
            self.vision_model.train()

        est_state = np.asarray(obs["state"], dtype=np.float32).copy()
        if self.vision_is_temporal and pred_np.shape[0] >= 5:
            est_state[:5] = pred_np[:5]
            est_state[5] = pred_np[4]
            est_state[6] = pred_np[4]
        else:
            est_state[2:5] = pred_np[:3]
            est_state[5] = pred_np[2]
            est_state[6] = pred_np[2]

        out = dict(obs)
        out["state"] = est_state
        return out

    def act(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Exécute la chaîne `[Vision optionnelle] -> [Pilote]` et retourne `[steer, throttle_brake]`."""
        self._step_idx += 1
        eff_obs = self._apply_vision_perception(obs)
        pilot = self.pilot_algo
        state_vec = np.asarray(eff_obs["state"], dtype=np.float32)

        if pilot in ("stanley", "stanley_aggressive", "stanley_standard"):
            action, _ = self.backend.predict(eff_obs)
            return np.asarray(action, dtype=np.float32).flatten()

        if pilot in ("dqn", "double_dqn", "dueling_dqn", "rainbow_lite"):
            s_in = self._fit_state_dim(state_vec, self.backend.state_dim)
            act_idx = self.backend.select_action(s_in, epsilon=0.0)
            return self.discretizer.index_to_action(act_idx)

        if pilot in ("drq_v2", "curl"):
            chw = np.transpose(eff_obs["image"], (2, 0, 1))
            while len(self._rl_frame_stack) < 3:
                self._rl_frame_stack.append(chw)
            self._rl_frame_stack.append(chw)
            stacked = np.concatenate(list(self._rl_frame_stack), axis=0)
            if pilot == "drq_v2":
                return np.asarray(self.backend.select_action(stacked, step=self._step_idx, eval_mode=True), dtype=np.float32).flatten()
            return np.asarray(self.backend.select_action(stacked, deterministic=True), dtype=np.float32).flatten()

        if pilot in ("ppo", "td3", "sac", "droq", "crossq", "mini_dreamer", "td_mpc2"):
            s_in = self._fit_state_dim(state_vec, getattr(self.backend, "state_dim", state_vec.shape[0]))
            if pilot == "td3":
                act = self.backend.select_action(s_in, exploration_noise=0.0)
            elif pilot == "td_mpc2":
                act = self.backend.select_action(s_in, eval_mode=True)
            else:
                out = self.backend.select_action(s_in, deterministic=True)
                act = out[0] if isinstance(out, tuple) else out
            return np.asarray(act, dtype=np.float32).flatten()

        if pilot in ("dagger", "iql", "cql", "diffusion"):
            s_in = self._fit_state_dim(state_vec, self.backend.state_dim)
            return np.asarray(self.backend.select_action(s_in), dtype=np.float32).flatten()

        if pilot == "dt":
            s_in = self._fit_state_dim(state_vec, self.backend.state_dim)
            self._dt_states.append(s_in)
            if len(self._dt_actions) < len(self._dt_states):
                self._dt_actions.append(np.zeros(2, dtype=np.float32))
            self._dt_rtgs.append(3.0)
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

        if pilot in ("lqr", "ltv_mpc", "residual_cbf"):
            action, _ = self.backend.predict(eff_obs, deterministic=True)
            return np.asarray(action, dtype=np.float32).flatten()

        if pilot in ("rl", "sb3_rl"):
            if hasattr(self.backend, "observation_space"):
                if self._sb3_uses_image:
                    chw = np.transpose(eff_obs["image"], (2, 0, 1))
                    while len(self._rl_frame_stack) < 3:
                        self._rl_frame_stack.append(chw)
                    self._rl_frame_stack.append(chw)
                    stacked = np.concatenate(list(self._rl_frame_stack), axis=0)
                    action, _ = self.backend.predict(stacked, deterministic=True)
                else:
                    s_in = self._fit_state_dim(state_vec, self.backend.observation_space.shape[0])
                    action, _ = self.backend.predict(s_in, deterministic=True)
                return np.asarray(action, dtype=np.float32).flatten()
            action, _ = self.backend.predict(eff_obs)
            return np.asarray(action, dtype=np.float32).flatten()

        raise ValueError(f"Pilote non géré : {pilot}")
