"""Arène de Course 1v1 (`race_arena.py`) — Duel en temps réel Humain / Stanley / RL.

Permet d'affronter ou de faire s'affronter deux agents au choix (`--p1` et `--p2`) parmi :
- `stanley`          : Contrôleur Stanley "Aggressive" (freinage tardif, relance & dépassement)
- `stanley_standard` : Contrôleur Stanley classique plus conservateur
- `rl`               : Modèle Stable-Baselines3 `.zip` (PPO ou SAC, mode `state` ou `image`)
- `human`            : Pilote humain au clavier (Flèches ou WASD / ZQSD)

Affichage temps réel :
- Vue globale du circuit (avec traces de gomme de drift, trajectoires et étiquettes EGO / RIVAL)
- Double caméra embarquée `64x64` côte à côte (Vue Voiture 1 Rouge vs Vue Voiture 2 Bleue/Or)
- Classement en direct (`P1` / `P2`), écart en mètres et en secondes, numéro du tour (`Lap`),
  indicateur de `DRIFT!` et bouton interactif `[R] Nouveau Circuit` / `[D] Difficulté`.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
from typing import Any, Deque, Dict, Literal

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.controllers.stanley import StanleyController, StanleyParams
from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty

AgentType = Literal["stanley", "stanley_standard", "rl", "human"]


class ArenaDriver:
    """Encapsule un pilote (Stanley, RL `.zip` ou Humain) pour l'arène 1v1."""

    def __init__(
        self,
        agent_type: AgentType,
        name: str,
        model_path: str | None = None,
        speed_scale: float = 1.0,
    ) -> None:
        self.agent_type: AgentType = agent_type
        self.name = name
        self.model_path = model_path
        self.rl_model: Any = None
        self.rl_uses_image: bool = False
        self._frame_stack: Deque[np.ndarray] = deque(maxlen=3)
        self._manual_steer: float = 0.0

        if agent_type == "stanley":
            self.controller = StanleyController(
                StanleyParams(
                    aggressive=True,
                    v_max_target=32.0 * speed_scale,
                    a_lat_comfort=10.5 * speed_scale,
                )
            )
        elif agent_type == "stanley_standard":
            self.controller = StanleyController(mode="standard")
        elif agent_type == "rl":
            self.controller = StanleyController(mode="aggressive")
            self._load_sb3_model(model_path)
        else:
            self.controller = StanleyController(mode="aggressive")

    def _load_sb3_model(self, model_path: str | None) -> None:
        if not model_path or not Path(model_path).exists():
            print(
                f"[Arena] Aucun fichier RL trouvé à '{model_path}' pour {self.name}. "
                f"Fallback sur la politique Stanley Aggressive."
            )
            return

        from stable_baselines3 import PPO, SAC

        try:
            self.rl_model = PPO.load(model_path)
        except Exception:
            self.rl_model = SAC.load(model_path)

        obs_shape = self.rl_model.observation_space.shape
        self.rl_uses_image = len(obs_shape) == 3
        print(f"[Arena] Modèle RL chargé pour {self.name} ({model_path}, obs_shape={obs_shape})")

    def reset(self) -> None:
        self.controller.reset()
        self._frame_stack.clear()
        self._manual_steer = 0.0

    def act(
        self,
        obs: Dict[str, np.ndarray],
        manual_controls: tuple[bool, bool, bool, bool] = (False, False, False, False),
    ) -> np.ndarray:
        """Retourne l'action `[steer, throttle_brake]` dans `[-1, 1]^2`."""
        if self.agent_type == "human":
            left, right, up, down = manual_controls
            target_steer = (1.0 if left else 0.0) - (1.0 if right else 0.0)
            self._manual_steer = 0.60 * self._manual_steer + 0.40 * target_steer
            throttle = (0.95 if up else 0.0) - (0.95 if down else 0.0)
            return np.array([self._manual_steer, throttle], dtype=np.float32)

        if self.agent_type == "rl" and self.rl_model is not None:
            if self.rl_uses_image:
                chw = np.transpose(obs["image"], (2, 0, 1))
                while len(self._frame_stack) < 3:
                    self._frame_stack.append(chw)
                self._frame_stack.append(chw)
                stacked = np.concatenate(list(self._frame_stack), axis=0)
                action, _ = self.rl_model.predict(stacked, deterministic=True)
            else:
                expected_dim = self.rl_model.observation_space.shape[0]
                state_vec = obs["state"]
                if state_vec.shape[0] > expected_dim:
                    state_vec = state_vec[:expected_dim]
                elif state_vec.shape[0] < expected_dim:
                    state_vec = np.pad(state_vec, (0, expected_dim - state_vec.shape[0]))
                action, _ = self.rl_model.predict(state_vec, deterministic=True)
            return np.asarray(action, dtype=np.float32).flatten()

        action, _ = self.controller.predict(obs)
        return action


def compose_arena_dashboard(
    env: AutonomousCarEnv,
    p1_driver: ArenaDriver,
    p2_driver: ArenaDriver,
    total_laps: int = 3,
    height: int = 620,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Assemble le HUD de course 1v1 (Vue Globale + 2 Caméras 64x64 + Classement P1/P2 + Boutons)."""
    global_view = env.render_global_view(target_height=height)
    gh, gw, _ = global_view.shape

    panel_w = 390
    panel = np.full((gh, panel_w, 3), 20, dtype=np.uint8)

    # 1. Bandeau de titre & difficulté
    cv2.rectangle(panel, (0, 0), (panel_w, 42), (34, 38, 48), -1)
    cv2.putText(
        panel,
        f"1v1 RACE ARENA  |  TRACK: {env.difficulty.upper()}",
        (16, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (245, 245, 250),
        1,
        cv2.LINE_AA,
    )

    # 2. Double Caméra Embarquée 64x64 côte à côte (164x164 chacune)
    cam_sz = 164
    y_cam = 70
    x_cam1 = 18
    x_cam2 = panel_w - 18 - cam_sz

    cam1_up = cv2.resize(env.last_ego_image, (cam_sz, cam_sz), interpolation=cv2.INTER_NEAREST)
    cam2_up = cv2.resize(env.last_opp_image, (cam_sz, cam_sz), interpolation=cv2.INTER_NEAREST)

    panel[y_cam : y_cam + cam_sz, x_cam1 : x_cam1 + cam_sz] = cam1_up
    panel[y_cam : y_cam + cam_sz, x_cam2 : x_cam2 + cam_sz] = cam2_up

    cv2.rectangle(panel, (x_cam1 - 2, y_cam - 2), (x_cam1 + cam_sz + 2, y_cam + cam_sz + 2), (235, 55, 55), 2)
    cv2.rectangle(panel, (x_cam2 - 2, y_cam - 2), (x_cam2 + cam_sz + 2, y_cam + cam_sz + 2), (45, 160, 255), 2)

    cv2.putText(
        panel,
        f"CAR 1 ({p1_driver.agent_type.upper()})",
        (x_cam1, y_cam - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 110, 110),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        f"CAR 2 ({p2_driver.agent_type.upper()})",
        (x_cam2, y_cam - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (100, 195, 255),
        1,
        cv2.LINE_AA,
    )

    # 3. Tableau de Classement En Direct (P1 / P2, Écart mètres & secondes, Tour)
    s1 = env.physics.state
    s2 = env.opponent_physics.state
    gap_m = env.ego_total_s - env.opp_total_s
    avg_speed = max(5.0, 0.5 * (s1.v + s2.v))
    gap_s = abs(gap_m) / avg_speed

    y_board = y_cam + cam_sz + 18
    cv2.rectangle(panel, (16, y_board), (panel_w - 16, y_board + 102), (30, 34, 42), -1)
    cv2.rectangle(panel, (16, y_board), (panel_w - 16, y_board + 102), (80, 90, 110), 1)

    if gap_m >= 0.0:
        p1_str = f"P1  CAR 1 (ROUGE)   | Lap {env.ego_laps + 1}/{total_laps}"
        p2_str = f"P2  CAR 2 (BLEU)    | -{abs(gap_m):5.1f}m (-{gap_s:4.2f}s)"
        p1_col, p2_col = (255, 105, 105), (120, 200, 255)
    else:
        p1_str = f"P1  CAR 2 (BLEU)    | Lap {env.opp_laps + 1}/{total_laps}"
        p2_str = f"P2  CAR 1 (ROUGE)   | -{abs(gap_m):5.1f}m (-{gap_s:4.2f}s)"
        p1_col, p2_col = (120, 200, 255), (255, 105, 105)

    cv2.putText(panel, "LIVE STANDINGS", (28, y_board + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 215, 70), 1, cv2.LINE_AA)
    cv2.putText(panel, p1_str, (28, y_board + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.47, p1_col, 1, cv2.LINE_AA)
    cv2.putText(panel, p2_str, (28, y_board + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.47, p2_col, 1, cv2.LINE_AA)

    # 4. Télémétrie comparée
    y_tel = y_board + 124
    tel_lines = [
        f"Car 1 Speed : {s1.v * 3.6:5.1f} km/h  {'[DRIFT!]' if s1.is_drifting else ''}",
        f"Car 2 Speed : {s2.v * 3.6:5.1f} km/h  {'[DRIFT!]' if s2.is_drifting else ''}",
        f"Distance C1 : {env.ego_total_s:6.1f} m   | C2: {env.opp_total_s:6.1f} m",
        f"Contact 1v1 : {'COLLISION ROUE-ROUE!' if env.last_collision else 'CLEAR'}",
    ]
    for line in tel_lines:
        col = (255, 175, 55) if ("DRIFT" in line or "COLLISION" in line) else (215, 222, 232)
        cv2.putText(panel, line, (20, y_tel), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        y_tel += 24

    # 5. Boutons cliquables : [R] Changer de Circuit & [TAB] Basculer Car 1 Humain/IA
    btn1_y1, btn1_y2 = gh - 102, gh - 62
    btn2_y1, btn2_y2 = gh - 52, gh - 12
    bx1, bx2 = 20, panel_w - 20

    cv2.rectangle(panel, (bx1, btn1_y1), (bx2, btn1_y2), (45, 130, 85), -1)
    cv2.rectangle(panel, (bx1, btn1_y1), (bx2, btn1_y2), (230, 235, 240), 1)
    cv2.putText(
        panel,
        "[R] NOUVEAU CIRCUIT  |  [D] DIFFICULTE",
        (bx1 + 18, btn1_y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.rectangle(panel, (bx1, btn2_y1), (bx2, btn2_y2), (195, 95, 35), -1)
    cv2.rectangle(panel, (bx1, btn2_y1), (bx2, btn2_y2), (230, 235, 240), 1)
    cv2.putText(
        panel,
        f"[TAB] CAR 1 : {p1_driver.agent_type.upper()} <-> HUMAN",
        (bx1 + 22, btn2_y1 + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    combined = np.hstack([global_view, panel])
    buttons = {
        "new_track": (gw + bx1, btn1_y1, gw + bx2, btn1_y2),
        "toggle_human": (gw + bx1, btn2_y1, gw + bx2, btn2_y2),
    }
    return combined, buttons


def run_race_arena(
    p1_type: AgentType = "stanley",
    p2_type: AgentType = "stanley_standard",
    p1_model: str | None = None,
    p2_model: str | None = None,
    difficulty: TrackDifficulty = "hard",
    laps: int = 3,
    seed: int = 42,
    headless_steps: int = 0,
    record_mp4: str | None = None,
) -> None:
    """Exécute le duel 1v1 en mode interactif Pygame ou en mode Headless / Vidéo MP4."""
    env = AutonomousCarEnv(
        render_mode="rgb_array",
        difficulty=difficulty,
        enable_opponent=True,
        opponent_speed_scale=0.92,
        max_episode_steps=4000,
        regenerate_track_on_reset=True,
        seed=seed,
    )

    p1_driver = ArenaDriver(p1_type, name="Car 1 (Rouge)", model_path=p1_model, speed_scale=1.0)
    p2_driver = ArenaDriver(p2_type, name="Car 2 (Bleu)", model_path=p2_model, speed_scale=0.90)

    ego_obs, _ = env.reset(seed=seed, options={"grid_start": True, "opponent_lead_m": 8.0})
    opp_obs = env.get_opponent_obs()
    p1_driver.reset()
    p2_driver.reset()

    writer = None
    if record_mp4:
        out_mp4 = Path(record_mp4)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        first_frame, _ = compose_arena_dashboard(env, p1_driver, p2_driver, total_laps=laps)
        fh, fw, _ = first_frame.shape
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (fw, fh))

    # Mode Headless (CI / Colab / Enregistrement vidéo sans fenêtre)
    if headless_steps > 0:
        overtakes = 0
        prev_leader = 1 if (env.ego_total_s >= env.opp_total_s) else 2
        for _ in range(headless_steps):
            a1 = p1_driver.act(ego_obs)
            a2 = p2_driver.act(opp_obs)
            ego_obs, opp_obs, _, _, term, trunc, _ = env.step_duel(a1, a2)

            cur_leader = 1 if (env.ego_total_s >= env.opp_total_s) else 2
            if cur_leader != prev_leader:
                overtakes += 1
                prev_leader = cur_leader

            frame, _ = compose_arena_dashboard(env, p1_driver, p2_driver, total_laps=laps)
            if writer is not None:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

            if term or trunc:
                ego_obs, _ = env.reset(options={"grid_start": True, "opponent_lead_m": 8.0})
                opp_obs = env.get_opponent_obs()
                p1_driver.reset()
                p2_driver.reset()

        if writer is not None:
            writer.release()
            print(f"[Arena] Vidéo MP4 du duel enregistrée dans : {record_mp4}")
        gap = env.ego_total_s - env.opp_total_s
        print(
            f"[Arena] Duel Headless terminé ({headless_steps} pas) | "
            f"Écart final Car1-Car2: {gap:+.1f}m | Changements de leader: {overtakes}"
        )
        env.close()
        return

    import pygame

    pygame.init()
    pygame.display.set_caption("Autonomous Car Lab - 1v1 Race Arena")

    hud_rgb, buttons = compose_arena_dashboard(env, p1_driver, p2_driver, total_laps=laps)
    screen = pygame.display.set_mode((hud_rgb.shape[1], hud_rgb.shape[0]))
    clock = pygame.time.Clock()

    difficulties: list[TrackDifficulty] = ["easy", "medium", "hard", "mixed"]
    saved_ai_type: AgentType = p1_type if p1_type != "human" else "stanley"
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    ego_obs, _ = env.reset(options={"grid_start": True, "opponent_lead_m": 8.0})
                    opp_obs = env.get_opponent_obs()
                    p1_driver.reset()
                    p2_driver.reset()
                elif event.key == pygame.K_d:
                    idx = (difficulties.index(env.difficulty) + 1) % len(difficulties)
                    new_diff = difficulties[idx]
                    ego_obs, _ = env.reset(
                        options={"difficulty": new_diff, "grid_start": True, "opponent_lead_m": 8.0}
                    )
                    opp_obs = env.get_opponent_obs()
                    p1_driver.reset()
                    p2_driver.reset()
                elif event.key in (pygame.K_TAB, pygame.K_SPACE):
                    if p1_driver.agent_type == "human":
                        p1_driver.agent_type = saved_ai_type
                    else:
                        saved_ai_type = p1_driver.agent_type
                        p1_driver.agent_type = "human"
                    p1_driver.reset()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                x1, y1, x2, y2 = buttons["new_track"]
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    ego_obs, _ = env.reset(options={"grid_start": True, "opponent_lead_m": 8.0})
                    opp_obs = env.get_opponent_obs()
                    p1_driver.reset()
                    p2_driver.reset()
                tx1, ty1, tx2, ty2 = buttons["toggle_human"]
                if tx1 <= mx <= tx2 and ty1 <= my <= ty2:
                    if p1_driver.agent_type == "human":
                        p1_driver.agent_type = saved_ai_type
                    else:
                        saved_ai_type = p1_driver.agent_type
                        p1_driver.agent_type = "human"
                    p1_driver.reset()

        keys = pygame.key.get_pressed()
        manual_ctrl = (
            bool(keys[pygame.K_LEFT] or keys[pygame.K_a] or keys[pygame.K_q]),
            bool(keys[pygame.K_RIGHT] or keys[pygame.K_d]),
            bool(keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_z]),
            bool(keys[pygame.K_DOWN] or keys[pygame.K_s]),
        )

        a1 = p1_driver.act(ego_obs, manual_controls=manual_ctrl)
        a2 = p2_driver.act(opp_obs, manual_controls=manual_ctrl)
        ego_obs, opp_obs, _, _, terminated, truncated, _ = env.step_duel(a1, a2)

        hud_rgb, buttons = compose_arena_dashboard(env, p1_driver, p2_driver, total_laps=laps)
        if writer is not None:
            writer.write(cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR))

        if hud_rgb.shape[1] != screen.get_width() or hud_rgb.shape[0] != screen.get_height():
            screen = pygame.display.set_mode((hud_rgb.shape[1], hud_rgb.shape[0]))

        surface = pygame.surfarray.make_surface(np.transpose(hud_rgb, (1, 0, 2)))
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(env.metadata["render_fps"])

        if terminated or truncated or env.ego_laps >= laps or env.opp_laps >= laps:
            ego_obs, _ = env.reset(options={"grid_start": True, "opponent_lead_m": 8.0})
            opp_obs = env.get_opponent_obs()
            p1_driver.reset()
            p2_driver.reset()

    if writer is not None:
        writer.release()
    pygame.quit()
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Arène de Course 1v1 (Stanley / RL / Humain)")
    parser.add_argument(
        "--p1",
        type=str,
        choices=["stanley", "stanley_standard", "rl", "human"],
        default="stanley",
        help="Pilote de la Voiture 1 (Rouge)",
    )
    parser.add_argument(
        "--p2",
        type=str,
        choices=["stanley", "stanley_standard", "rl", "human"],
        default="stanley_standard",
        help="Pilote de la Voiture 2 (Bleue/Or)",
    )
    parser.add_argument("--p1-model", type=str, default=None, help="Chemin du modèle .zip SB3 pour P1")
    parser.add_argument("--p2-model", type=str, default=None, help="Chemin du modèle .zip SB3 pour P2")
    parser.add_argument(
        "--difficulty",
        type=str,
        choices=["easy", "medium", "hard", "mixed"],
        default="hard",
        help="Difficulté du circuit généré",
    )
    parser.add_argument("--laps", type=int, default=3, help="Nombre de tours par course")
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire")
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=0,
        help="Si > 0, exécute N pas en mode headless sans ouvrir Pygame",
    )
    parser.add_argument(
        "--record-mp4",
        type=str,
        default=None,
        help="Chemin optionnel pour sauvegarder la course en vidéo MP4",
    )
    args = parser.parse_args()

    run_race_arena(
        p1_type=args.p1,  # type: ignore[arg-type]
        p2_type=args.p2,  # type: ignore[arg-type]
        p1_model=args.p1_model,
        p2_model=args.p2_model,
        difficulty=args.difficulty,  # type: ignore[arg-type]
        laps=args.laps,
        seed=args.seed,
        headless_steps=args.headless_steps,
        record_mp4=args.record_mp4,
    )


if __name__ == "__main__":
    main()
