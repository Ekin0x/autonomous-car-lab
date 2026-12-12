"""Arène de Course 1v1 Universelle (`scripts/race_arena.py`) — Duel entre 2 Modèles (Vision + Pilote).

Permet de faire s'affronter N'IMPORTE QUELS deux modèles :
- Chaque voiture peut combiner un **Modèle de Vision** (`none`, `resnet_coordconv`, `tiny_vit`,
  `mobilenet_v3`, `spatio_temporal`, `state_estimator`) avec un **Pilote** (`stanley_aggressive`,
  `stanley_standard`, `rainbow_lite`, `dqn`, `ppo`, `td3`, `sac`, `droq`, `crossq`, `drq_v2`,
  `curl`, `mini_dreamer`, `td_mpc2`, `dagger`, `dt`, `iql`, `cql`, `diffusion`, `lqr`, `ltv_mpc`,
  `residual_cbf`, `sb3_rl`, ou `human` en local).
- Supporte `perturb_cameras=True` (masques d'occlusion noirs + retard FIFO sur les caméras 64x64)
  et `frame_callback` pour le streaming live dans Google Colab.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
from typing import Any, Callable, Deque, Dict

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent_factory import ALL_LAB_ALGOS, LabAgent, VISION_CHOICES
from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty


class _CameraPerturber:
    """Applique retard FIFO + masques d'occlusion noirs sur le flux caméra d'une voiture en 1v1."""

    def __init__(self, delay_steps: int = 2, occlusion_prob: float = 0.35, seed: int = 0) -> None:
        self.delay_steps = int(delay_steps)
        self.occlusion_prob = float(occlusion_prob)
        self.rng = np.random.default_rng(seed)
        self._buf: Deque[np.ndarray] = deque(maxlen=self.delay_steps + 1)

    def reset(self, first_img: np.ndarray) -> np.ndarray:
        self._buf.clear()
        for _ in range(self.delay_steps + 1):
            self._buf.append(first_img.copy())
        return self.apply(first_img)

    def apply(self, img: np.ndarray) -> np.ndarray:
        self._buf.append(img.copy())
        out = self._buf[0].copy()
        if self.rng.random() < self.occlusion_prob:
            h, w, _ = out.shape
            for _ in range(int(self.rng.integers(1, 3))):
                ph = int(self.rng.integers(10, 24))
                pw = int(self.rng.integers(10, 24))
                y0 = int(self.rng.integers(0, max(1, h - ph + 1)))
                x0 = int(self.rng.integers(0, max(1, w - pw + 1)))
                out[y0 : y0 + ph, x0 : x0 + pw, :] = 0
        return out


class ArenaDriver:
    """Encapsule un pilote de course (`LabAgent`, override en mémoire, ou pilote `human`)."""

    def __init__(
        self,
        agent_type: str,
        name: str,
        vision_type: str = "none",
        state_dim: int = 11,
        model_path: str | None = None,
        vision_model_path: str | None = None,
        save_root: str | Path = "checkpoints",
        speed_scale: float = 1.0,
        agent_override: LabAgent | None = None,
    ) -> None:
        self.agent_type = agent_type
        self.vision_type = vision_type
        self.name = name
        self.state_dim = state_dim
        self.model_path = model_path
        self.vision_model_path = vision_model_path
        self.speed_scale = speed_scale
        self._manual_steer: float = 0.0
        self.lab_agent: LabAgent | None = agent_override

        if self.lab_agent is not None:
            self.label = self.lab_agent.display_name
        elif agent_type != "human":
            self.lab_agent = LabAgent(
                algo=agent_type,
                vision_algo=vision_type,
                state_dim=state_dim,
                checkpoint_path=model_path,
                vision_checkpoint_path=vision_model_path,
                save_root=save_root,
                speed_scale=speed_scale,
            )
            self.label = self.lab_agent.display_name
        else:
            self.label = "HUMAN"

    def reset(self) -> None:
        self._manual_steer = 0.0
        if self.lab_agent is not None:
            self.lab_agent.reset()

    def act(
        self,
        obs: Dict[str, np.ndarray],
        manual_controls: tuple[bool, bool, bool, bool] = (False, False, False, False),
    ) -> np.ndarray:
        if self.agent_type == "human" or self.lab_agent is None:
            left, right, up, down = manual_controls
            target_steer = (1.0 if left else 0.0) - (1.0 if right else 0.0)
            self._manual_steer = 0.60 * self._manual_steer + 0.40 * target_steer
            throttle = (0.95 if up else 0.0) - (0.95 if down else 0.0)
            return np.array([self._manual_steer, throttle], dtype=np.float32)

        return self.lab_agent.act(obs)


def compose_arena_dashboard(
    env: AutonomousCarEnv,
    p1_driver: ArenaDriver,
    p2_driver: ArenaDriver,
    cam1_img: np.ndarray | None = None,
    cam2_img: np.ndarray | None = None,
    total_laps: int = 3,
    height: int = 620,
    banner_title: str | None = None,
    overtake_flash_steps: int = 0,
    overtake_count: int = 0,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Assemble le HUD de course 1v1 Broadcast F1 (Vue Globale + 2 Caméras + Classement + Overtakes)."""
    global_view = env.render_global_view(target_height=height)
    gh, gw, _ = global_view.shape

    # Bannière spectaculaire "OVERTAKE!" sur la vue globale quand un dépassement vient d'avoir lieu
    if overtake_flash_steps > 0:
        cv2.rectangle(global_view, (18, 16), (305, 62), (245, 130, 15), -1)
        cv2.rectangle(global_view, (18, 16), (305, 62), (255, 250, 220), 2)
        cv2.putText(
            global_view,
            f"OVERTAKE! (#{overtake_count})",
            (32, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    panel_w = 410
    panel = np.full((gh, panel_w, 3), 20, dtype=np.uint8)

    # 1. Bandeau de titre
    cv2.rectangle(panel, (0, 0), (panel_w, 42), (34, 38, 48), -1)
    header_txt = banner_title or f"1v1 RACE ARENA  |  TRACK: {env.difficulty.upper()}"
    cv2.putText(
        panel,
        header_txt[:42],
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (245, 245, 250),
        1,
        cv2.LINE_AA,
    )

    # 2. Double Caméra Embarquée 64x64 côte à côte
    cam_sz = 168
    y_cam = 72
    x_cam1 = 18
    x_cam2 = panel_w - 18 - cam_sz

    c1_src = cam1_img if cam1_img is not None else env.last_ego_image
    c2_src = cam2_img if cam2_img is not None else env.last_opp_image
    cam1_up = cv2.resize(c1_src, (cam_sz, cam_sz), interpolation=cv2.INTER_NEAREST)
    cam2_up = cv2.resize(c2_src, (cam_sz, cam_sz), interpolation=cv2.INTER_NEAREST)

    panel[y_cam : y_cam + cam_sz, x_cam1 : x_cam1 + cam_sz] = cam1_up
    panel[y_cam : y_cam + cam_sz, x_cam2 : x_cam2 + cam_sz] = cam2_up

    cv2.rectangle(panel, (x_cam1 - 2, y_cam - 2), (x_cam1 + cam_sz + 2, y_cam + cam_sz + 2), (235, 55, 55), 2)
    cv2.rectangle(panel, (x_cam2 - 2, y_cam - 2), (x_cam2 + cam_sz + 2, y_cam + cam_sz + 2), (45, 160, 255), 2)

    p1_short = p1_driver.label[:20]
    p2_short = p2_driver.label[:20]
    cv2.putText(panel, f"C1: {p1_short}", (x_cam1, y_cam - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (255, 115, 115), 1, cv2.LINE_AA)
    cv2.putText(panel, f"C2: {p2_short}", (x_cam2, y_cam - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (105, 195, 255), 1, cv2.LINE_AA)

    # 3. Classement en direct
    s1 = env.physics.state
    s2 = env.opponent_physics.state
    gap_m = env.ego_total_s - env.opp_total_s
    avg_speed = max(5.0, 0.5 * (s1.v + s2.v))
    gap_s = abs(gap_m) / avg_speed

    y_board = y_cam + cam_sz + 18
    cv2.rectangle(panel, (16, y_board), (panel_w - 16, y_board + 102), (30, 34, 42), -1)
    cv2.rectangle(panel, (16, y_board), (panel_w - 16, y_board + 102), (80, 90, 110), 1)

    if gap_m >= 0.0:
        p1_str = f"P1  C1 ({p1_short[:14]}) | Lap {env.ego_laps + 1}/{total_laps}"
        p2_str = f"P2  C2 ({p2_short[:14]}) | -{abs(gap_m):5.1f}m (-{gap_s:4.2f}s)"
        p1_col, p2_col = (255, 105, 105), (120, 200, 255)
    else:
        p1_str = f"P1  C2 ({p2_short[:14]}) | Lap {env.opp_laps + 1}/{total_laps}"
        p2_str = f"P2  C1 ({p1_short[:14]}) | -{abs(gap_m):5.1f}m (-{gap_s:4.2f}s)"
        p1_col, p2_col = (120, 200, 255), (255, 105, 105)

    cv2.putText(panel, "LIVE STANDINGS", (26, y_board + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 215, 70), 1, cv2.LINE_AA)
    cv2.putText(panel, p1_str, (26, y_board + 54), cv2.FONT_HERSHEY_SIMPLEX, 0.42, p1_col, 1, cv2.LINE_AA)
    cv2.putText(panel, p2_str, (26, y_board + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.42, p2_col, 1, cv2.LINE_AA)

    # 4. Télémétrie comparée (Vitesse, Drift, Aspiration DRS, Dépassements)
    y_tel = y_board + 124
    ego_draft = float(getattr(env, "ego_slipstream", 0.0))
    opp_draft = float(getattr(env, "opp_slipstream", 0.0))
    c1_tags = (" [DRIFT]" if s1.is_drifting else "") + (" [DRAFT]" if ego_draft > 0.25 else "")
    c2_tags = (" [DRIFT]" if s2.is_drifting else "") + (" [DRAFT]" if opp_draft > 0.25 else "")
    tel_lines = [
        f"Car 1 : {s1.v * 3.6:5.1f} km/h{c1_tags}",
        f"Car 2 : {s2.v * 3.6:5.1f} km/h{c2_tags}",
        f"Dist  : C1 {env.ego_total_s:6.0f}m | C2 {env.opp_total_s:6.0f}m | Overtakes: {overtake_count}",
        f"Duel  : {'CONTACT ROUE-ROUE!' if env.last_collision else 'WHEEL-TO-WHEEL CLEAR'}",
    ]
    for line in tel_lines:
        if "[DRAFT]" in line:
            col = (80, 245, 255)
        elif "[DRIFT]" in line or "CONTACT" in line:
            col = (255, 175, 55)
        else:
            col = (215, 222, 232)
        cv2.putText(panel, line, (20, y_tel), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        y_tel += 24

    # 5. Boutons cliquables
    btn1_y1, btn1_y2 = gh - 102, gh - 62
    btn2_y1, btn2_y2 = gh - 52, gh - 12
    bx1, bx2 = 20, panel_w - 20

    cv2.rectangle(panel, (bx1, btn1_y1), (bx2, btn1_y2), (45, 130, 85), -1)
    cv2.rectangle(panel, (bx1, btn1_y1), (bx2, btn1_y2), (230, 235, 240), 1)
    cv2.putText(panel, "[R] NOUVEAU CIRCUIT  |  [D] DIFFICULTE", (bx1 + 22, btn1_y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(panel, (bx1, btn2_y1), (bx2, btn2_y2), (195, 95, 35), -1)
    cv2.rectangle(panel, (bx1, btn2_y1), (bx2, btn2_y2), (230, 235, 240), 1)
    cv2.putText(panel, f"[TAB] CAR 1 : {p1_short[:15]} <-> HUMAN", (bx1 + 20, btn2_y1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    combined = np.hstack([global_view, panel])
    buttons = {
        "new_track": (gw + bx1, btn1_y1, gw + bx2, btn1_y2),
        "toggle_human": (gw + bx1, btn2_y1, gw + bx2, btn2_y2),
    }
    return combined, buttons


def run_race_arena(
    p1_type: str = "stanley_aggressive",
    p2_type: str = "stanley_standard",
    p1_vision: str = "none",
    p2_vision: str = "none",
    p1_model: str | None = None,
    p2_model: str | None = None,
    p1_vision_model: str | None = None,
    p2_vision_model: str | None = None,
    save_root: str | Path = "checkpoints",
    difficulty: TrackDifficulty = "hard",
    laps: int = 3,
    stop_on_laps: bool = False,
    seed: int = 42,
    perturb_cameras: bool = False,
    headless_steps: int = 0,
    record_mp4: str | None = None,
    frame_callback: Callable[[np.ndarray, int], None] | None = None,
    banner_title: str | None = None,
    p1_agent_override: LabAgent | None = None,
    p2_agent_override: LabAgent | None = None,
) -> Dict[str, Any]:
    """Exécute un duel 1v1 en mode interactif Pygame ou Headless / Live Stream Colab / MP4."""
    env = AutonomousCarEnv(
        render_mode="rgb_array",
        difficulty=difficulty,
        enable_opponent=True,
        opponent_speed_scale=1.0,
        max_episode_steps=max(8000, headless_steps + 500),
        regenerate_track_on_reset=True,
        seed=seed,
    )
    env.race_mode = True  # Course continue sans coupure brutale si une voiture effleure l'herbe !
    state_dim = env.observation_space["state"].shape[0]

    p1_driver = ArenaDriver(
        p1_type,
        name="Car 1 (Rouge)",
        vision_type=p1_vision,
        state_dim=state_dim,
        model_path=p1_model,
        vision_model_path=p1_vision_model,
        save_root=save_root,
        speed_scale=1.0,
        agent_override=p1_agent_override,
    )
    p2_driver = ArenaDriver(
        p2_type,
        name="Car 2 (Bleu)",
        vision_type=p2_vision,
        state_dim=state_dim,
        model_path=p2_model,
        vision_model_path=p2_vision_model,
        save_root=save_root,
        speed_scale=1.0,
        agent_override=p2_agent_override,
    )

    ego_obs, _ = env.reset(seed=seed, options={"grid_start": True, "opponent_lead_m": 14.0})
    opp_obs = env.get_opponent_obs()
    p1_driver.reset()
    p2_driver.reset()

    p1_pert = _CameraPerturber(delay_steps=2, occlusion_prob=0.35, seed=seed) if perturb_cameras else None
    p2_pert = _CameraPerturber(delay_steps=2, occlusion_prob=0.35, seed=seed + 1) if perturb_cameras else None
    if p1_pert is not None and p2_pert is not None:
        ego_obs = dict(ego_obs, image=p1_pert.reset(ego_obs["image"]))
        opp_obs = dict(opp_obs, image=p2_pert.reset(opp_obs["image"]))

    writer = None
    if record_mp4:
        out_mp4 = Path(record_mp4)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        first_frame, _ = compose_arena_dashboard(
            env, p1_driver, p2_driver, ego_obs["image"], opp_obs["image"], total_laps=laps, banner_title=banner_title
        )
        fh, fw, _ = first_frame.shape
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (fw, fh))

    if headless_steps > 0:
        overtakes = 0
        overtake_flash = 0
        collisions = 0
        p1_off_tracks = 0
        speeds_p1, speeds_p2 = [], []
        sq_lat_p1, sq_lat_p2 = [], []
        drift_p1, drift_p2 = 0, 0
        prev_leader = 1 if (env.ego_total_s >= env.opp_total_s) else 2
        best_p1_dist, best_p2_dist = 0.0, 0.0
        final_gap = 0.0

        for step_idx in range(headless_steps):
            a1 = p1_driver.act(ego_obs)
            a2 = p2_driver.act(opp_obs)
            ego_obs, opp_obs, _, _, term, trunc, info = env.step_duel(a1, a2)

            if p1_pert is not None and p2_pert is not None:
                ego_obs = dict(ego_obs, image=p1_pert.apply(ego_obs["image"]))
                opp_obs = dict(opp_obs, image=p2_pert.apply(opp_obs["image"]))

            speeds_p1.append(env.physics.state.v * 3.6)
            speeds_p2.append(env.opponent_physics.state.v * 3.6)
            if env.physics.state.is_drifting:
                drift_p1 += 1
            if env.opponent_physics.state.is_drifting:
                drift_p2 += 1
            if env.last_track_info is not None:
                sq_lat_p1.append(env.last_track_info.lateral_error ** 2)
            if env.opp_track_info is not None:
                sq_lat_p2.append(env.opp_track_info.lateral_error ** 2)
            if info.get("collision", False):
                collisions += 1
            if info.get("off_track", False):
                p1_off_tracks += 1

            best_p1_dist = max(best_p1_dist, env.ego_total_s)
            best_p2_dist = max(best_p2_dist, env.opp_total_s)
            final_gap = env.ego_total_s - env.opp_total_s
            cur_leader = 1 if final_gap >= 0.0 else 2
            if cur_leader != prev_leader:
                overtakes += 1
                overtake_flash = 30
                prev_leader = cur_leader
            elif overtake_flash > 0:
                overtake_flash -= 1

            frame, _ = compose_arena_dashboard(
                env,
                p1_driver,
                p2_driver,
                ego_obs["image"],
                opp_obs["image"],
                total_laps=laps,
                banner_title=banner_title,
                overtake_flash_steps=overtake_flash,
                overtake_count=overtakes,
            )
            if writer is not None:
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                if bgr.shape[1] != fw or bgr.shape[0] != fh:
                    bgr = cv2.resize(bgr, (fw, fh), interpolation=cv2.INTER_AREA)
                writer.write(bgr)
            if frame_callback is not None:
                frame_callback(frame, step_idx)

            if stop_on_laps and (env.ego_laps >= laps or env.opp_laps >= laps):
                break

            if term or trunc:
                ego_obs, _ = env.reset(options={"regenerate_track": False, "grid_start": True, "opponent_lead_m": 14.0})
                opp_obs = env.get_opponent_obs()
                p1_driver.reset()
                p2_driver.reset()
                if p1_pert is not None and p2_pert is not None:
                    ego_obs = dict(ego_obs, image=p1_pert.reset(ego_obs["image"]))
                    opp_obs = dict(opp_obs, image=p2_pert.reset(opp_obs["image"]))

        if writer is not None:
            writer.release()

        track_len = max(env.track.total_length, 1.0)
        stats = {
            "p1_label": p1_driver.label,
            "p2_label": p2_driver.label,
            "winner": f"Car 1 ({p1_driver.label})" if final_gap >= 0.0 else f"Car 2 ({p2_driver.label})",
            "final_gap_m": round(float(final_gap), 2),
            "overtakes": overtakes,
            "collisions": collisions,
            "p1_off_tracks": p1_off_tracks,
            "p1_mean_kmh": round(float(np.mean(speeds_p1)) if speeds_p1 else 0.0, 1),
            "p2_mean_kmh": round(float(np.mean(speeds_p2)) if speeds_p2 else 0.0, 1),
            "p1_max_kmh": round(float(np.max(speeds_p1)) if speeds_p1 else 0.0, 1),
            "p2_max_kmh": round(float(np.max(speeds_p2)) if speeds_p2 else 0.0, 1),
            "p1_rmse_lat_m": round(float(np.sqrt(np.mean(sq_lat_p1))) if sq_lat_p1 else 0.0, 3),
            "p2_rmse_lat_m": round(float(np.sqrt(np.mean(sq_lat_p2))) if sq_lat_p2 else 0.0, 3),
            "p1_laps": int(env.ego_laps),
            "p2_laps": int(env.opp_laps),
            "p1_lap_pct": round(100.0 * best_p1_dist / track_len, 1),
            "p2_lap_pct": round(100.0 * best_p2_dist / track_len, 1),
            "p1_drift_pct": round(100.0 * drift_p1 / max(1, headless_steps), 1),
            "p2_drift_pct": round(100.0 * drift_p2 / max(1, headless_steps), 1),
            "video_path": record_mp4,
        }
        env.close()
        return stats

    import pygame

    pygame.init()
    pygame.display.set_caption(f"Autonomous Car Lab - 1v1: {p1_driver.label} vs {p2_driver.label}")

    hud_rgb, buttons = compose_arena_dashboard(
        env, p1_driver, p2_driver, ego_obs["image"], opp_obs["image"], total_laps=laps, banner_title=banner_title
    )
    screen = pygame.display.set_mode((hud_rgb.shape[1], hud_rgb.shape[0]))
    clock = pygame.time.Clock()

    difficulties: list[TrackDifficulty] = ["easy", "medium", "hard", "mixed"]
    saved_ai_type = p1_type if p1_type != "human" else "stanley_aggressive"
    live_overtakes = 0
    live_flash = 0
    live_prev_leader = 1 if (env.ego_total_s >= env.opp_total_s) else 2
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    ego_obs, _ = env.reset(options={"grid_start": True, "opponent_lead_m": 14.0})
                    opp_obs = env.get_opponent_obs()
                    p1_driver.reset()
                    p2_driver.reset()
                elif event.key == pygame.K_d:
                    idx = (difficulties.index(env.difficulty) + 1) % len(difficulties)
                    ego_obs, _ = env.reset(
                        options={"difficulty": difficulties[idx], "grid_start": True, "opponent_lead_m": 14.0}
                    )
                    opp_obs = env.get_opponent_obs()
                    p1_driver.reset()
                    p2_driver.reset()
                elif event.key in (pygame.K_TAB, pygame.K_SPACE):
                    if p1_driver.agent_type == "human":
                        p1_driver = ArenaDriver(
                            saved_ai_type, "Car 1", vision_type=p1_vision, state_dim=state_dim, model_path=p1_model, vision_model_path=p1_vision_model
                        )
                    else:
                        saved_ai_type = p1_driver.agent_type
                        p1_driver = ArenaDriver("human", "Car 1", state_dim=state_dim)
                    p1_driver.reset()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                x1, y1, x2, y2 = buttons["new_track"]
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    ego_obs, _ = env.reset(options={"grid_start": True, "opponent_lead_m": 14.0})
                    opp_obs = env.get_opponent_obs()
                    p1_driver.reset()
                    p2_driver.reset()
                tx1, ty1, tx2, ty2 = buttons["toggle_human"]
                if tx1 <= mx <= tx2 and ty1 <= my <= ty2:
                    if p1_driver.agent_type == "human":
                        p1_driver = ArenaDriver(
                            saved_ai_type, "Car 1", vision_type=p1_vision, state_dim=state_dim, model_path=p1_model, vision_model_path=p1_vision_model
                        )
                    else:
                        saved_ai_type = p1_driver.agent_type
                        p1_driver = ArenaDriver("human", "Car 1", state_dim=state_dim)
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
        if p1_pert is not None and p2_pert is not None:
            ego_obs = dict(ego_obs, image=p1_pert.apply(ego_obs["image"]))
            opp_obs = dict(opp_obs, image=p2_pert.apply(opp_obs["image"]))

        cur_leader = 1 if (env.ego_total_s >= env.opp_total_s) else 2
        if cur_leader != live_prev_leader:
            live_overtakes += 1
            live_flash = 30
            live_prev_leader = cur_leader
        elif live_flash > 0:
            live_flash -= 1

        hud_rgb, buttons = compose_arena_dashboard(
            env,
            p1_driver,
            p2_driver,
            ego_obs["image"],
            opp_obs["image"],
            total_laps=laps,
            banner_title=banner_title,
            overtake_flash_steps=live_flash,
            overtake_count=live_overtakes,
        )
        if writer is not None:
            writer.write(cv2.cvtColor(hud_rgb, cv2.COLOR_RGB2BGR))

        if hud_rgb.shape[1] != screen.get_width() or hud_rgb.shape[0] != screen.get_height():
            screen = pygame.display.set_mode((hud_rgb.shape[1], hud_rgb.shape[0]))

        surface = pygame.surfarray.make_surface(np.transpose(hud_rgb, (1, 0, 2)))
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(30)  # Rendu plus nerveux et fluide à 30 FPS en live local

        if terminated or truncated or env.ego_laps >= laps or env.opp_laps >= laps:
            ego_obs, _ = env.reset(options={"grid_start": True, "opponent_lead_m": 14.0})
            opp_obs = env.get_opponent_obs()
            p1_driver.reset()
            p2_driver.reset()

    if writer is not None:
        writer.release()
    pygame.quit()
    env.close()
    return {"p1_label": p1_driver.label, "p2_label": p2_driver.label}


def main() -> None:
    valid_choices = ALL_LAB_ALGOS + ["stanley", "rl", "human"]
    parser = argparse.ArgumentParser(description="Arène de Course 1v1 Universelle (Vision + Pilote)")
    parser.add_argument("--p1", type=str, choices=valid_choices, default="stanley_aggressive")
    parser.add_argument("--p2", type=str, choices=valid_choices, default="stanley_standard")
    parser.add_argument("--p1-vision", type=str, choices=VISION_CHOICES, default="none")
    parser.add_argument("--p2-vision", type=str, choices=VISION_CHOICES, default="none")
    parser.add_argument("--p1-model", type=str, default=None)
    parser.add_argument("--p2-model", type=str, default=None)
    parser.add_argument("--p1-vision-model", type=str, default=None)
    parser.add_argument("--p2-vision-model", type=str, default=None)
    parser.add_argument("--difficulty", type=str, choices=["easy", "medium", "hard", "mixed"], default="hard")
    parser.add_argument("--perturb-cameras", action="store_true", help="Ajoute occlusions + retard FIFO sur les caméras")
    parser.add_argument("--laps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless-steps", type=int, default=0)
    parser.add_argument("--record-mp4", type=str, default=None)
    args = parser.parse_args()

    run_race_arena(
        p1_type=args.p1,
        p2_type=args.p2,
        p1_vision=args.p1_vision,
        p2_vision=args.p2_vision,
        p1_model=args.p1_model,
        p2_model=args.p2_model,
        p1_vision_model=args.p1_vision_model,
        p2_vision_model=args.p2_vision_model,
        difficulty=args.difficulty,  # type: ignore[arg-type]
        laps=args.laps,
        seed=args.seed,
        perturb_cameras=args.perturb_cameras,
        headless_steps=args.headless_steps,
        record_mp4=args.record_mp4,
    )


if __name__ == "__main__":
    main()
