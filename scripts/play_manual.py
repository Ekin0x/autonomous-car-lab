"""Script de validation interactive en mode `human` (Clavier vs Pilote Automatique Stanley).

Fonctionnalités :
- Supporte `--difficulty` (`easy`, `medium`, `hard`, `mixed`) et `--opponent` (duel 1v1).
- Affichage côte à côte de la vue globale du circuit (avec traces de drift) et de
  l'image `64x64` perçue par la caméra embarquée (avec télémétrie complète et indicateur `DRIFT!`).
- Bouton cliquable à la souris + touche `TAB` (ou `ESPACE`) pour basculer instantanément entre :
  * Mode MANUEL (Flèches directionnelles ou ZQSD / WASD)
  * Mode AUTOPILOTE STANLEY AGGRESSIVE
- Touche `P` : Active / désactive à chaud le `VisualPerturbationWrapper` (occlusions noires + retard).
- Touche `D` : Change la difficulté du circuit à la volée (`easy` -> `medium` -> `hard` -> `mixed`).
- Touche `R` : Génère un nouveau circuit procédural aléatoire.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.controllers.stanley import StanleyController
from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty
from src.env.wrappers import VisualPerturbationWrapper


def compose_interactive_hud(
    env: AutonomousCarEnv,
    ego_image: np.ndarray,
    autopilot_enabled: bool,
    perturb_enabled: bool,
    episode_reward: float,
    height: int = 600,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Construit l'image RGB complète (Vue Globale + Caméra 64x64 + Bouton Mode)."""
    global_view = env.render_global_view(target_height=height)
    gh, gw, _ = global_view.shape

    panel_w = 345
    panel = np.full((gh, panel_w, 3), 24, dtype=np.uint8)

    # 1. En-tête & Caméra Embarquée 64x64 (zoomée -> 220x220)
    cam_disp = 220
    x_cam = (panel_w - cam_disp) // 2
    y_cam = 42
    cam_resized = cv2.resize(ego_image, (cam_disp, cam_disp), interpolation=cv2.INTER_NEAREST)
    panel[y_cam : y_cam + cam_disp, x_cam : x_cam + cam_disp] = cam_resized

    border_col = (255, 145, 40) if env.physics.state.is_drifting else (200, 205, 215)
    cv2.rectangle(
        panel,
        (x_cam - 2, y_cam - 2),
        (x_cam + cam_disp + 2, y_cam + cam_disp + 2),
        border_col,
        2,
    )
    cv2.putText(
        panel,
        f"EGO CAM (64x64) | {env.difficulty.upper()}",
        (x_cam - 6, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 245),
        1,
        cv2.LINE_AA,
    )

    # 2. Bouton interactif [MANUEL / STANLEY AUTOPILOT]
    btn_x1, btn_y1 = 22, y_cam + cam_disp + 16
    btn_x2, btn_y2 = panel_w - 22, btn_y1 + 44
    if autopilot_enabled:
        btn_color = (36, 150, 75)
        btn_label = "MODE: STANLEY AGGRESSIVE [TAB]"
    else:
        btn_color = (215, 115, 30)
        btn_label = "MODE: CONDUITE MANUELLE [TAB]"

    cv2.rectangle(panel, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_color, thickness=-1)
    cv2.rectangle(panel, (btn_x1, btn_y1), (btn_x2, btn_y2), (245, 245, 245), thickness=2)
    cv2.putText(
        panel,
        btn_label,
        (btn_x1 + 12, btn_y1 + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # 3. Télémétrie physique, glisse & repère de Frenet
    st = env.physics.state
    ti = env.last_track_info
    lat_err = ti.lateral_error if ti is not None else 0.0
    head_err = np.rad2deg(ti.heading_error) if ti is not None else 0.0
    curv_1 = ti.curvatures_ahead[0] if ti is not None else 0.0

    telemetry = [
        f"Vitesse      : {st.v:5.1f} m/s ({st.v * 3.6:5.1f} km/h)",
        f"Braquage     : {np.rad2deg(st.steer_angle):+5.1f} deg",
        f"Drift / Slip : {st.slip_ratio:4.2f} {'[DRIFT!]' if st.is_drifting else ''}",
        f"Erreur Lat.  : {lat_err:+5.2f} m",
        f"Erreur Cap   : {head_err:+5.1f} deg",
        f"Courbure +6m : {curv_1:+6.3f} m^-1",
        f"Score Episode: {episode_reward:+7.1f}",
        f"Perturb. Cam : {'ON [P]' if perturb_enabled else 'OFF [P]'}",
    ]

    ty = btn_y2 + 26
    for line in telemetry:
        col = (255, 175, 55) if "[DRIFT!]" in line else (215, 222, 230)
        cv2.putText(
            panel,
            line,
            (22, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            col,
            1,
            cv2.LINE_AA,
        )
        ty += 23

    # 4. Légende des contrôles clavier
    controls = [
        "[Fleches/WASD] Piloter | [TAB/Clic] Mode",
        "[R] Circuit | [D] Difficulte | [P] Perturb",
    ]
    cy = gh - 34
    for line in controls:
        cv2.putText(
            panel,
            line,
            (16, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (150, 165, 180),
            1,
            cv2.LINE_AA,
        )
        cy += 18

    combined = np.hstack([global_view, panel])
    button_rect = (gw + btn_x1, btn_y1, gw + btn_x2, btn_y2)
    return combined, button_rect


def run_interactive_loop(
    difficulty: TrackDifficulty = "hard",
    enable_opponent: bool = False,
    seed: int = 42,
    headless_steps: int = 0,
) -> None:
    """Lance la boucle interactive Pygame (ou un test court headless si `headless_steps > 0`)."""
    base_env = AutonomousCarEnv(
        render_mode="rgb_array",
        difficulty=difficulty,
        enable_opponent=enable_opponent,
        regenerate_track_on_reset=True,
        seed=seed,
    )
    perturb_wrapper = VisualPerturbationWrapper(base_env, delay_steps=2, occlusion_prob=0.35)
    stanley = StanleyController(mode="aggressive")

    obs, _ = base_env.reset(seed=seed)
    perturb_wrapper.reset(seed=seed)
    stanley.reset()

    autopilot = True
    perturb_enabled = False
    episode_reward = 0.0

    if headless_steps > 0:
        for _ in range(headless_steps):
            action, _ = stanley.predict(obs)
            obs, r, term, trunc, _ = base_env.step(action)
            episode_reward += r
            frame, _ = compose_interactive_hud(
                base_env, obs["image"], autopilot, perturb_enabled, episode_reward
            )
            assert frame.ndim == 3 and frame.shape[2] == 3
            if term or trunc:
                obs, _ = base_env.reset()
                stanley.reset()
                episode_reward = 0.0
        base_env.close()
        print(
            f"[Validation] Test headless ({difficulty}, opponent={enable_opponent}) "
            f"réussi sur {headless_steps} pas. Score: {episode_reward:.1f}"
        )
        return

    import pygame

    pygame.init()
    pygame.display.set_caption("Autonomous Car Lab - Manual & Stanley Aggressive Validation")

    first_hud, btn_rect = compose_interactive_hud(
        base_env, obs["image"], autopilot, perturb_enabled, episode_reward
    )
    h, w, _ = first_hud.shape
    screen = pygame.display.set_mode((w, h))
    clock = pygame.time.Clock()

    difficulties: list[TrackDifficulty] = ["easy", "medium", "hard", "mixed"]
    steer_manual = 0.0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key in (pygame.K_TAB, pygame.K_SPACE):
                    autopilot = not autopilot
                    stanley.reset()
                elif event.key == pygame.K_p:
                    perturb_enabled = not perturb_enabled
                elif event.key == pygame.K_d:
                    idx = (difficulties.index(base_env.difficulty) + 1) % len(difficulties)
                    obs, _ = base_env.reset(options={"difficulty": difficulties[idx]})
                    stanley.reset()
                    episode_reward = 0.0
                elif event.key == pygame.K_r:
                    obs, _ = base_env.reset()
                    stanley.reset()
                    episode_reward = 0.0
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                x1, y1, x2, y2 = btn_rect
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    autopilot = not autopilot
                    stanley.reset()

        keys = pygame.key.get_pressed()
        manual_left = keys[pygame.K_LEFT] or keys[pygame.K_a] or keys[pygame.K_q]
        manual_right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        manual_up = keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_z]
        manual_down = keys[pygame.K_DOWN] or keys[pygame.K_s]

        if autopilot:
            action, _ = stanley.predict(obs)
        else:
            target_steer = 0.0
            if manual_left:
                target_steer += 1.0
            if manual_right:
                target_steer -= 1.0
            steer_manual = 0.58 * steer_manual + 0.42 * target_steer

            throttle_brake = 0.0
            if manual_up:
                throttle_brake += 0.95
            if manual_down:
                throttle_brake -= 0.95
            action = np.array([steer_manual, throttle_brake], dtype=np.float32)

        obs, reward, terminated, truncated, _ = base_env.step(action)
        episode_reward += reward

        ego_view = (
            perturb_wrapper._perturb_image(obs["image"])
            if perturb_enabled
            else obs["image"]
        )

        hud_rgb, btn_rect = compose_interactive_hud(
            base_env,
            ego_view,
            autopilot_enabled=autopilot,
            perturb_enabled=perturb_enabled,
            episode_reward=episode_reward,
        )

        if hud_rgb.shape[1] != screen.get_width() or hud_rgb.shape[0] != screen.get_height():
            screen = pygame.display.set_mode((hud_rgb.shape[1], hud_rgb.shape[0]))

        surface = pygame.surfarray.make_surface(np.transpose(hud_rgb, (1, 0, 2)))
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(base_env.metadata["render_fps"])

        if terminated or truncated:
            obs, _ = base_env.reset()
            stanley.reset()
            episode_reward = 0.0

    pygame.quit()
    base_env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulateur interactif Manuel / Stanley Aggressive")
    parser.add_argument(
        "--difficulty",
        type=str,
        choices=["easy", "medium", "hard", "mixed"],
        default="hard",
        help="Difficulté du circuit (easy, medium, hard, mixed)",
    )
    parser.add_argument("--opponent", action="store_true", help="Ajoute une voiture rivale sur la piste")
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire du circuit")
    parser.add_argument(
        "--headless-steps",
        type=int,
        default=0,
        help="Si > 0, exécute N pas en mode headless sans ouvrir de fenêtre Pygame (pour tests CI)",
    )
    args = parser.parse_args()
    run_interactive_loop(
        difficulty=args.difficulty,  # type: ignore[arg-type]
        enable_opponent=args.opponent,
        seed=args.seed,
        headless_steps=args.headless_steps,
    )


if __name__ == "__main__":
    main()
