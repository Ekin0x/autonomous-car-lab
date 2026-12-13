"""Environnement Gymnasium 2D de conduite autonome & Course 1v1 (100% Headless OpenCV/NumPy).

Supporte :
- Le mode solo rétrocompatible (`enable_opponent=False`, par défaut) avec `state` de dimension 7.
- Le mode duel 1v1 (`enable_opponent=True`) avec :
  * Voiture rivale autonome ou contrôlée en externe (`step_duel`),
  * Collisions élastiques légères 2D sans blocage,
  * Vecteur `"state"` enrichi à 11 dimensions incluant `[opp_rel_x, opp_rel_y, opp_rel_vx, opp_rel_vy]`
    dans le repère local de la voiture,
  * Rendu de la voiture rivale et des traces de gomme de drift dans la caméra égocentrique `64x64`
    ainsi que sur la vue globale,
  * Récompense valorisant la vitesse en sortie de virage et les dépassements propres.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.env.physics import BicycleModel, VehicleParams, VehicleState, wrap_angle
from src.env.track import ProceduralTrack, TrackDifficulty, TrackPointInfo


class AutonomousCarEnv(gym.Env[Dict[str, np.ndarray], np.ndarray]):
    """Environnement Gymnasium modulaire pour contrôle classique, vision, RL et duel 1v1."""

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 20}

    # Échelles de normalisation pour les 7 composantes de base (mode solo rétrocompatible)
    STATE_SCALES = np.array(
        [
            36.0,       # v_max [m/s]
            3.5,        # yaw_rate_scale [rad/s]
            7.25,       # half_track_width [m] (piste large ~14.5m)
            np.pi / 2,  # heading_error_scale [rad]
            0.12,       # curvature_1_scale [1/m]
            0.12,       # curvature_2_scale [1/m]
            0.12,       # curvature_3_scale [1/m]
        ],
        dtype=np.float32,
    )

    # Échelles additionnelles pour les 4 variables relatives du rival [opp_rel_x, opp_rel_y, opp_rel_vx, opp_rel_vy]
    OPPONENT_SCALES = np.array(
        [
            35.0,       # distance longitudinale relative [m]
            14.0,       # distance latérale relative [m]
            25.0,       # vitesse longitudinale relative [m/s]
            15.0,       # vitesse latérale relative [m/s]
        ],
        dtype=np.float32,
    )

    def __init__(
        self,
        render_mode: str | None = None,
        track_width: float | None = None,
        difficulty: TrackDifficulty = "medium",
        enable_opponent: bool = False,
        opponent_speed_scale: float = 0.88,
        opponent_policy: Any = None,
        race_mode: bool = False,
        max_episode_steps: int = 1000,
        regenerate_track_on_reset: bool = True,
        camera_size: int = 64,
        camera_fov_meters: float = 26.0,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.difficulty: TrackDifficulty = difficulty
        self.enable_opponent = bool(enable_opponent)
        self.opponent_speed_scale = float(opponent_speed_scale)
        self.opponent_policy = opponent_policy
        self.race_mode = bool(race_mode)
        self.max_episode_steps = int(max_episode_steps)
        self.regenerate_track_on_reset = bool(regenerate_track_on_reset)
        self.camera_size = int(camera_size)
        self.camera_fov_meters = float(camera_fov_meters)

        self.vehicle_params = VehicleParams(dt=0.05)
        self.physics = BicycleModel(self.vehicle_params)

        # Voiture rivale (légèrement bridée par défaut en mode entraînement RL pour favoriser les dépassements)
        opp_params = VehicleParams(
            dt=0.05,
            max_speed=self.vehicle_params.max_speed * self.opponent_speed_scale,
            max_accel=self.vehicle_params.max_accel * 0.92,
        )
        self.opponent_physics = BicycleModel(opp_params)

        self.track = ProceduralTrack(
            track_width=track_width,
            difficulty=self.difficulty,
            seed=seed,
        )
        self.track_width = self.track.track_width

        # Construction des échelles d'état (7D en solo, 11D avec rival)
        base_scales = self.STATE_SCALES.copy()
        base_scales[2] = self.track.half_width
        if self.enable_opponent:
            self.state_scales = np.concatenate([base_scales, self.OPPONENT_SCALES]).astype(np.float32)
            state_dim = 11
        else:
            self.state_scales = base_scales
            state_dim = 7

        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self.observation_space = spaces.Dict(
            {
                "image": spaces.Box(
                    low=0,
                    high=255,
                    shape=(self.camera_size, self.camera_size, 3),
                    dtype=np.uint8,
                ),
                "state": spaces.Box(
                    low=-10.0,
                    high=10.0,
                    shape=(state_dim,),
                    dtype=np.float32,
                ),
            }
        )

        # Variables d'épisode (Ego & Rival)
        self.step_count: int = 0
        self.stuck_steps: int = 0
        self.prev_s: float = 0.0
        self.ego_total_s: float = 0.0
        self.ego_laps: int = 0
        self.prev_steer_cmd: float = 0.0
        self.prev_long_cmd: float = 0.0
        self.last_action: np.ndarray = np.zeros(2, dtype=np.float32)
        self.last_track_info: TrackPointInfo | None = None
        self.last_ego_image: np.ndarray = np.zeros((self.camera_size, self.camera_size, 3), dtype=np.uint8)

        self.opp_prev_s: float = 0.0
        self.opp_total_s: float = 0.0
        self.opp_laps: int = 0
        self.opp_last_action: np.ndarray = np.zeros(2, dtype=np.float32)
        self.opp_track_info: TrackPointInfo | None = None
        self.last_opp_image: np.ndarray = np.zeros((self.camera_size, self.camera_size, 3), dtype=np.uint8)
        self.prev_rel_s_gap: float = 0.0
        self.last_collision: bool = False
        self.ego_slipstream: float = 0.0
        self.opp_slipstream: float = 0.0

        self.trajectory_history: list[Tuple[float, float]] = []
        self.opp_trajectory_history: list[Tuple[float, float]] = []
        self.skid_marks: list[Tuple[float, float]] = []

        # Cache haute-performance pour render_global_view (évite de copier/resize 15 Mo par frame !)
        self._cached_global_base: np.ndarray | None = None
        self._cached_global_height: int = -1
        self._cached_global_scale: float = 1.0
        self._cached_skid_count: int = 0

        # Contrôleur interne pour le rival lorsque step(action) standard est appelé
        self._internal_opp_controller: Any = None

        # Ressources Pygame paresseuses
        self._pygame_screen: Any = None
        self._pygame_clock: Any = None

    def _get_internal_opp_controller(self) -> Any:
        if self._internal_opp_controller is None:
            from src.controllers.stanley import StanleyController, StanleyParams

            self._internal_opp_controller = StanleyController(
                StanleyParams(
                    v_max_target=25.0 * self.opponent_speed_scale,
                    a_lat_comfort=8.5,
                    aggressive=True,
                )
            )
        return self._internal_opp_controller

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Dict[str, Any] | None = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Réinitialise l'environnement, génère le circuit et place la (ou les) voiture(s)."""
        super().reset(seed=seed)
        options = options or {}

        if "difficulty" in options:
            self.difficulty = options["difficulty"]

        regen = options.get("regenerate_track", self.regenerate_track_on_reset)
        if regen or seed is not None:
            track_seed = int(self.np_random.integers(0, 2**31 - 1)) if seed is None else seed
            self.track.generate(seed=track_seed, difficulty=self.difficulty)
            self.track_width = self.track.track_width
            self.state_scales[2] = self.track.half_width

        # En mode duel ou si demandé via options["grid_start"], départ arrêté/lancé près de s=0
        grid_start = bool(options.get("grid_start", self.enable_opponent))
        if grid_start:
            s_init = float(self.track.total_length - 12.0) % self.track.total_length
            lat_offset_ego = -0.38 * self.track.half_width
            yaw_noise = 0.0
            v_init = 8.0
        else:
            s_init = float(self.np_random.uniform(0.0, self.track.total_length))
            lat_offset_ego = float(
                self.np_random.uniform(-0.18 * self.track.half_width, 0.18 * self.track.half_width)
            )
            yaw_noise = float(self.np_random.uniform(-0.08, 0.08))
            v_init = float(self.np_random.uniform(4.0, 9.0))

        x_ref, y_ref, yaw_ref, _ = self.track.sample_pose(s_init)
        normal = np.array([-np.sin(yaw_ref), np.cos(yaw_ref)], dtype=np.float64)
        x_init = x_ref + lat_offset_ego * float(normal[0])
        y_init = y_ref + lat_offset_ego * float(normal[1])

        self.physics.reset(x=x_init, y=y_init, yaw=yaw_ref + yaw_noise, v=v_init)
        self.last_track_info = self.track.project_pose(
            self.physics.state.x, self.physics.state.y, self.physics.state.yaw
        )
        self.prev_s = self.last_track_info.s
        self.ego_total_s = 0.0
        self.ego_laps = 0

        # Placement de la voiture rivale (espacement propre façon grille F1 pour éviter les crashs au départ)
        if self.enable_opponent:
            opp_lead = float(options.get("opponent_lead_m", 14.0))
            s_opp = (s_init + opp_lead) % self.track.total_length
            ox_ref, oy_ref, oyaw_ref, _ = self.track.sample_pose(s_opp)
            onormal = np.array([-np.sin(oyaw_ref), np.cos(oyaw_ref)], dtype=np.float64)
            lat_offset_opp = +0.38 * self.track.half_width
            ox = ox_ref + lat_offset_opp * float(onormal[0])
            oy = oy_ref + lat_offset_opp * float(onormal[1])
            self.opponent_physics.reset(x=ox, y=oy, yaw=oyaw_ref, v=v_init)
            self.opp_track_info = self.track.project_pose(ox, oy, oyaw_ref)
            self.opp_prev_s = self.opp_track_info.s
            self.opp_total_s = opp_lead
            self.opp_laps = 0
            self.prev_rel_s_gap = self.ego_total_s - self.opp_total_s
            if self._internal_opp_controller is not None:
                self._internal_opp_controller.reset()
            if self.opponent_policy is not None and hasattr(self.opponent_policy, "reset"):
                self.opponent_policy.reset()

        self.step_count = 0
        self.stuck_steps = 0
        self.prev_steer_cmd = 0.0
        self.prev_long_cmd = 0.0
        self.last_action = np.zeros(2, dtype=np.float32)
        self.opp_last_action = np.zeros(2, dtype=np.float32)
        self.last_collision = False
        self.ego_slipstream = 0.0
        self.opp_slipstream = 0.0
        self.trajectory_history = [(self.physics.state.x, self.physics.state.y)]
        self.opp_trajectory_history = (
            [(self.opponent_physics.state.x, self.opponent_physics.state.y)]
            if self.enable_opponent
            else []
        )
        self.skid_marks = []
        self._cached_global_base = None
        self._cached_skid_count = 0

        obs = self._get_obs()
        if self.enable_opponent:
            self.last_opp_image = self._render_egocentric_camera(for_opponent=True)
        info = self._get_info(progress_ds=0.0, off_track=False, reward_terms={})

        if self.render_mode == "human":
            self.render()

        return obs, info

    def _compute_progress_ds(self, new_s: float, old_s: float) -> float:
        raw_ds = new_s - old_s
        half_len = 0.5 * self.track.total_length
        if raw_ds < -half_len:
            return raw_ds + self.track.total_length
        if raw_ds > half_len:
            return raw_ds - self.track.total_length
        return raw_ds

    def _resolve_car_collision(self) -> bool:
        """Gère les collisions élastiques 2D (hitbox elliptique orientée pour faciliter le côte-à-côte)."""
        if not self.enable_opponent:
            return False

        s1 = self.physics.state
        s2 = self.opponent_physics.state
        dx = s1.x - s2.x
        dy = s1.y - s2.y
        dist = float(np.hypot(dx, dy))
        if dist >= 4.2 or dist < 1e-6:
            return False

        # Projection dans le repère moyen des deux voitures (longitudinal ~3.8m, latéral ~2.05m)
        mean_yaw = float(s1.yaw)
        c, s = np.cos(mean_yaw), np.sin(mean_yaw)
        lon_sep = c * dx + s * dy
        lat_sep = -s * dx + c * dy

        a_lon = 3.85  # Demi-axe longitudinal de contact [m]
        b_lat = 2.05  # Demi-axe latéral de contact [m] (permet de passer côte-à-côte dès 2.1m !)
        ell_norm = float(np.hypot(lon_sep / a_lon, lat_sep / b_lat))
        if ell_norm >= 1.0:
            return False

        # Vecteur unitaire de répulsion (privilégiant l'écartement latéral en dépassement)
        nx = dx / dist
        ny = dy / dist
        overlap = (1.0 - ell_norm) * 2.4

        s1.x += 0.55 * overlap * nx
        s1.y += 0.55 * overlap * ny
        s2.x -= 0.55 * overlap * nx
        s2.y -= 0.55 * overlap * ny

        # Échange partiel de quantité de mouvement sans casser l'élan du dépassement
        v1x, v1y = s1.v * np.cos(s1.yaw), s1.v * np.sin(s1.yaw)
        v2x, v2y = s2.v * np.cos(s2.yaw), s2.v * np.sin(s2.yaw)
        rel_vn = (v1x - v2x) * nx + (v1y - v2y) * ny

        if rel_vn < 0.0:
            impulse = -0.55 * rel_vn
            v1x += impulse * nx
            v1y += impulse * ny
            v2x -= impulse * nx
            v2y -= impulse * ny
            s1.v = float(np.clip(np.hypot(v1x, v1y) * 0.94, 0.5, self.vehicle_params.max_speed))
            s2.v = float(np.clip(np.hypot(v2x, v2y) * 0.94, 0.5, self.opponent_physics.params.max_speed))

        s1.yaw_rate = float(np.clip(s1.yaw_rate + 0.22 * nx, -4.0, 4.0))
        s2.yaw_rate = float(np.clip(s2.yaw_rate - 0.22 * nx, -4.0, 4.0))
        return True

    def _compute_relative_pose(
        self, ref_state: VehicleState, target_state: VehicleState
    ) -> np.ndarray:
        """Calcule `[rel_x, rel_y, rel_vx, rel_vy]` de `target` dans le repère local de `ref`."""
        dx = target_state.x - ref_state.x
        dy = target_state.y - ref_state.y
        c, s = np.cos(ref_state.yaw), np.sin(ref_state.yaw)

        # Repère véhicule : X vers l'avant, Y vers la gauche
        rel_x = c * dx + s * dy
        rel_y = -s * dx + c * dy

        v_ref_x = ref_state.v * np.cos(ref_state.yaw + ref_state.slip_angle)
        v_ref_y = ref_state.v * np.sin(ref_state.yaw + ref_state.slip_angle)
        v_tgt_x = target_state.v * np.cos(target_state.yaw + target_state.slip_angle)
        v_tgt_y = target_state.v * np.sin(target_state.yaw + target_state.slip_angle)

        dvx = v_tgt_x - v_ref_x
        dvy = v_tgt_y - v_ref_y
        rel_vx = c * dvx + s * dvy
        rel_vy = -s * dvx + c * dvy

        return np.array([rel_x, rel_y, rel_vx, rel_vy], dtype=np.float32)

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Exécute un pas de simulation (pilote automatiquement le rival via `opponent_policy` ou Stanley)."""
        opp_action = np.zeros(2, dtype=np.float32)
        if self.enable_opponent:
            opp_obs = self.get_opponent_obs()
            if self.opponent_policy is not None:
                if hasattr(self.opponent_policy, "act"):
                    opp_action = np.asarray(self.opponent_policy.act(opp_obs), dtype=np.float32).flatten()
                else:
                    pred = self.opponent_policy.predict(opp_obs)
                    opp_action = np.asarray(pred[0] if isinstance(pred, tuple) else pred, dtype=np.float32).flatten()
            else:
                opp_ctrl = self._get_internal_opp_controller()
                opp_action, _ = opp_ctrl.predict(opp_obs)

        ego_obs, _, ego_reward, _, terminated, truncated, info = self.step_duel(action, opp_action)
        return ego_obs, ego_reward, terminated, truncated, info

    def _compute_slipstream_factor(self, chaser: VehicleState, leader: VehicleState) -> float:
        """Calcule l'effet d'aspiration (DRS/Slipstream) dans `[0, 1]` derrière un rival en 1v1."""
        if chaser.v < 12.0:
            return 0.0
        rel = self._compute_relative_pose(chaser, leader)
        rel_x, rel_y = float(rel[0]), float(rel[1])
        if 3.0 < rel_x < 32.0 and abs(rel_y) < 3.4:
            lon_factor = 1.0 - (rel_x - 3.0) / 29.0
            lat_factor = 1.0 - abs(rel_y) / 3.4
            return float(np.clip(lon_factor * lat_factor * 1.35, 0.0, 1.0))
        return 0.0

    def step_duel(
        self,
        ego_action: np.ndarray,
        opponent_action: np.ndarray | None = None,
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, np.ndarray],
        float,
        float,
        bool,
        bool,
        Dict[str, Any],
    ]:
        """Exécute un pas simultané 1v1 pour la voiture Ego et la voiture Rivale avec aspiration."""
        act_ego = np.clip(np.asarray(ego_action, dtype=np.float32).flatten(), -1.0, 1.0)
        steer_cmd = float(act_ego[0])

        # Calcul de l'aspiration (slipstream) mutuelle en mode 1v1
        if self.enable_opponent:
            self.ego_slipstream = self._compute_slipstream_factor(self.physics.state, self.opponent_physics.state)
            self.opp_slipstream = self._compute_slipstream_factor(self.opponent_physics.state, self.physics.state)
        else:
            self.ego_slipstream = 0.0
            self.opp_slipstream = 0.0

        # 1. Intégration physique Ego
        state = self.physics.step(act_ego, slipstream_boost=self.ego_slipstream)
        self.step_count += 1
        if self.render_mode is not None:
            self.trajectory_history.append((state.x, state.y))
            if len(self.trajectory_history) > 450:
                self.trajectory_history.pop(0)
            if state.is_drifting:
                c, s = np.cos(state.yaw), np.sin(state.yaw)
                rx, ry = state.x - 1.5 * c, state.y - 1.5 * s
                self.skid_marks.append((rx - 0.75 * s, ry + 0.75 * c))
                self.skid_marks.append((rx + 0.75 * s, ry - 0.75 * c))
                if len(self.skid_marks) > 900:
                    self.skid_marks = self.skid_marks[-900:]

        # 2. Intégration physique Rival (si actif)
        if self.enable_opponent:
            act_opp = (
                np.clip(np.asarray(opponent_action, dtype=np.float32).flatten(), -1.0, 1.0)
                if opponent_action is not None
                else np.zeros(2, dtype=np.float32)
            )
            opp_state = self.opponent_physics.step(act_opp, slipstream_boost=self.opp_slipstream)
            self.opp_last_action = act_opp
            if self.render_mode is not None:
                self.opp_trajectory_history.append((opp_state.x, opp_state.y))
                if len(self.opp_trajectory_history) > 450:
                    self.opp_trajectory_history.pop(0)
                if opp_state.is_drifting:
                    c, s = np.cos(opp_state.yaw), np.sin(opp_state.yaw)
                    rx, ry = opp_state.x - 1.5 * c, opp_state.y - 1.5 * s
                    self.skid_marks.append((rx - 0.75 * s, ry + 0.75 * c))
                    self.skid_marks.append((rx + 0.75 * s, ry - 0.75 * c))

        # 3. Résolution des collisions roue-contre-roue
        collision = self._resolve_car_collision()
        self.last_collision = collision

        # 4. Projection Frenet Ego & Rival
        track_info = self.track.project_pose(state.x, state.y, state.yaw)
        self.last_track_info = track_info
        progress_ds = self._compute_progress_ds(track_info.s, self.prev_s)
        self.prev_s = track_info.s
        self.ego_total_s += progress_ds
        self.ego_laps = int(max(0.0, self.ego_total_s) // self.track.total_length)

        opp_progress_ds = 0.0
        if self.enable_opponent:
            ost = self.opponent_physics.state
            self.opp_track_info = self.track.project_pose(ost.x, ost.y, ost.yaw)
            opp_progress_ds = self._compute_progress_ds(self.opp_track_info.s, self.opp_prev_s)
            self.opp_prev_s = self.opp_track_info.s
            self.opp_total_s += opp_progress_ds
            self.opp_laps = int(max(0.0, self.opp_total_s) // self.track.total_length)

            # Freinage gravier / recentrage fluide pour le rival s'il sort de piste
            if abs(self.opp_track_info.lateral_error) > self.track.half_width + 0.8:
                ost.v = max(4.0, ost.v * 0.90)
            if abs(self.opp_track_info.lateral_error) > self.track.half_width + 2.4:
                rx, ry, ryaw, _ = self.track.sample_pose(self.opp_track_info.s)
                self.opponent_physics.reset(x=rx, y=ry, yaw=ryaw, v=max(6.0, ost.v * 0.65))

        # 5. Critères de sortie de piste, contresens & immobilisation
        max_allowed_lat = self.track.half_width + 0.95
        off_track = bool(abs(track_info.lateral_error) > max_allowed_lat)
        wrong_way = bool(abs(track_info.heading_error) > 0.80 * np.pi)
        v_proj = float(state.v * np.cos(track_info.heading_error))
        if v_proj < 1.5:
            self.stuck_steps += 1
        else:
            self.stuck_steps = 0
        is_stuck = bool(self.stuck_steps >= 60)

        # En mode spectacle (`race_mode=True`), sortie dans l'herbe = ralentissement gravier sans couper la course !
        if self.race_mode and (off_track or wrong_way):
            state.v = max(4.0, state.v * 0.88)
            if abs(track_info.lateral_error) > self.track.half_width + 2.4 or wrong_way:
                rx, ry, ryaw, _ = self.track.sample_pose(track_info.s)
                self.physics.reset(x=rx, y=ry, yaw=ryaw, v=max(6.0, state.v * 0.65))

        # 6. Système de Récompense SOTA (inspiré Gran Turismo Sophy — Nature 2022 & CAPS)
        # 6a. Progression pure sur la spline (cœur du temps au tour)
        r_progress = 2.2 * float(progress_ds)

        # 6b. Pression de vitesse : bonus haute vitesse + pénalité anti-traînage ("lazy survival")
        speed_ratio = v_proj / self.vehicle_params.max_speed
        r_speed = 0.20 * float(speed_ratio)
        if v_proj < 5.0:
            r_speed -= 0.25 * float(1.0 - max(0.0, v_proj) / 5.0)

        # 6c. Bonus de relance en sortie de virage (accélération franche quand la courbe s'ouvre)
        curv_now = abs(track_info.curvature)
        curv_near = abs(track_info.curvatures_ahead[0])
        curv_mid = abs(track_info.curvatures_ahead[1])
        is_corner_exit = (curv_now > 0.012 or curv_near > 0.012) and (curv_mid < curv_near * 0.92)
        if is_corner_exit and act_ego[1] > 0.25 and v_proj > 12.0:
            r_corner_exit = 0.30 * float(speed_ratio) * float(act_ego[1])
        else:
            r_corner_exit = 0.0

        # 6d. Barrière souple de bord de piste (GT Sophy) : ZERO pénalité sur les 72% centraux de l'asphalte
        # -> permet à l'agent de découvrir la vraie trajectoire de course (extérieur -> corde -> extérieur) !
        lat_ratio = abs(track_info.lateral_error) / max(self.track.half_width, 1e-4)
        edge_excess = max(0.0, lat_ratio - 0.72)
        r_lateral = -1.6 * float(edge_excess**2)

        # 6e. Lissage d'actions CAPS (direction + gaz/frein pour éviter le bang-bang)
        steer_jerk = steer_cmd - self.prev_steer_cmd
        long_jerk = float(act_ego[1]) - self.prev_long_cmd
        r_smooth = -0.08 * float(steer_jerk**2) - 0.03 * float(long_jerk**2)

        # 6f. Drift maîtrisé en courbe vs perte de contrôle
        if state.slip_ratio > 1.25:
            r_drift = -0.35 * float(state.slip_ratio - 1.25)
        elif state.is_drifting and curv_now > 0.022 and abs(track_info.heading_error) < 0.70:
            r_drift = 0.10
        else:
            r_drift = 0.0

        # 6g. Combat 1v1 SOTA (GT Sophy Passing + Proximity Safety Margin + Crash Terminal)
        r_overtake = 0.0
        r_collision = 0.0
        if self.enable_opponent:
            new_gap = self.ego_total_s - self.opp_total_s
            if collision:
                r_collision = -30.0
            else:
                # Champ de proximité préventif (avertit l'agent AVANT le crash pour qu'il déboîte)
                rel_opp = self._compute_relative_pose(state, self.opponent_physics.state)
                dist_opp = float(np.hypot(rel_opp[0], rel_opp[1]))
                if dist_opp < 5.2 and abs(rel_opp[1]) < 2.6:
                    r_collision = -0.65 * float((5.2 - dist_opp) / 5.2)

                # Milestone de dépassement propre + signal dense dans la fenêtre de combat (|gap| < 35m)
                if self.prev_rel_s_gap < 0.0 and new_gap >= 0.0:
                    r_overtake += 20.0
                if abs(new_gap) < 35.0:
                    r_overtake += 0.55 * float(progress_ds - opp_progress_ds)
                if self.ego_slipstream > 0.25:
                    r_overtake += 0.12 * self.ego_slipstream
            self.prev_rel_s_gap = new_gap

        reward = (
            r_progress
            + r_speed
            + r_corner_exit
            + r_lateral
            + r_smooth
            + r_drift
            + r_overtake
            + r_collision
        )
        opp_reward = 2.2 * float(opp_progress_ds) - (30.0 if collision else 0.0)

        terminated = False
        if (off_track or wrong_way or collision or is_stuck) and not self.race_mode:
            if collision:
                reward = -30.0
            elif is_stuck:
                reward = -15.0
            else:
                reward = -25.0
            terminated = True

        truncated = bool(self.step_count >= self.max_episode_steps)
        self.prev_steer_cmd = steer_cmd
        self.prev_long_cmd = float(act_ego[1])
        self.last_action = act_ego

        ego_obs = self._get_obs()
        opp_obs = self.get_opponent_obs() if self.enable_opponent else ego_obs

        reward_terms = {
            "r_progress": r_progress,
            "r_speed": r_speed,
            "r_corner_exit": r_corner_exit,
            "r_lateral": r_lateral,
            "r_smooth": r_smooth,
            "r_drift": r_drift,
            "r_overtake": r_overtake,
            "r_collision": r_collision,
        }
        info = self._get_info(
            progress_ds=progress_ds,
            off_track=off_track or wrong_way,
            reward_terms=reward_terms,
        )

        if self.render_mode == "human":
            self.render()

        return ego_obs, opp_obs, float(reward), float(opp_reward), terminated, truncated, info

    def _get_obs(self) -> Dict[str, np.ndarray]:
        """Construit le dictionnaire d'observation `{"image": ..., "state": ...}` pour Ego."""
        raw_state = self.get_raw_state_vector()
        norm_state = np.clip(raw_state / self.state_scales, -10.0, 10.0).astype(np.float32)

        ego_img = self._render_egocentric_camera(for_opponent=False)
        self.last_ego_image = ego_img

        return {
            "image": ego_img,
            "state": norm_state,
        }

    def get_opponent_obs(self) -> Dict[str, np.ndarray]:
        """Construit l'observation `{"image": ..., "state": ...}` du point de vue de la voiture rivale."""
        if not self.enable_opponent or self.opp_track_info is None:
            return self._get_obs()

        ost = self.opponent_physics.state
        oti = self.opp_track_info
        base_raw = np.array(
            [
                ost.v,
                ost.yaw_rate,
                oti.lateral_error,
                oti.heading_error,
                oti.curvatures_ahead[0],
                oti.curvatures_ahead[1],
                oti.curvatures_ahead[2],
            ],
            dtype=np.float32,
        )
        rel_ego = self._compute_relative_pose(ost, self.physics.state)
        raw_opp = np.concatenate([base_raw, rel_ego])
        norm_opp = np.clip(raw_opp / self.state_scales, -10.0, 10.0).astype(np.float32)

        opp_img = self._render_egocentric_camera(for_opponent=True)
        self.last_opp_image = opp_img
        return {
            "image": opp_img,
            "state": norm_opp,
        }

    def get_raw_state_vector(self) -> np.ndarray:
        """Retourne le vecteur d'état physique non-normalisé (7D en solo, 11D avec rival)."""
        assert self.last_track_info is not None
        st = self.physics.state
        ti = self.last_track_info
        base = np.array(
            [
                st.v,
                st.yaw_rate,
                ti.lateral_error,
                ti.heading_error,
                ti.curvatures_ahead[0],
                ti.curvatures_ahead[1],
                ti.curvatures_ahead[2],
            ],
            dtype=np.float32,
        )
        if not self.enable_opponent:
            return base

        rel_opp = self._compute_relative_pose(st, self.opponent_physics.state)
        return np.concatenate([base, rel_opp]).astype(np.float32)

    def _get_info(
        self,
        progress_ds: float,
        off_track: bool,
        reward_terms: Dict[str, float],
    ) -> Dict[str, Any]:
        assert self.last_track_info is not None
        st = self.physics.state
        ti = self.last_track_info
        info: Dict[str, Any] = {
            "x": st.x,
            "y": st.y,
            "yaw": st.yaw,
            "speed": st.v,
            "yaw_rate": st.yaw_rate,
            "steer_angle": st.steer_angle,
            "slip_angle": st.slip_angle,
            "slip_ratio": st.slip_ratio,
            "is_drifting": st.is_drifting,
            "s": ti.s,
            "ego_total_s": self.ego_total_s,
            "ego_laps": self.ego_laps,
            "progress_ds": progress_ds,
            "lateral_error": ti.lateral_error,
            "heading_error": ti.heading_error,
            "curvature": ti.curvature,
            "curvatures_ahead": ti.curvatures_ahead,
            "off_track": off_track,
            "collision": self.last_collision,
            "raw_state": self.get_raw_state_vector(),
            "reward_terms": reward_terms,
        }
        if self.enable_opponent:
            ost = self.opponent_physics.state
            rel_opp = self._compute_relative_pose(st, ost)
            gap_m = self.ego_total_s - self.opp_total_s
            info.update(
                {
                    "opp_x": ost.x,
                    "opp_y": ost.y,
                    "opp_yaw": ost.yaw,
                    "opp_speed": ost.v,
                    "opp_is_drifting": ost.is_drifting,
                    "opp_total_s": self.opp_total_s,
                    "opp_laps": self.opp_laps,
                    "opp_rel_x": float(rel_opp[0]),
                    "opp_rel_y": float(rel_opp[1]),
                    "opp_rel_vx": float(rel_opp[2]),
                    "opp_rel_vy": float(rel_opp[3]),
                    "race_gap_m": float(gap_m),
                    "ego_rank": 1 if gap_m >= 0.0 else 2,
                }
            )
        return info

    def _draw_car_on_ego_patch(
        self,
        patch: np.ndarray,
        u_center: float,
        v_center: float,
        rel_yaw: float,
        s_cam: float,
        body_color: Tuple[int, int, int],
        accent_color: Tuple[int, int, int],
        is_drifting: bool = False,
    ) -> None:
        """Dessine une voiture orientée de `rel_yaw` dans l'image égocentrique `64x64`."""
        hw = 0.5 * (self.vehicle_params.width / s_cam)
        hl = 0.5 * (self.vehicle_params.length / s_cam)

        # Dans le patch : l'axe avant (rel_yaw=0) pointe vers le HAUT (dv < 0)
        # et l'axe droit pointe vers la DROITE (du > 0)
        corners_local = np.array(
            [
                [-hw, -hl],
                [+hw, -hl],
                [+hw, +hl],
                [-hw, +hl],
            ],
            dtype=np.float64,
        )
        # Si rel_yaw > 0 (tourné vers la gauche), le nez bascule vers la gauche (du < 0)
        c, s = np.cos(rel_yaw), np.sin(rel_yaw)
        rot_img = np.array([[c, s], [-s, c]], dtype=np.float64)
        pts = (corners_local @ rot_img.T + np.array([u_center, v_center])).astype(np.int32)

        if is_drifting:
            # Halo de fumée blanche/grise sous les pneus arrière lors d'un drift
            rear_u = int(round(u_center + hl * 0.75 * s))
            rear_v = int(round(v_center + hl * 0.75 * c))
            cv2.circle(patch, (rear_u, rear_v), max(3, int(hw * 1.1)), (210, 215, 220), -1)

        cv2.fillConvexPoly(patch, pts, body_color, lineType=cv2.LINE_AA)
        cv2.polylines(patch, [pts], isClosed=True, color=accent_color, thickness=1, lineType=cv2.LINE_AA)

    def _render_egocentric_camera(self, for_opponent: bool = False) -> np.ndarray:
        """Extrait l'image (64, 64, 3) égocentrique orientée selon `yaw` (et affiche le rival)."""
        st = self.opponent_physics.state if for_opponent else self.physics.state
        other_st = self.physics.state if for_opponent else self.opponent_physics.state

        size = self.camera_size
        s_cam = self.camera_fov_meters / float(size)
        ppm = self.track.ppm

        u_car = 0.5 * size
        v_car = 0.8125 * size  # 52.0 pour size=64

        cos_y = np.cos(st.yaw)
        sin_y = np.sin(st.yaw)

        car_px = self.track.world_to_pixel(np.array([st.x, st.y], dtype=np.float64))
        px_car, py_car = float(car_px[0]), float(car_px[1])

        dpx_du = ppm * s_cam * sin_y
        dpx_dv = -ppm * s_cam * cos_y
        dpy_du = ppm * s_cam * cos_y
        dpy_dv = ppm * s_cam * sin_y

        px_0 = px_car - u_car * dpx_du - v_car * dpx_dv
        py_0 = py_car - u_car * dpy_du - v_car * dpy_dv

        m_inv = np.array(
            [
                [dpx_du, dpx_dv, px_0],
                [dpy_du, dpy_dv, py_0],
            ],
            dtype=np.float32,
        )

        ego_patch = cv2.warpAffine(
            self.track.map_surface_rgb,
            m_inv,
            (size, size),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(36, 108, 46),
        )

        # Si le mode 1v1 est actif, dessiner l'autre voiture dans la vue caméra 64x64
        if self.enable_opponent:
            rel_pose = self._compute_relative_pose(st, other_st)
            rel_forward_m = float(rel_pose[0])
            rel_left_m = float(rel_pose[1])

            u_other = u_car - (rel_left_m / s_cam)
            v_other = v_car - (rel_forward_m / s_cam)
            if -10.0 <= u_other <= size + 10.0 and -10.0 <= v_other <= size + 10.0:
                rel_yaw = float(wrap_angle(other_st.yaw - st.yaw))
                other_body = (235, 45, 45) if for_opponent else (35, 150, 250)
                other_accent = (255, 230, 180) if for_opponent else (255, 225, 40)
                self._draw_car_on_ego_patch(
                    ego_patch,
                    u_other,
                    v_other,
                    rel_yaw=rel_yaw,
                    s_cam=s_cam,
                    body_color=other_body,
                    accent_color=other_accent,
                    is_drifting=other_st.is_drifting,
                )

        # Dessin de la voiture porteuse de la caméra en bas au centre
        own_body = (35, 150, 250) if for_opponent else (235, 45, 45)
        own_accent = (255, 225, 40) if for_opponent else (255, 240, 240)
        self._draw_car_on_ego_patch(
            ego_patch,
            u_car,
            v_car,
            rel_yaw=-0.45 * st.slip_angle,  # Visualise l'angle de dérive du châssis !
            s_cam=s_cam,
            body_color=own_body,
            accent_color=own_accent,
            is_drifting=st.is_drifting,
        )
        return ego_patch

    def _draw_world_car(
        self,
        canvas: np.ndarray,
        state: VehicleState,
        body_color: Tuple[int, int, int],
        outline_color: Tuple[int, int, int],
        label: str | None = None,
        long_cmd: float = 0.0,
        slipstream: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        hl = 0.5 * self.vehicle_params.length
        hw = 0.5 * self.vehicle_params.width
        c, s = np.cos(state.yaw), np.sin(state.yaw)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        pos = np.array([state.x, state.y], dtype=np.float64)
        eff_ppm = self.track.ppm * scale

        def _to_px(local_pts: np.ndarray) -> np.ndarray:
            return (self.track.world_to_pixel(local_pts @ rot.T + pos) * scale).astype(np.int32)

        # Filets d'air cyan en mode Aspiration (Slipstream / DRS)
        if slipstream > 0.25:
            for side in (-1.0, 1.0):
                stream_pts = _to_px(np.array([[hl + 0.5, side * hw * 1.1], [-hl - 3.5, side * hw * 1.35]]))
                cv2.line(canvas, tuple(stream_pts[0]), tuple(stream_pts[1]), (80, 245, 255), 2, cv2.LINE_AA)

        # Fumée de pneus en drift
        if state.is_drifting:
            for side in (-0.8, 0.8):
                smoke_pt = _to_px(np.array([[-hl * 0.95, side * hw * 0.75]]))[0]
                cv2.circle(canvas, tuple(smoke_pt), max(2, int(1.25 * eff_ppm)), (225, 228, 232), -1)

        # Flamme d'échappement à pleine accélération
        if long_cmd > 0.75 and state.v > 8.0:
            flame = _to_px(np.array([[-hl, -0.35], [-hl - 2.1, 0.0], [-hl, 0.35]]))
            cv2.fillConvexPoly(canvas, flame, (255, 165, 30), lineType=cv2.LINE_AA)

        # Carrosserie principale + cockpit sombre + aileron arrière
        corners_px = _to_px(np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]]))
        cv2.fillConvexPoly(canvas, corners_px, body_color, lineType=cv2.LINE_AA)
        cv2.polylines(canvas, [corners_px], isClosed=True, color=outline_color, thickness=1, lineType=cv2.LINE_AA)

        cockpit_px = _to_px(np.array([[hl * 0.35, hw * 0.58], [hl * 0.35, -hw * 0.58], [-hl * 0.45, -hw * 0.52], [-hl * 0.45, hw * 0.52]]))
        cv2.fillConvexPoly(canvas, cockpit_px, (22, 26, 36), lineType=cv2.LINE_AA)

        wing_px = _to_px(np.array([[-hl * 0.85, hw * 1.08], [-hl * 0.85, -hw * 1.08], [-hl * 1.05, -hw * 1.08], [-hl * 1.05, hw * 1.08]]))
        cv2.fillConvexPoly(canvas, wing_px, (30, 30, 35), lineType=cv2.LINE_AA)

        # Feux stop rouges vifs lors d'un freinage appuyé
        if long_cmd < -0.25:
            for side in (-0.75, 0.75):
                brk_pt = _to_px(np.array([[-hl * 0.98, side * hw]]))[0]
                cv2.circle(canvas, tuple(brk_pt), max(2, int(0.45 * eff_ppm)), (255, 30, 30), -1)

        # Flèche de vecteur vitesse
        v_angle = state.yaw + state.slip_angle
        nose_world = np.array(
            [[state.x, state.y], [state.x + 4.8 * np.cos(v_angle), state.y + 4.8 * np.sin(v_angle)]]
        )
        nose_px = (self.track.world_to_pixel(nose_world) * scale).astype(np.int32)
        cv2.arrowedLine(
            canvas,
            tuple(nose_px[0]),
            tuple(nose_px[1]),
            color=(255, 235, 60),
            thickness=1,
            tipLength=0.35,
        )

        if label:
            pt_px = (self.track.world_to_pixel(np.array([[state.x, state.y]]))[0] * scale).astype(np.int32)
            cv2.putText(
                canvas,
                label,
                (int(pt_px[0]) - 10, int(pt_px[1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                outline_color,
                1,
                cv2.LINE_AA,
            )

    def render_global_view(self, target_height: int = 560) -> np.ndarray:
        """Rend la vue globale du circuit (optimisé 20x via cache redimensionné — zéro resize par frame !)."""
        if self._cached_global_base is None or self._cached_global_height != target_height:
            h, w = self.track.map_surface_rgb.shape[:2]
            scale = target_height / float(h)
            target_width = int(round(w * scale))
            self._cached_global_base = cv2.resize(
                self.track.map_surface_rgb,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
            self._cached_global_height = target_height
            self._cached_global_scale = scale
            self._cached_skid_count = 0

        scale = self._cached_global_scale
        eff_ppm = self.track.ppm * scale

        # Dessin incrémental des nouvelles traces de gomme directement sur la carte en cache (O(1) par frame !)
        if len(self.skid_marks) > self._cached_skid_count:
            new_skids = self.skid_marks[self._cached_skid_count :]
            skid_px = (self.track.world_to_pixel(np.array(new_skids)) * scale).astype(np.int32)
            rad = max(1, int(0.32 * eff_ppm))
            for pt in skid_px:
                cv2.circle(self._cached_global_base, tuple(pt), rad, (30, 32, 35), -1)
            self._cached_skid_count = len(self.skid_marks)

        canvas = self._cached_global_base.copy()

        # Trace de trajectoire Rival (Bleu/Cyan)
        if self.enable_opponent and len(self.opp_trajectory_history) >= 2:
            otraj_px = (self.track.world_to_pixel(np.array(self.opp_trajectory_history)) * scale).astype(np.int32)
            cv2.polylines(
                canvas,
                [otraj_px],
                isClosed=False,
                color=(50, 185, 255),
                thickness=max(1, int(0.28 * eff_ppm)),
                lineType=cv2.LINE_AA,
            )

        # Trace de trajectoire Ego (Rouge/Orange vif)
        if len(self.trajectory_history) >= 2:
            traj_px = (self.track.world_to_pixel(np.array(self.trajectory_history)) * scale).astype(np.int32)
            cv2.polylines(
                canvas,
                [traj_px],
                isClosed=False,
                color=(255, 95, 65),
                thickness=max(1, int(0.28 * eff_ppm)),
                lineType=cv2.LINE_AA,
            )

        if self.enable_opponent:
            self._draw_world_car(
                canvas,
                self.opponent_physics.state,
                body_color=(35, 145, 250),
                outline_color=(255, 225, 45),
                label="C2",
                long_cmd=float(self.opp_last_action[1]),
                slipstream=self.opp_slipstream,
                scale=scale,
            )

        self._draw_world_car(
            canvas,
            self.physics.state,
            body_color=(235, 45, 45),
            outline_color=(255, 245, 245),
            label="C1" if self.enable_opponent else None,
            long_cmd=float(self.last_action[1]),
            slipstream=self.ego_slipstream,
            scale=scale,
        )
        return canvas

    def render_dashboard_rgb(self, height: int = 540) -> np.ndarray:
        """Assemble un tableau de bord RGB complet (vue globale + caméra 64x64 + télémétrie)."""
        global_img = self.render_global_view(target_height=height)
        panel_w = 320
        panel = np.full((height, panel_w, 3), 24, dtype=np.uint8)

        cam_disp_size = 216
        cam_up = cv2.resize(
            self.last_ego_image,
            (cam_disp_size, cam_disp_size),
            interpolation=cv2.INTER_NEAREST,
        )
        x0 = (panel_w - cam_disp_size) // 2
        y0 = 38
        panel[y0 : y0 + cam_disp_size, x0 : x0 + cam_disp_size] = cam_up
        border_col = (255, 140, 40) if self.physics.state.is_drifting else (180, 185, 195)
        cv2.rectangle(
            panel,
            (x0 - 2, y0 - 2),
            (x0 + cam_disp_size + 2, y0 + cam_disp_size + 2),
            border_col,
            2,
        )

        cv2.putText(
            panel,
            f"EGO CAMERA (64x64) [{self.difficulty.upper()}]",
            (24, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )

        st = self.physics.state
        ti = self.last_track_info
        lat_err = ti.lateral_error if ti is not None else 0.0
        head_err = np.rad2deg(ti.heading_error) if ti is not None else 0.0
        curv = ti.curvatures_ahead[0] if ti is not None else 0.0

        lines = [
            f"Step        : {self.step_count:4d} | Lap: {self.ego_laps + 1}",
            f"Speed       : {st.v:5.1f} m/s ({st.v * 3.6:5.1f} km/h)",
            f"Steer Angle : {np.rad2deg(st.steer_angle):+5.1f} deg",
            f"Slip / Drift: {st.slip_ratio:4.2f} {'[DRIFT!]' if st.is_drifting else ''}",
            f"Lateral Err : {lat_err:+5.2f} m",
            f"Heading Err : {head_err:+5.1f} deg",
            f"Curvature 6m: {curv:+6.3f} 1/m",
        ]
        if self.enable_opponent:
            gap = self.ego_total_s - self.opp_total_s
            rank_str = "P1 (LEADER)" if gap >= 0 else "P2 (CHASER)"
            lines.append(f"Race Status : {rank_str} ({gap:+.1f}m)")

        ty = y0 + cam_disp_size + 32
        for line in lines:
            col = (255, 175, 60) if "[DRIFT!]" in line else (215, 225, 235)
            cv2.putText(
                panel,
                line,
                (18, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                col,
                1,
                cv2.LINE_AA,
            )
            ty += 26

        return np.hstack([global_img, panel])

    def render(self) -> np.ndarray | None:
        """Rendu selon `render_mode` : `"rgb_array"` (headless) ou `"human"` (Pygame)."""
        dashboard = self.render_dashboard_rgb(height=540)
        if self.render_mode == "rgb_array":
            return dashboard

        if self.render_mode == "human":
            import pygame

            h, w, _ = dashboard.shape
            if self._pygame_screen is None:
                pygame.init()
                pygame.display.set_caption("Autonomous Car Lab - Dynamic Racing Simulator")
                self._pygame_screen = pygame.display.set_mode((w, h))
                self._pygame_clock = pygame.time.Clock()

            pygame.event.pump()
            surface = pygame.surfarray.make_surface(np.transpose(dashboard, (1, 0, 2)))
            self._pygame_screen.blit(surface, (0, 0))
            pygame.display.flip()
            self._pygame_clock.tick(self.metadata["render_fps"])
            return None

        return None

    def close(self) -> None:
        if self._pygame_screen is not None:
            import pygame

            pygame.quit()
            self._pygame_screen = None
            self._pygame_clock = None
