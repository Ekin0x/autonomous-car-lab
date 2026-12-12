"""Contrôleur de suivi de trajectoire Stanley ("Standard" & "Aggressive" avec dépassement 1v1).

Fonctionnalités :
- Mode `"aggressive"` (activé par défaut) adapté à la physique nerveuse :
  * Vitesse de pointe élevée en ligne droite (jusqu'à 34 m/s ~ 122 km/h),
  * Freinage tardif avant les épingles basé sur la courbure lointaine `curvature_ahead_3`,
  * Réaccélération précoce dès la sortie de virage (`|curv_2| < |curv_1|`),
  * Amortissement actif de lacet / contre-braquage lorsque le train arrière dérive,
  * Logique de dépassement automatique (`overtake_offset`) lorsqu'un rival plus lent est détecté
    devant dans le vecteur `"state"` 11D (`[opp_rel_x, opp_rel_y, opp_rel_vx, opp_rel_vy]`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal

import numpy as np

from src.env.car_env import AutonomousCarEnv


@dataclass
class StanleyParams:
    """Hyperparamètres du contrôleur Stanley et du planificateur de vitesse/dépassement."""

    k_e: float = 2.8                # Gain d'erreur latérale [1/s]
    k_s: float = 1.8                # Amortissement basse vitesse [m/s]
    k_h: float = 1.15               # Gain d'erreur de cap [-]
    k_ff: float = 0.92              # Gain d'anticipation de courbure (feedforward) [-]
    k_yaw_damp: float = 0.08        # Contre-braquage stabilisateur sur la vitesse de lacet [s]
    wheelbase: float = 2.55         # Empattement L [m]
    max_steer: float = 0.62         # Angle de braquage max [rad]

    # Mode de pilotage ("aggressive" ou "standard")
    aggressive: bool = True
    v_max_target: float = 42.0      # Vitesse cible en ligne droite [m/s] (~151 km/h)
    v_min_target: float = 10.5      # Vitesse minimale en épingle serrée [m/s]
    a_lat_comfort: float = 13.8     # Accélération centripète cible en virage [m/s^2]

    # Gains du régulateur PI longitudinal
    kp_speed: float = 0.65
    ki_speed: float = 0.05
    dt: float = 0.05


class StanleyController:
    """Contrôleur déterministe Stanley + PI avec mode agressif et évitement/dépassement 1v1."""

    def __init__(
        self,
        params: StanleyParams | None = None,
        mode: Literal["aggressive", "standard"] = "aggressive",
    ) -> None:
        if params is not None:
            self.params = params
        elif mode == "standard":
            self.params = StanleyParams(
                aggressive=False,
                v_max_target=33.0,
                v_min_target=9.0,
                a_lat_comfort=10.5,
                k_e=2.5,
            )
        else:
            self.params = StanleyParams(aggressive=True)

        self._integral_speed_error: float = 0.0
        self._target_lat_offset: float = 0.0

    def reset(self) -> None:
        """Réinitialise l'intégrateur PI et l'offset latéral de dépassement."""
        self._integral_speed_error = 0.0
        self._target_lat_offset = 0.0

    def _compute_overtake_offset(
        self,
        lateral_error: float,
        curv_1: float,
        opp_rel: tuple[float, float, float, float] | None,
    ) -> float:
        """Calcule un décalage latéral cible [m] franc sur piste large pour doubler un rival."""
        p = self.params
        # Prise de corde à l'intérieur des virages en mode agressif
        apex_offset = float(np.clip(22.0 * curv_1, -1.8, 1.8)) if p.aggressive else 0.0

        if opp_rel is None:
            self._target_lat_offset = 0.82 * self._target_lat_offset + 0.18 * apex_offset
            return self._target_lat_offset

        rel_x, rel_y, rel_vx, _ = opp_rel
        # Tactique F1 : rester dans l'aspiration entre 18m et 32m, puis déboîter franchement sous 18m pour doubler !
        if 18.0 <= rel_x < 34.0 and abs(rel_y) < 4.5 and p.aggressive:
            # S'aligner derrière le rival pour capter l'aspiration (slipstream)
            rival_global_lat = float(np.clip(lateral_error + rel_y, -4.5, 4.5))
            self._target_lat_offset = 0.70 * self._target_lat_offset + 0.30 * rival_global_lat
        elif -4.0 < rel_x < 18.0 and abs(rel_y) < 4.0 and rel_vx < 7.0:
            # Déboîtement franc du côté le plus ouvert de la piste pour le dépassement !
            rival_global_lat = lateral_error + rel_y
            if rival_global_lat >= 0.0:
                desired_offset = rival_global_lat - 4.6
            else:
                desired_offset = rival_global_lat + 4.6
            desired_offset = float(np.clip(desired_offset, -5.2, 5.2))
            self._target_lat_offset = 0.55 * self._target_lat_offset + 0.45 * desired_offset
        else:
            self._target_lat_offset = 0.85 * self._target_lat_offset + 0.15 * apex_offset

        return self._target_lat_offset

    def compute_action_from_raw(
        self,
        v: float,
        lateral_error: float,
        heading_error: float,
        curvatures_ahead: tuple[float, float, float],
        yaw_rate: float = 0.0,
        opp_rel: tuple[float, float, float, float] | None = None,
    ) -> np.ndarray:
        """Calcule `[steer_cmd, throttle_brake_cmd]` dans `[-1, 1]^2`."""
        p = self.params
        c1, c2, c3 = curvatures_ahead

        # 1. Décalage latéral de trajectoire (corde / dépassement d'un rival)
        lat_offset = self._compute_overtake_offset(lateral_error, c1, opp_rel)
        effective_lat_error = lateral_error - lat_offset

        # 2. Loi de braquage Stanley + anticipation de courbure + amortissement de dérive
        heading_term = -p.k_h * heading_error
        crosstrack_term = np.arctan2(-p.k_e * effective_lat_error, p.k_s + max(0.0, v))
        k_lookahead = 0.65 * c1 + 0.35 * c2
        feedforward_term = p.k_ff * np.arctan(p.wheelbase * k_lookahead)

        # Terme d'amortissement de vitesse de lacet par rapport à la rotation cinématique attendue
        expected_yr = v * c1
        yaw_damp_term = -p.k_yaw_damp * (yaw_rate - expected_yr)

        delta_rad = heading_term + crosstrack_term + feedforward_term + yaw_damp_term
        steer_cmd = float(np.clip(delta_rad / p.max_steer, -1.0, 1.0))

        # 3. Planification de vitesse longitudinale (freinage tardif sur c3 & relance en sortie)
        if p.aggressive:
            # Freinage tardif : pondère fortement la courbure proche/moyenne et surveille les épingles en c3
            effective_curv = max(abs(c1), 0.92 * abs(c2), 0.72 * abs(c3), 1e-4)
            v_curve_limit = float(np.sqrt(p.a_lat_comfort / effective_curv))

            # Boost de sortie de virage : quand l'horizon s'ouvre (|c2| < |c1| et |c3| faible)
            if abs(c2) < 0.80 * abs(c1) and abs(c3) < 0.025:
                v_curve_limit *= 1.18
        else:
            effective_curv = max(abs(c1), abs(c2), abs(c3), 1e-4)
            v_curve_limit = float(np.sqrt(p.a_lat_comfort / effective_curv))

        lat_penalty_factor = max(0.68, 1.0 - 0.09 * abs(effective_lat_error))
        v_target = float(np.clip(v_curve_limit * lat_penalty_factor, p.v_min_target, p.v_max_target))

        # 4. Régulateur PI longitudinal nerveux
        v_err = v_target - v
        self._integral_speed_error = float(
            np.clip(self._integral_speed_error + v_err * p.dt, -4.0, 4.0)
        )
        raw_long = p.kp_speed * v_err + p.ki_speed * self._integral_speed_error
        if p.aggressive and v_err > 2.5 and abs(steer_cmd) < 0.45:
            raw_long = max(raw_long, 0.95)  # Plein gaz franc en relance
        throttle_brake_cmd = float(np.clip(raw_long, -1.0, 1.0))

        return np.array([steer_cmd, throttle_brake_cmd], dtype=np.float32)

    def predict(
        self,
        observation: Dict[str, np.ndarray] | np.ndarray,
        deterministic: bool = True,
    ) -> tuple[np.ndarray, None]:
        """Interface compatible Stable-Baselines3 `model.predict(obs)` (7D solo ou 11D duel)."""
        del deterministic
        if isinstance(observation, dict):
            state_norm = np.asarray(observation["state"], dtype=np.float32)
        else:
            state_norm = np.asarray(observation, dtype=np.float32)

        base_scales = AutonomousCarEnv.STATE_SCALES
        raw_base = state_norm[:7] * base_scales
        v = float(raw_base[0])
        yaw_rate = float(raw_base[1])
        lat_err = float(raw_base[2])
        head_err = float(raw_base[3])
        c1, c2, c3 = float(raw_base[4]), float(raw_base[5]), float(raw_base[6])

        opp_rel = None
        if state_norm.shape[0] >= 11:
            raw_opp = state_norm[7:11] * AutonomousCarEnv.OPPONENT_SCALES
            opp_rel = (float(raw_opp[0]), float(raw_opp[1]), float(raw_opp[2]), float(raw_opp[3]))

        action = self.compute_action_from_raw(
            v=v,
            lateral_error=lat_err,
            heading_error=head_err,
            curvatures_ahead=(c1, c2, c3),
            yaw_rate=yaw_rate,
            opp_rel=opp_rel,
        )
        return action, None
