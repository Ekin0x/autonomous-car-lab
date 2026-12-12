"""Modèle physique bicyclette dynamique "nerveux" avec gestion de la glisse / drift (EECS 461+).

Implémente :
- Une dynamique longitudinale vive (accélération franche, vitesse de pointe élevée, freinage mordant,
  traînée aérodynamique et résistance au roulement).
- Une dynamique latérale avec angle de dérive arrière progressif (survireur contrôlé) lorsque
  l'accélération centripète approche ou dépasse la limite d'adhérence des pneus (mu * g).
- Récupération réaliste de la glisse par contre-braquage et transfert de charge longitudinal.
- Indicateurs temps réel `is_drifting` (bool) et `slip_ratio` (float dans [0, 1+]) dans `VehicleState`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class VehicleParams:
    """Paramètres physiques du véhicule typé GT / F1 nerveux et spectaculaire."""

    wheelbase: float = 2.55         # Empattement L = lf + lr [m]
    lf: float = 1.22                # Distance CG -> essieu avant [m]
    lr: float = 1.33                # Distance CG -> essieu arrière [m]
    length: float = 4.2             # Longueur hors-tout carrosserie [m]
    width: float = 1.9              # Largeur hors-tout carrosserie [m]
    dt: float = 0.05                # Pas d'intégration [s] (20 Hz)
    max_steer: float = 0.65         # Angle de braquage max [rad] (~37 deg, très incisif)
    max_steer_rate: float = 8.2     # Vitesse angulaire de braquage max [rad/s]
    max_accel: float = 18.5         # Accélération explosive en relance [m/s^2]
    max_brake: float = 25.0         # Freinage tardif mordant façon F1 [m/s^2]
    max_speed: float = 46.0         # Vitesse de pointe [m/s] (~166 km/h)
    min_speed: float = 0.0          # Vitesse minimale [m/s]
    c_drag: float = 0.0062          # Coefficient de traînée aéro [1/m]
    c_roll: float = 0.18            # Décélération de roulement [m/s^2]
    mu_tire: float = 1.55           # Adhérence haute performance [-]
    drift_threshold: float = 0.74   # Seuil déclenchant une glisse contrôlée spectaculaire [-]
    drift_gain: float = 0.52        # Gain d'amplification survireuse au-delà du seuil [-]
    drift_damping: float = 5.8      # Amortissement naturel du retour d'adhérence [1/s]
    gravity: float = 9.81           # Accélération gravitationnelle [m/s^2]


@dataclass
class VehicleState:
    """État instantané du véhicule incluant la télémétrie de glisse (drift)."""

    x: float = 0.0                  # Position globale X [m]
    y: float = 0.0                  # Position globale Y [m]
    yaw: float = 0.0                # Cap (heading) du châssis [rad] dans [-pi, pi]
    v: float = 0.0                  # Vitesse longitudinale [m/s]
    yaw_rate: float = 0.0           # Vitesse de lacet psi_dot [rad/s]
    steer_angle: float = 0.0        # Angle de braquage effectif des roues avant [rad]
    slip_angle: float = 0.0         # Angle de dérive global au CG (beta + drift) [rad]
    slip_ratio: float = 0.0         # Ratio de sollicitation latérale / glisse (>= 0)
    is_drifting: bool = False       # True lorsque le train arrière décroche en glisse contrôlée

    def as_array(self) -> np.ndarray:
        """Retourne le vecteur d'état fondamental [x, y, yaw, v] (rétrocompatible)."""
        return np.array([self.x, self.y, self.yaw, self.v], dtype=np.float32)


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Normalise un angle en radians dans l'intervalle [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class BicycleModel:
    """Modèle bicyclette cinématique/dynamique nerveux avec drift survireur récupérable."""

    def __init__(self, params: VehicleParams | None = None) -> None:
        self.params = params or VehicleParams()
        self.state = VehicleState()
        self._rear_slip_rad: float = 0.0

    def reset(
        self,
        x: float = 0.0,
        y: float = 0.0,
        yaw: float = 0.0,
        v: float = 0.0,
    ) -> VehicleState:
        """Réinitialise l'état du véhicule et annule la dérive résiduelle."""
        self._rear_slip_rad = 0.0
        self.state = VehicleState(
            x=float(x),
            y=float(y),
            yaw=float(wrap_angle(yaw)),
            v=float(np.clip(v, self.params.min_speed, self.params.max_speed)),
            yaw_rate=0.0,
            steer_angle=0.0,
            slip_angle=0.0,
            slip_ratio=0.0,
            is_drifting=False,
        )
        return self.state

    def step(
        self,
        action: np.ndarray | Tuple[float, float],
        slipstream_boost: float = 0.0,
    ) -> VehicleState:
        """Intègre la dynamique du véhicule sur un pas dt = 0.05s avec gestion du drift et aspiration.

        Args:
            action: `[steering_cmd, throttle_brake_cmd]` normalisé dans `[-1, 1]^2`.
            slipstream_boost: Facteur d'aspiration dans `[0, 1]` derrière un rival en 1v1.

        Returns:
            Nouvel état `VehicleState` mis à jour.
        """
        p = self.params
        act = np.asarray(action, dtype=np.float64).flatten()
        if act.shape[0] != 2:
            raise ValueError(f"Action attendue de taille 2, reçu: {act.shape}")

        steer_norm = float(np.clip(act[0], -1.0, 1.0))
        long_norm = float(np.clip(act[1], -1.0, 1.0))
        draft = float(np.clip(slipstream_boost, 0.0, 1.0))

        # 1. Dynamique de direction ultra-réactive
        target_delta = steer_norm * p.max_steer
        max_delta_step = p.max_steer_rate * p.dt
        delta = float(
            np.clip(
                target_delta,
                self.state.steer_angle - max_delta_step,
                self.state.steer_angle + max_delta_step,
            )
        )
        delta = float(np.clip(delta, -p.max_steer, p.max_steer))

        # 2. Dynamique longitudinale (accélération / freinage mordant + effet d'aspiration DRS/Slipstream)
        if long_norm >= 0.0:
            drive_accel = long_norm * (p.max_accel + 4.2 * draft)
        else:
            drive_accel = long_norm * p.max_brake

        v = self.state.v
        aero_drag = p.c_drag * (1.0 - 0.45 * draft) * v * abs(v)
        rolling_res = p.c_roll if v > 0.05 else 0.0
        eff_max_speed = p.max_speed + 4.5 * draft

        # Légère perte de vitesse longitudinale par frottement de glisse en cas de fort drift
        drift_scrub = 1.5 * abs(self._rear_slip_rad) * v if v > 1.0 else 0.0
        accel = drive_accel - aero_drag - rolling_res - drift_scrub

        v_mid = float(np.clip(v + 0.5 * accel * p.dt, p.min_speed, eff_max_speed))

        # 3. Cinématique de base et calcul de la sollicitation latérale
        beta_kin = float(np.arctan((p.lr / p.wheelbase) * np.tan(delta)))
        yaw_rate_kin = (v_mid / p.lr) * np.sin(beta_kin)
        a_lat_demand = abs(v_mid * yaw_rate_kin)
        a_lat_max = p.mu_tire * p.gravity

        # Transfert de charge : un freinage fort en entrée de virage ou un coup de gaz franc
        # en braquage allège l'adhérence latérale du train arrière
        load_transfer_factor = 1.0
        if long_norm < -0.35 and abs(delta) > 0.12:
            load_transfer_factor = 0.86  # Entrée en glisse au freinage dégressif (trail-braking)
        elif long_norm > 0.65 and abs(delta) > 0.18 and v_mid > 6.0:
            load_transfer_factor = 0.88  # Survireur de puissance (power oversteer)

        effective_a_lat_max = a_lat_max * load_transfer_factor
        raw_load_ratio = a_lat_demand / max(effective_a_lat_max, 1e-4)

        # 4. Dynamique de dérive arrière (drift survireur progressif et contre-braquage)
        # Quand raw_load_ratio dépasse drift_threshold, le train arrière décroche progressivement
        if raw_load_ratio > p.drift_threshold and v_mid > 3.5:
            excess = raw_load_ratio - p.drift_threshold
            # Le train arrière glisse vers l'extérieur du virage, ce qui amplifie la rotation du châssis
            # et crée un angle de dérive opposé au sens de braquage de la trajectoire
            target_rear_slip = np.sign(delta) * min(0.55, p.drift_gain * excess)
        else:
            target_rear_slip = 0.0

        # Effet stabilisateur du contre-braquage : si le conducteur braque dans le sens opposé
        # à la dérive actuelle (delta * _rear_slip_rad < 0), le retour d'adhérence est accéléré
        counter_steer_boost = 1.8 if (delta * self._rear_slip_rad < -0.01) else 1.0
        alpha_slip = min(1.0, p.drift_damping * counter_steer_boost * p.dt)
        self._rear_slip_rad = float(
            (1.0 - alpha_slip) * self._rear_slip_rad + alpha_slip * target_rear_slip
        )
        self._rear_slip_rad = float(np.clip(self._rear_slip_rad, -0.58, 0.58))

        # Saturation souple (tanh) de l'accélération latérale au lieu d'un écrêtage dur
        if v_mid > 0.5:
            max_yr = (a_lat_max * 1.12) / v_mid
            saturated_yr = max_yr * np.tanh(yaw_rate_kin / max(max_yr, 1e-4))
            # Le survirage ajoute un moment de lacet additionnel mais contrôlable par contre-braquage
            oversteer_yr = 0.85 * self._rear_slip_rad * (v_mid / p.wheelbase)
            yaw_rate = float(np.clip(saturated_yr + oversteer_yr, -1.35 * max_yr, 1.35 * max_yr))
        else:
            yaw_rate = float(yaw_rate_kin)
            self._rear_slip_rad = 0.0

        # En glisse, le vecteur vitesse du centre de gravité pointe moins à l'intérieur que le nez du châssis
        effective_beta = float(beta_kin - 0.65 * self._rear_slip_rad)

        # Ratio de glisse normalisé et booléen `is_drifting`
        slip_ratio = float(
            np.clip(
                max(raw_load_ratio - p.drift_threshold, 0.0) * 1.4 + abs(self._rear_slip_rad) * 1.8,
                0.0,
                2.0,
            )
        )
        is_drifting = bool((slip_ratio > 0.22 or abs(self._rear_slip_rad) > 0.07) and v_mid > 4.0)

        # 5. Intégration RK2 (point milieu)
        yaw_mid = self.state.yaw + 0.5 * yaw_rate * p.dt
        x_next = self.state.x + v_mid * np.cos(yaw_mid + effective_beta) * p.dt
        y_next = self.state.y + v_mid * np.sin(yaw_mid + effective_beta) * p.dt
        yaw_next = float(wrap_angle(self.state.yaw + yaw_rate * p.dt))
        v_next = float(np.clip(v + accel * p.dt, p.min_speed, eff_max_speed))

        self.state = VehicleState(
            x=float(x_next),
            y=float(y_next),
            yaw=yaw_next,
            v=v_next,
            yaw_rate=yaw_rate,
            steer_angle=delta,
            slip_angle=effective_beta,
            slip_ratio=slip_ratio,
            is_drifting=is_drifting,
        )
        return self.state
