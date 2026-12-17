r"""Commande Optimale & Prédictive : LQR et LTV-MPC (`src/control/optimal_control.py`).

Objectifs :
1. **LQR (Linear Quadratic Regulator)** :
   - Linéariser la dynamique d'erreur latérale de Frenet $x_{\text{lat}} = [e_y, \dot{e}_y, e_\psi, \dot{e}_\psi]^T$
     (ou modèle cinématique $[e_y, e_\psi]^T$) autour de la vitesse longitudinale courante $v_k$.
   - Résoudre l'équation algébrique de Riccati à temps discret (**DARE**) pour obtenir le gain optimal
     $K_{\text{LQR}}(v_k)$ + terme d'anticipation de courbure $\delta_{\text{ff}}(\kappa)$.
2. **LTV-MPC (Linear Time-Varying Model Predictive Control)** :
   - Sur un horizon glissant $N_p = 15$ pas ($\Delta t = 0.05\text{ s}$), linéariser le modèle le long
     des courbures futures $[\kappa_1, \kappa_2, \kappa_3]$ et résoudre à chaque pas le programme
     quadratique (QP) sous contraintes de saturation d'actionneurs ($|\delta| \le \delta_{\max}$,
     $|\Delta \delta| \le \dot{\delta}_{\max} \Delta t$) et de piste ($|e_y| \le w_{\text{track}}/2$).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


class LQRController:
    """Régulateur Linéaire Quadratique (LQR) à gain séquencé par la vitesse $v_k$."""

    def __init__(
        self,
        dt: float = 0.05,
        wheelbase: float = 2.55,
        max_steer: float = 0.62,
        q_diag: Tuple[float, ...] = (12.0, 1.5, 18.0, 1.0),
        r_steer: float = 4.0,
    ) -> None:
        self.dt = dt
        self.wheelbase = wheelbase
        self.max_steer = max_steer
        self.Q = np.diag(q_diag).astype(np.float64)
        self.R = np.array([[r_steer]], dtype=np.float64)

    def linearize_error_dynamics(self, v: float) -> Tuple[np.ndarray, np.ndarray]:
        """Construit les matrices à temps discret $(A_d(v), B_d(v))$ de la dynamique d'erreur latérale."""
        if v < 1e-3:
            raise ValueError(f"Vitesse trop faible pour linéariser la dynamique d'erreur latérale : v={v:.3f} m/s")
        else :
            A = np.array(
                [0, 1, 0, 0],
                [0, 0, v, 0],
                [0, 0, 0, 1],
                [0, 0, 0, 0],
            )
            B = np.array(
                [0],
                [0],
                [0],
                [v / self.wheelbase],
            )

            A_d = np.ident(4) + A * self.dt
            B_d = B * self.dt

            return A, B 

    def solve_dare(self, A: np.ndarray, B: np.ndarray, max_iters: int = 150, tol: float = 1e-7) -> np.ndarray:
        """Résout l'équation algébrique de Riccati à temps discret $P = A^T P A - A^T P B (R + B^T P B)^{-1} B^T P A + Q$."""
        cpt = 0
        P_k = np.zeros((A.shape[0], A.shape[0]), dtype=np.float64)
        P_k_plus = np.copy(self.Q)
        while cpt < max_iters and np.linalg.norm(P_k, P_k_plus) > tol:
            P_k = P_k_plus
            P_k_plus = A.T @ P_k @ A - A.T @ P_k @ B @ np.linalg.inv(self.R + B.T @ P_k @ B) @ B.T @ P_k @ A + self.Q
            cpt += 1
        return P_k_plus

    def compute_action(self, raw_state: np.ndarray) -> np.ndarray:
        """Calcule la commande optimale normalisée `[steer_cmd, throttle_brake_cmd]` dans `[-1, 1]^2`."""
        v, yaw_rate, e_y, e_psi, kappa = raw_state
        ey_dot = v * np.sin(e_psi)
        epsi_dot = yaw_rate - v * kappa
        A, B = self.linearize_error_dynamics(v)
        x = np.array([e_y, ey_dot, e_psi, epsi_dot], dtype=np.float64)
        P = self.solve_dare(A, B)
        
        K = np.linalg.inv(self.R + B.T @ P @ B) @ B.T @ P @ A
        delta = -K @ x + np.arctan(self.wheelbase * kappa)
        steer_cmd = np.clip(delta / self.max_steer, -1.0, 1.0)
        v_target = min(max(v, 0.1), np.sqrt(1.0 / np.abs(kappa) + 1e-6)) 
        kp = 1.0
        throttle_brake_cmd = kp * (v_target - v)
        throttle_brake_cmd = np.clip(throttle_brake_cmd, -1.0, 1.0)

        return np.array([steer_cmd, throttle_brake_cmd], dtype=np.float32)


    def predict(
        self,
        observation: Dict[str, np.ndarray] | np.ndarray,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
        """Interface compatible Gymnasium / Stable-Baselines3."""
        state = observation["state"]
        actions = self.compute_action(state)
        return actions, None


class LTVMPCController:
    """Contrôleur Prédictif Linéaire Variant dans le Temps (LTV-MPC) sur horizon glissant $N_p$."""

    def __init__(
        self,
        horizon: int = 15,
        dt: float = 0.05,
        wheelbase: float = 2.55,
        max_steer: float = 0.62,
        half_track_width: float = 7.25,
    ) -> None:
        self.horizon = int(horizon)
        self.dt = dt
        self.wheelbase = wheelbase
        self.max_steer = max_steer
        self.half_track_width = half_track_width
        self._warm_start_U: np.ndarray | None = None

    def build_qp_matrices(
        self,
        x0: np.ndarray,
        reference_curvatures: np.ndarray,
        v_ref: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r"""Construit le problème quadratique condensé $\min_U \frac{1}{2} U^T H U + g^T U$ s.c. $U_{\min} \le U \le U_{\max}$.

        Returns:
            `(H, g, U_min, U_max)`
        """
        v = max(v_ref, 1.0)
        A, B = LQRController(self.dt, self.wheelbase).linearize_error_dynamics(v)
        for i in range(self.horizon):

        

    def solve_mpc(self, x0: np.ndarray, reference_curvatures: np.ndarray, v_ref: float) -> np.ndarray:
        """Résout le QP sur l'horizon $N_p$ (ex: gradient projeté accéléré / ADMM / `scipy.optimize.minimize`) et retourne $u_0^*$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def predict(
        self,
        observation: Dict[str, np.ndarray] | np.ndarray,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
        """Interface compatible Gymnasium / Stable-Baselines3."""
        raise NotImplementedError("TODO: implémenter par Victor")
