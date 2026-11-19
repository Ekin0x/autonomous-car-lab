r"""Estimation d'État Non-Linéaire : EKF & UKF (`src/control/kalman_filters.py`).

Objectif :
- Estimer l'état vrai dans le repère de Frenet $x_k = [e_y, e_\psi, v, b_\psi]^T$ (erreur latérale,
  erreur de cap, vitesse longitudinale, biais de vitesse de lacet) en fusionnant :
  * La prédiction du modèle bicyclette commandé par $u_k = [\delta_k, a_k]^T$ au pas $\Delta t = 0.05\text{ s}$.
  * Les mesures asynchrones, bruitées ou retardées issues du CNN de vision (`[e_y_vis, e_psi_vis]`)
    et de l'odométrie roue (`v_odom`).

Toutes les méthodes algorithmiques lèvent `NotImplementedError("TODO: implémenter par Victor")`.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


class ExtendedKalmanFilter:
    r"""Filtre de Kalman Étendu (EKF) à temps discret $\Delta t = 0.05\text{ s}$.

    Équations EKF :
        1. Prédiction :
           $\hat{x}_{k|k-1} = f(\hat{x}_{k-1|k-1}, u_{k-1}, \kappa_{k-1})$
           $P_{k|k-1} = F_k P_{k-1|k-1} F_k^T + Q$  où $F_k = \frac{\partial f}{\partial x}\big|_{\hat{x}_{k-1|k-1}}$
        2. Mise à jour (Correction) :
           $\tilde{y}_k = z_k - h(\hat{x}_{k|k-1})$
           $S_k = H_k P_{k|k-1} H_k^T + R$           où $H_k = \frac{\partial h}{\partial x}\big|_{\hat{x}_{k|k-1}}$
           $K_k = P_{k|k-1} H_k^T S_k^{-1}$
           $\hat{x}_{k|k} = \hat{x}_{k|k-1} + K_k \tilde{y}_k$
           $P_{k|k} = (I - K_k H_k) P_{k|k-1} (I - K_k H_k)^T + K_k R K_k^T$ (forme de Joseph stable)
    """

    def __init__(
        self,
        state_dim: int = 4,
        meas_dim: int = 3,
        dt: float = 0.05,
        wheelbase: float = 2.55,
    ) -> None:
        self.state_dim = state_dim
        self.meas_dim = meas_dim
        self.dt = dt
        self.wheelbase = wheelbase

        self.x_hat = np.zeros(state_dim, dtype=np.float64)
        self.P = np.eye(state_dim, dtype=np.float64) * 0.1
        self.Q = np.diag([1e-3, 1e-3, 5e-3, 1e-4]).astype(np.float64)
        self.R = np.diag([0.04, 0.01, 0.02]).astype(np.float64)

    def reset(self, x0: np.ndarray | None = None, P0: np.ndarray | None = None) -> None:
        """Réinitialise l'état estimé `x_hat` et la matrice de covariance `P`."""
        self.x_hat = np.zeros(self.state_dim, dtype=np.float64) if x0 is None else x0.astype(np.float64).copy()
        self.P = np.eye(self.state_dim, dtype=np.float64) * 0.1 if P0 is None else P0.astype(np.float64).copy()

    def state_transition_f(self, x: np.ndarray, u: np.ndarray, curvature: float) -> np.ndarray:
        r"""Fonction d'évolution non-linéaire $x_{k+1} = f(x_k, u_k, \kappa_k)$ dans le repère de Frenet."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def jacobian_F(self, x: np.ndarray, u: np.ndarray, curvature: float) -> np.ndarray:
        r"""Matrice Jacobienne de transition $F_k = \frac{\partial f}{\partial x}$ de forme `(state_dim, state_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def measurement_h(self, x: np.ndarray) -> np.ndarray:
        """Modèle d'observation $z_k = h(x_k)$ de forme `(meas_dim,)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def jacobian_H(self, x: np.ndarray) -> np.ndarray:
        r"""Matrice Jacobienne d'observation $H_k = \frac{\partial h}{\partial x}$ de forme `(meas_dim, state_dim)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def predict(self, u: np.ndarray, curvature: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Étape de prédiction EKF : propage `(self.x_hat, self.P)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, z_meas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Étape de correction EKF à partir de la mesure `z_meas` `(meas_dim,)`."""
        raise NotImplementedError("TODO: implémenter par Victor")


class UnscentedKalmanFilter:
    r"""Filtre de Kalman Unscented (UKF — Julier & Uhlmann, Wan & Van der Merwe).

    Évite toute dérivation analytique de Jacobienne en propageant $2n + 1$ points sigma
    $\mathcal{X}_i$ à travers la vraie dynamique non-linéaire $f(\cdot)$ et le modèle de mesure $h(\cdot)$.
    """

    def __init__(
        self,
        state_dim: int = 4,
        meas_dim: int = 3,
        dt: float = 0.05,
        alpha: float = 1e-2,
        beta: float = 2.0,
        kappa: float = 0.0,
    ) -> None:
        self.state_dim = state_dim
        self.meas_dim = meas_dim
        self.dt = dt
        self.alpha = alpha
        self.beta = beta
        self.kappa = kappa

        self.x_hat = np.zeros(state_dim, dtype=np.float64)
        self.P = np.eye(state_dim, dtype=np.float64) * 0.1
        self.Q = np.eye(state_dim, dtype=np.float64) * 1e-3
        self.R = np.eye(meas_dim, dtype=np.float64) * 2e-2

    def compute_weights(self) -> Tuple[np.ndarray, np.ndarray, float]:
        r"""Calcule les poids de moyenne $W_i^{(m)}$, de covariance $W_i^{(c)}$ et le paramètre d'échelle $\lambda$."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def generate_sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Génère la matrice des $2n + 1$ points sigma `(2 * state_dim + 1, state_dim)` via factorisation de Cholesky."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def unscented_transform(
        self,
        sigma_points: np.ndarray,
        noise_cov: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Recombine un nuage de points sigma propagés en `(mean, cov)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def predict(self, u: np.ndarray, curvature: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Propage les points sigma à travers `f(X_i, u, curvature)` et met à jour `(self.x_hat, self.P)`."""
        raise NotImplementedError("TODO: implémenter par Victor")

    def update(self, z_meas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Projette les points sigma dans l'espace de mesure `Z_i = h(X_i)`, calcule la covariance croisée $P_{xz}$ et corrige `x_hat`."""
        raise NotImplementedError("TODO: implémenter par Victor")
