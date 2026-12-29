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
        dt = self.dt 
        e_y, e_phi, v, b_phi = x
        delta, a = u
        L = self.wheelbase

        # Équations de la dynamique du véhicule dans le repère de Frenet
        e_y_next = e_y + dt * (v * np.sin(e_phi))
        e_phi_next = e_phi + dt * (v / L * np.tan(delta) - curvature * v)
        v_next = v + dt * a
        b_phi_next = b_phi  # On suppose que le biais de vitesse de lacet est constant

        return np.array([e_y_next, e_phi_next, v_next, b_phi_next], dtype=np.float64)

    def jacobian_F(self, x: np.ndarray, u: np.ndarray, curvature: float) -> np.ndarray:
        r"""Matrice Jacobienne de transition $F_k = \frac{\partial f}{\partial x}$ de forme `(state_dim, state_dim)`."""
        F = np.array(
            [[1, self.dt * x[2] * np.cos(x[1]), self.dt * np.sin(x[1]), 0],
             [0, 1, self.dt / self.wheelbase * (1 / np.cos(u[0])**2) - self.dt * curvature, 0],
             [0, 0, 1, 0],
                [0, 0, 0, 1]], dtype=np.float64)

        return F

    def measurement_h(self, x: np.ndarray) -> np.ndarray:
        """Modèle d'observation $z_k = h(x_k)$ de forme `(meas_dim,)`."""
        e_y, e_phi, v, _ = x
        return np.array([e_y, e_phi, v], dtype=np.float64)

    def jacobian_H(self, x: np.ndarray) -> np.ndarray:
        r"""Matrice Jacobienne d'observation $H_k = \frac{\partial h}{\partial x}$ de forme `(meas_dim, state_dim)`."""
        H = np.array([[1,0,0,0],[0,1,0,0], [0,0,1,0]], dtype = np.float64)
        return H

    def predict(self, u: np.ndarray, curvature: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Étape de prédiction EKF : propage `(self.x_hat, self.P)`.""" 
        self.x_hat = self.state_transition_f(self.x_hat, u, curvature) #Etat suivant prédit
        F = self.jacobian_F(self.x_hat, u, curvature)
        self.P = F @ self.P @ F.T + self.Q 
        return self.x_hat, self.P

    def update(self, z_meas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Étape de correction EKF à partir de la mesure `z_meas` `(meas_dim,)`."""
        I = np.eye(self.state_dim)
        H = self.jacobian_H(self.x_hat, np.zeros(2), 0.0) #Jacobian F ou H ? 
        z_pred = self.measurement_h(self.x_hat)
        y_tilde = z_meas - z_pred
        y_tilde[1] = (y_tilde[1] + np.pi) % (2 * np.pi) - np.pi  
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S) #le gain
        #maj de l'état et de la covariance
        self.x_hat = self.x_hat + K @ y_tilde
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ self.R @ K.T
        return self.x_hat, self.P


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
        self.sigma_point_pred = 0

        self.x_hat = np.zeros(state_dim, dtype=np.float64)
        self.P = np.eye(state_dim, dtype=np.float64) * 0.1
        self.Q = np.eye(state_dim, dtype=np.float64) * 1e-3
        self.R = np.eye(meas_dim, dtype=np.float64) * 2e-2

    def compute_weights(self) -> Tuple[np.ndarray, np.ndarray, float]:
        r"""Calcule les poids de moyenne $W_i^{(m)}$, de covariance $W_i^{(c)}$ et le paramètre d'échelle $\lambda$."""
        n = self.state_dim
        alpha = self.alpha
        beta = self.beta
        kappa = self.kappa

        lambdaa =  (alpha**2) * (n + kappa) - n 
        W_0_m = lambdaa / (n+lambdaa)
        W_0_c = W_0_m + (1-alpha*alpha + beta)

        W_m = np.zeros((2*n+1), dtype=np.float64)
        W_c = np.zeros((2*n+1), dtype=np.float64)

        for i in range(2*n+1):
            if i == 0:
                W_m[i] = W_0_m
                W_c[i] = W_0_c
            else:
                W_m[i] = 1 / (2 * (n + lambdaa))
                W_c[i] = 1 / (2 * (n + lambdaa))

        return W_m, W_c, lambdaa


    def generate_sigma_points(self, x: np.ndarray, P: np.ndarray) -> np.ndarray:
        """Génère la matrice des $2n + 1$ points sigma `(2 * state_dim + 1, state_dim)` via factorisation de Cholesky."""
        n = self.state_dim
        _, _, lambdaa = self.compute_weights()
        sigma_points = np.zeros((2*n + 1, n), dtype=np.float64)
        L = np.linalg.cholesky((n + lambdaa) * P)
        sigma_points[0] = x
        for i in range(1, n):
            sigma_points[i] = x + L[i-1]
        for i in range(n, 2*n):
            sigma_points[i] = x - L[i-n]
        return sigma_points


    def unscented_transform(
        self,
        sigma_points: np.ndarray,
        noise_cov: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Recombine un nuage de points sigma propagés en `(mean, cov)`."""
        W_m, W_c, _ = self.compute_weights()
        mean = np.sum(W_m[:, np.newaxis] * sigma_points, axis=0)
        cov = np.zeros((self.state_dim, self.state_dim), dtype=np.float64)
        for i in range(2*self.state_dim + 1):
            diff = sigma_points[i] - mean
            cov += W_c[i] * np.outer(diff, diff)
        cov += noise_cov
        return mean, cov

    def predict(self, u: np.ndarray, curvature: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Propage les points sigma à travers `f(X_i, u, curvature)` et met à jour `(self.x_hat, self.P)`."""
        sigma_points = self.generate_sigma_points(self.x_hat, self.P)
        next_point = ExtendedKalmanFilter.state_transition_f(self, sigma_points, u, curvature)
        self.x_hat, self.P = self.unscented_transform(next_point, self.Q)
        self.sigma_point_pred = next_point
        return self.x_hat, self.P



    def update(self, z_meas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]: #Pas fait, l'IA l'a fait.
        """Projette les points sigma dans l'espace de mesure `Z_i = h(X_i)`, calcule la covariance croisée $P_{xz}$ et corrige `x_hat`."""
        sigma_points = self.sigma_point_pred
        meas_sigma_points = ExtendedKalmanFilter.measurement_h(self, sigma_points)
        z_hat, P_zz = self.unscented_transform(meas_sigma_points, self.R)
        P_xz = np.zeros((self.state_dim, self.meas_dim), dtype=np.float64)
        W_m, _, _ = self.compute_weights()
        for i in range(2*self.state_dim + 1):
            diff_x = sigma_points[i] - self.x_hat
            diff_z = meas_sigma_points[i] - z_hat
            P_xz += W_m[i] * np.outer(diff_x, diff_z)
        K = P_xz @ np.linalg.inv(P_zz)
        y_tilde = z_meas - z_hat
        y_tilde[1] = (y_tilde[1] + np.pi) % (2 * np.pi) - np.pi  
        self.x_hat += K @ y_tilde
        self.P -= K @ P_zz @ K.T
        return self.x_hat, self.P
