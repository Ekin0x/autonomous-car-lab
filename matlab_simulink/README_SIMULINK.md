# 🛠️ Pont MATLAB / Simulink (EECS 461 — Systèmes de Contrôle Embarqués)

Ce dossier contient l'infrastructure MATLAB/Simulink associée à **`autonomous-car-lab`** pour modéliser les contraintes matérielles d'un calculateur embarqué automobile (échantillonnage discret, retard capteur/bus CAN, quantification ADC/PWM, saturation d'actionneur et anti-windup) et valider les lois de commande (`EKF`, `LQR`, `LTV-MPC`, `Safety Filter CBF`) en co-simulation avec Python.

---

## 📁 Fichiers du Dossier

1. **`init_vehicle_params.m`** :
   - Initialise dans le *Base Workspace* MATLAB la structure `veh` et les paramètres d'échantillonnage embarqué exactement alignés avec `src/env/physics.py` :
     - Pas de temps calculateur : `Ts = 0.05` s (`20 Hz`), pas d'intégration continue du véhicule : `Ts_plant = 0.005` s (`200 Hz`).
     - Géométrie : `L = 2.55` m, `lf = 1.22` m, `lr = 1.33` m.
     - Limites actionneurs : `max_steer = 0.62` rad, `max_steer_rate = 6.8` rad/s, `max_accel = 14.0` m/s², `max_brake = 19.5` m/s².
     - Contraintes embarquées : retard caméra `delay_steps = 2` ($2 \times T_s = 100\text{ ms}$), pas de quantification CAN `quant_steer_rad = 0.002` rad (10 bits), bruit capteur `R_cov`.
2. **`create_simulink_skeleton.m`** :
   - Génère programmatiquement un fichier modèle Simulink **`autonomous_car_eecs461_skeleton.slx`** prêt à être ouvert et complété par Victor.
   - Crée et relie les 4 sous-systèmes modulaires :
     - `Plant_Bicycle` : Dynamique continue/discrète du véhicule + saturation vitesse de braquage (`Rate Limiter`) + saturation angle (`Saturation`).
     - `Sensor_And_Embedded_Imperfections` : Blocs de retard pur (`Integer Delay` $z^{-d}$), d'échantillonnage bloqueur d'ordre zéro (`Zero-Order Hold` à $T_s = 0.05\text{ s}$), de bruit blanc gaussien et de quantification (`Quantizer`).
     - `Estimator_EKF` : Sous-système vide prêt pour un bloc `MATLAB Function` implémentant l'EKF/UKF.
     - `Controller_LQR_MPC` : Sous-système vide prêt pour le régulateur LQR / LTV-MPC + PI longitudinal avec boucle d'**anti-windup** (clamping ou back-calculation).
     - `Safety_Filter_CBF` : Sous-système de filtrage par barrière de contrôle avant envoi aux actionneurs.

---

## 🚀 Procédure d'Utilisation dans MATLAB

1. Ouvrez MATLAB et placez-vous dans le dossier `matlab_simulink/` :
   ```matlab
   cd('matlab_simulink');
   init_vehicle_params;
   create_simulink_skeleton;
   ```
2. Le modèle `autonomous_car_eecs461_skeleton.slx` s'ouvre automatiquement.
3. Double-cliquez sur chaque sous-système (`Plant_Bicycle`, `Estimator_EKF`, `Controller_LQR_MPC`, `Safety_Filter_CBF`) pour implémenter vos blocs Simulink ou vos blocs `MATLAB Function`.

---

## 🔄 Échange de Données Python $\leftrightarrow$ MATLAB / Simulink

- **Exporter une trajectoire de référence depuis Python vers MATLAB** :
  ```python
  import scipy.io as sio
  from src.env.track import ProceduralTrack

  track = ProceduralTrack(difficulty="hard", seed=42)
  sio.savemat("matlab_simulink/track_ref.mat", {
      "s_grid": track.s_grid,
      "waypoints": track.waypoints,
      "tangents": track.tangents,
      "curvatures": track.curvatures,
      "track_width": track.track_width,
  })
  ```
- **Lire les logs Simulink (`simout.mat`) dans Python** :
  ```python
  import scipy.io as sio
  data = sio.loadmat("matlab_simulink/simout.mat")
  ```
