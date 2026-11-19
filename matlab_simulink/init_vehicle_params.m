% =========================================================================
% init_vehicle_params.m
% Initialisation des paramètres physiques et embarqués (EECS 461)
% Aligné à 100% avec src/env/physics.py (VehicleParams)
% =========================================================================

clear veh sim_cfg;

%% 1. Cadencement Temps Réel & Échantillonnage Embarqué
sim_cfg.Ts_control = 0.05;          % Période d'échantillonnage calculateur [s] (20 Hz)
sim_cfg.Ts_plant   = 0.005;         % Pas d'intégration physique continu/fin [s] (200 Hz)
sim_cfg.T_final    = 40.0;          % Durée de simulation par défaut [s]

%% 2. Paramètres Géométriques & Dynamiques du Véhicule (EECS 461+)
veh.wheelbase      = 2.55;          % Empattement L = lf + lr [m]
veh.lf             = 1.22;          % Distance CG -> essieu avant [m]
veh.lr             = 1.33;          % Distance CG -> essieu arrière [m]
veh.length         = 4.20;          % Longueur carrosserie [m]
veh.width          = 1.90;          % Largeur carrosserie [m]

veh.max_steer      = 0.62;          % Saturation angle de braquage [rad] (~35.5 deg)
veh.max_steer_rate = 6.80;          % Vitesse angulaire max servomoteur direction [rad/s]
veh.max_accel      = 14.0;          % Accélération longitudinale max [m/s^2]
veh.max_brake      = 19.5;          % Décélération freinage max [m/s^2]
veh.max_speed      = 36.0;          % Vitesse maximale [m/s] (~130 km/h)
veh.min_speed      = 0.0;           % Vitesse minimale [m/s]

veh.c_drag         = 0.0075;        % Coefficient de traînée aérodynamique [1/m]
veh.c_roll         = 0.20;          % Résistance au roulement [m/s^2]
veh.mu_tire        = 1.35;          % Coefficient d'adhérence pneumatique [-]
veh.gravity        = 9.81;          % Gravité [m/s^2]
veh.a_lat_max      = veh.mu_tire * veh.gravity;

%% 3. Imperfections Capteurs, Bus CAN & Convertisseurs (ADC / PWM)
sim_cfg.camera_delay_steps = 2;     % Retard pur caméra en multiples de Ts_control (100 ms)
sim_cfg.quant_steer_rad    = 0.0012;% Pas de quantification CAN angle volant [rad] (~10 bits)
sim_cfg.quant_speed_mps    = 0.05;  % Pas de quantification odométrie roue [m/s]
sim_cfg.quant_lat_m        = 0.01;  % Pas de quantification vision erreur latérale [m]

% Matrices de covariance pour l'EKF / UKF (état [e_y, e_psi, v, b_psi])
sim_cfg.Q_ekf = diag([1e-3, 1e-3, 5e-3, 1e-4]);
sim_cfg.R_ekf = diag([0.04, 0.01, 0.02]);

%% 4. Pondérations par défaut LQR (à affiner par Victor)
sim_cfg.Q_lqr = diag([12.0, 1.5, 18.0, 1.0]);
sim_cfg.R_lqr = 4.0;

fprintf('[EECS 461] Paramètres véhicule (veh) et configuration (sim_cfg) chargés dans le Workspace.\n');
