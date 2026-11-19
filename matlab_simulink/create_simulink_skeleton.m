% =========================================================================
% create_simulink_skeleton.m
% Génère programmatiquement le squelette Simulink (.slx) du laboratoire :
%   autonomous_car_eecs461_skeleton.slx
%
% Sous-systèmes créés (vides / pré-câblés aux entrées-sorties pour Victor) :
%   1. Controller_LQR_MPC  (in: x_hat, ref_curv -> out: u_nom)
%   2. Safety_Filter_CBF   (in: x_hat, u_nom    -> out: u_safe)
%   3. Plant_Bicycle       (in: u_safe          -> out: x_true)
%   4. Embedded_Sensors    (in: x_true          -> out: z_meas_delayed_quantized)
%   5. Estimator_EKF       (in: u_safe, z_meas  -> out: x_hat)
% =========================================================================

init_vehicle_params;

model_name = 'autonomous_car_eecs461_skeleton';

if bdIsLoaded(model_name)
    close_system(model_name, 0);
end

new_system(model_name);
open_system(model_name);

set_param(model_name, 'StopTime', num2str(sim_cfg.T_final));
set_param(model_name, 'Solver', 'ode4', 'FixedStep', num2str(sim_cfg.Ts_plant));

%% Création des 5 Sous-Systèmes Modulaires à compléter par Victor
subsystems = {
    'Controller_LQR_MPC', [80,  100, 230, 190];
    'Safety_Filter_CBF',  [300, 100, 450, 190];
    'Plant_Bicycle',      [520, 100, 670, 190];
    'Embedded_Sensors',   [520, 260, 670, 350];
    'Estimator_EKF',      [300, 260, 450, 350];
};

for i = 1:size(subsystems, 1)
    sub_name = subsystems{i, 1};
    sub_pos  = subsystems{i, 2};
    sub_path = [model_name '/' sub_name];
    add_block('simulink/Ports & Subsystems/Subsystem', sub_path, 'Position', sub_pos);

    % Ajoute une annotation TODO à l'intérieur de chaque sous-système
    add_block('simulink/Commonly Used Blocks/Note', [sub_path '/TODO_Victor'], ...
        'Text', sprintf('TODO (Victor) : Implémenter la logique interne de %s', sub_name), ...
        'Position', [150, 40, 450, 80]);
end

%% Ajout d'un Scope de Télémétrie et sauvegarde du fichier .slx
add_block('simulink/Sinks/Scope', [model_name '/Telemetry_Scope'], 'Position', [740, 120, 780, 170]);

save_system(model_name, [model_name '.slx']);
fprintf('[EECS 461] Squelette Simulink généré avec succès : %s.slx\n', model_name);
