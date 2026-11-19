# 🏎️ `autonomous-car-lab` — Laboratoire Expérimental de Vision, Contrôle & Reinforcement Learning

Infrastructure modulaire en Python et MATLAB/Simulink conçue pour implémenter, évaluer et comparer des algorithmes de **perception par vision**, de **commande optimale et filtrage (EKF/UKF, LQR, LTV-MPC, CBF)**, d'**Online RL** et d'**Offline RL / Imitation Learning** sur un simulateur de course 2D nerveux (avec gestion du drift et mode duel 1v1), **100% compatible Headless (Google Colab GPU T4)** comme en local.

> **Philosophie du Laboratoire :**
> - **Plomberie 100% opérationnelle** : simulateur physique avec drift (`src/env/`), générateur de pistes larges anti-intersection, mode duel 1v1, collecteurs de datasets `.npz` (images, masques sémantiques 4 classes, séquences temporelles, trajectoires avec Returns-To-Go), runners CLI, suite d'évaluation JSON/CSV et notebooks Colab.
> - **Squelettes algorithmiques dédiés à Victor** : toutes les classes d'algorithmes disposent de leurs imports, attributs, docstrings mathématiques et signatures typées, avec `raise NotImplementedError("TODO: implémenter par Victor")` dans les méthodes clés à coder.

---

## 📁 Arborescence Complète du Projet

```text
autonomous-car-lab/
├── pyproject.toml                           # Packaging Python (`pip install -e .`)
├── requirements.txt                         # Dépendances Python
├── README.md                                # Architecture & Carte des fichiers à implémenter
├── matlab_simulink/                         # Pont Systèmes Embarqués EECS 461 (MATLAB/Simulink)
│   ├── README_SIMULINK.md                   # Guide de modélisation (Ts, retards, quantification, anti-windup)
│   ├── init_vehicle_params.m                # Paramètres véhicule et capteurs alignés avec physics.py
│   └── create_simulink_skeleton.m           # Génération programmatique du modèle .slx (5 sous-systèmes)
├── notebooks/
│   ├── colab_lab_starter.ipynb              # Starter Google Colab (GPU T4, Google Drive, Runners Vision/RL)
│   └── colab_runner.ipynb                   # Démonstration du simulateur et du duel 1v1 en MP4
├── scripts/
│   ├── play_manual.py                       # Conduite interactive Clavier vs Stanley Aggressive
│   ├── race_arena.py                        # Arène de duel 1v1 en direct (P1/P2, écarts, double caméra 64x64)
│   └── eval_suite.py                        # Suite d'évaluation comparative multi-critères (export JSON/CSV)
└── src/
    ├── __init__.py
    ├── env/                                 # [OPÉRATIONNEL] Moteur Physique, Pistes Larges & Gymnasium 1v1
    │   ├── physics.py                       # Modèle bicyclette dynamique avec glisse / drift contrôlé
    │   ├── track.py                         # Circuits F1/Rallye larges (13.5m-16m) sans auto-intersection
    │   ├── car_env.py                       # Environnement Gymnasium Dict("image": 64x64x3, "state": 7D/11D)
    │   └── wrappers.py                      # VisualPerturbationWrapper & RandomShiftWrapper
    ├── controllers/
    │   └── stanley.py                       # [OPÉRATIONNEL] Baseline Stanley Aggressive avec dépassement 1v1
    ├── vision/                              # [VOLET 1 : VISION & PERCEPTION]
    │   ├── base.py                          # [Plomberie] BaseVisionModel (save, load, preprocess, count_params)
    │   ├── dataset_utils.py                 # [Plomberie] Collecte images + masques sémantiques 4 classes (.npz)
    │   ├── train_vision.py                  # [Plomberie] Runner CLI unifié (--model <arch>)
    │   ├── resnet_coordconv.py              # [TODO Victor] ResNet-Mini + CoordConv2d
    │   ├── mobilenet_v3_small.py            # [TODO Victor] MobileNetV3-Small (Inverted Residuals + SE)
    │   ├── tiny_vit.py                      # [TODO Victor] TinyViT (PatchEmbedding + TransformerEncoder)
    │   ├── mini_unet.py                     # [TODO Victor] Mini U-Net (Segmentation sémantique 4 classes)
    │   ├── spatio_temporal.py               # [TODO Victor] ConvLSTMCell + SpatioTemporalVisionModel
    │   ├── vq_vae.py                        # [TODO Victor] VectorQuantizer (STE) + VQVAE
    │   ├── state_estimator.py               # Baseline CNN légère de référence
    │   └── export_onnx.py                   # [Plomberie] Export ONNX FP32, quantization INT8 & benchmark CPU
    ├── control/                             # [VOLET 3 : CONTRÔLE, ESTIMATION & SÉCURITÉ]
    │   ├── kalman_filters.py                # [TODO Victor] ExtendedKalmanFilter (EKF) & UnscentedKalmanFilter (UKF)
    │   ├── optimal_control.py               # [TODO Victor] LQRController (DARE) & LTVMPCController (Horizon glissant)
    │   └── residual_cbf.py                  # [TODO Victor] ControlBarrierFunctionFilter (CBF) & ResidualCBFController
    └── rl/
        ├── train_rl.py                      # Baseline Stable-Baselines3
        ├── online/                          # [VOLET 2 : ONLINE RL]
        │   ├── train_online.py              # [Plomberie] Runner CLI unifié (--algo <algo>)
        │   ├── rainbow_from_scratch.py      # [TODO Victor] ReplayBuffer, PER, QNetwork, DuelingQNetwork, RainbowLiteAgent
        │   ├── continuous_algos.py          # [TODO Victor] PPOAgent, TD3Agent, SACAgent (+ ContinuousReplayBuffer fourni)
        │   ├── droq_crossq.py               # [TODO Victor] DroQCritic/Agent (Dropout+LayerNorm) & CrossQCritic/Agent (BatchRenorm)
        │   ├── self_play.py                 # [TODO Victor] SelfPlayTrainer (+ OpponentPool fourni)
        │   ├── visual_rl/
        │   │   ├── drq_v2.py                # [TODO Victor] RandomShiftsAug, DrQv2Encoder, DrQv2Agent
        │   │   ├── curl.py                  # [TODO Victor] CURLEncoder, CURLHead, CURLSACAgent (InfoNCE)
        │   │   └── impala_spatial_softmax.py# [TODO Victor] ImpalaResidualBlock, SpatialSoftmax, ImpalaSpatialSoftmaxEncoder
        │   └── model_based/
        │       ├── mini_dreamer.py          # [TODO Victor] RSSM, WorldModel, DreamerBehavior, MiniDreamerAgent
        │       └── td_mpc2.py               # [TODO Victor] TOLDModel, MPPIPlanner, TDMPC2Agent
        └── offline/                         # [VOLET 4 : IMITATION & OFFLINE RL]
            ├── dataset.py                   # [Plomberie] Collecte trajectoires .npz + Datasets (Transition, Sequence, ActionChunk)
            ├── train_offline.py             # [Plomberie] Runner CLI unifié (--algo <algo>)
            ├── dagger.py                    # [TODO Victor] ImitationPolicyNetwork & DAggerTrainer
            ├── decision_transformer.py      # [TODO Victor] DecisionTransformer (Causal GPT sur RTG, s, a)
            ├── iql_cql.py                   # [TODO Victor] expectile_loss, ValueNetwork, IQLAgent, CQLAgent
            └── diffusion_policy.py          # [TODO Victor] SinusoidalPosEmb, ConditionalNoisePredictor1D, DiffusionPolicyAgent
```

---

## 🗺️ Carte des Fichiers et Méthodes à Implémenter par Victor

### 1. Vision & Perception (`src/vision/`)
| Fichier | Classes | Méthodes à compléter (`TODO: implémenter par Victor`) |Commandes de test |
| :--- | :--- | :--- | :--- |
| `src/vision/resnet_coordconv.py` | `CoordConv2d`, `ResidualBlock`, `ResNetCoordConv` | `add_coord_channels`, `forward`, `compute_loss` | `python -m src.vision.train_vision --model resnet_coordconv` |
| `src/vision/mobilenet_v3_small.py` | `SqueezeExcitation`, `InvertedResidualBlock`, `MobileNetV3Small` | `forward`, `compute_loss` | `python -m src.vision.train_vision --model mobilenet_v3` |
| `src/vision/tiny_vit.py` | `PatchEmbedding`, `TinyViT` | `forward`, `compute_loss` | `python -m src.vision.train_vision --model tiny_vit` |
| `src/vision/mini_unet.py` | `DoubleConv`, `DownBlock`, `UpBlock`, `MiniUNet` | `forward`, `predict_mask`, `compute_loss` | `python -m src.vision.train_vision --model mini_unet` |
| `src/vision/spatio_temporal.py` | `ConvLSTMCell`, `SpatioTemporalVisionModel` | `forward`, `compute_loss` | `python -m src.vision.train_vision --model spatio_temporal` |
| `src/vision/vq_vae.py` | `VectorQuantizer`, `VQVAE` | `encode`, `decode`, `forward`, `compute_loss` | `python -m src.vision.train_vision --model vq_vae` |

### 2. Online RL (`src/rl/online/`)
| Fichier | Classes | Méthodes à compléter (`TODO: implémenter par Victor`) | Commandes de test |
| :--- | :--- | :--- | :--- |
| `src/rl/online/rainbow_from_scratch.py` | `ReplayBuffer`, `PrioritizedReplayBuffer`, `QNetwork`, `DuelingQNetwork`, `RainbowLiteAgent` | `add`, `sample`, `update_priorities`, `forward`, `select_action`, `compute_td_loss`, `update` | `python -m src.rl.online.train_online --algo rainbow_lite` |
| `src/rl/online/continuous_algos.py` | `ActorCriticMLP`, `PPOAgent`, `DeterministicActor`, `TwinQCritic`, `TD3Agent`, `SquashedGaussianActor`, `SACAgent` | `forward`, `evaluate_actions`, `sample`, `select_action`, `compute_gae`, `update` | `python -m src.rl.online.train_online --algo sac` |
| `src/rl/online/droq_crossq.py` | `DroQCritic`, `DroQAgent`, `BatchRenorm1d`, `CrossQCritic`, `CrossQAgent` | `forward`, `forward_joint`, `select_action`, `update` | `python -m src.rl.online.train_online --algo crossq` |
| `src/rl/online/visual_rl/drq_v2.py` | `RandomShiftsAug`, `DrQv2Encoder`, `DrQv2Agent` | `forward`, `select_action`, `update` | `python -m src.rl.online.train_online --algo drq_v2` |
| `src/rl/online/visual_rl/curl.py` | `CURLEncoder`, `CURLHead`, `CURLSACAgent` | `forward`, `compute_logits`, `compute_infonce_loss`, `update_momentum_encoder`, `select_action`, `update` | `python -m src.rl.online.train_online --algo curl` |
| `src/rl/online/visual_rl/impala_spatial_softmax.py` | `ImpalaResidualBlock`, `SpatialSoftmax`, `ImpalaSpatialSoftmaxEncoder` | `forward` | Utilisable comme backbone visuel dans PPO/SAC/DrQ |
| `src/rl/online/model_based/mini_dreamer.py` | `RSSM`, `WorldModel`, `DreamerBehavior`, `MiniDreamerAgent` | `imagine_step`, `observe_step`, `compute_world_model_loss`, `imagine_trajectories`, `compute_actor_critic_loss`, `select_action`, `update` | `python -m src.rl.online.train_online --algo mini_dreamer` |
| `src/rl/online/model_based/td_mpc2.py` | `TOLDModel`, `MPPIPlanner`, `TDMPC2Agent` | `encode`, `next_latent`, `reward`, `policy_prior`, `q_value`, `plan`, `select_action`, `update` | `python -m src.rl.online.train_online --algo td_mpc2` |
| `src/rl/online/self_play.py` | `OpponentPool`, `SelfPlayTrainer` | `sample_opponent`, `update_elo`, `should_promote_to_pool`, `run_self_play_episode` | `python -m src.rl.online.train_online --algo self_play` |

### 3. Contrôle, Estimation & Embarqué (`src/control/` & `matlab_simulink/`)
| Fichier | Classes / Scripts | Méthodes à compléter (`TODO: implémenter par Victor`) |
| :--- | :--- | :--- |
| `src/control/kalman_filters.py` | `ExtendedKalmanFilter`, `UnscentedKalmanFilter` | `state_transition_f`, `jacobian_F`, `measurement_h`, `jacobian_H`, `compute_weights`, `generate_sigma_points`, `unscented_transform`, `predict`, `update` |
| `src/control/optimal_control.py` | `LQRController`, `LTVMPCController` | `linearize_error_dynamics`, `solve_dare`, `build_qp_matrices`, `solve_mpc`, `compute_action`, `predict` |
| `src/control/residual_cbf.py` | `ControlBarrierFunctionFilter`, `ResidualCBFController` | `barrier_h_track`, `barrier_h_opponent`, `lie_derivatives`, `filter_action`, `compute_residual_action`, `act`, `predict` |
| `matlab_simulink/create_simulink_skeleton.m` | `autonomous_car_eecs461_skeleton.slx` | Compléter les sous-systèmes `Plant_Bicycle`, `Embedded_Sensors`, `Estimator_EKF`, `Controller_LQR_MPC`, `Safety_Filter_CBF` |

### 4. Imitation & Offline RL (`src/rl/offline/`)
| Fichier | Classes | Méthodes à compléter (`TODO: implémenter par Victor`) | Commandes de test |
| :--- | :--- | :--- | :--- |
| `src/rl/offline/dagger.py` | `ImitationPolicyNetwork`, `DAggerTrainer` | `forward`, `compute_beta`, `collect_and_query_expert`, `train_policy_epoch`, `select_action` | `python -m src.rl.offline.train_offline --algo dagger` |
| `src/rl/offline/decision_transformer.py` | `DecisionTransformer` | `forward`, `compute_loss`, `get_action` | `python -m src.rl.offline.train_offline --algo dt` |
| `src/rl/offline/iql_cql.py` | `ValueNetwork`, `IQLAgent`, `CQLAgent` | `expectile_loss`, `forward`, `update_v`, `update_q`, `update_actor_awr`, `compute_cql_penalty`, `update`, `select_action` | `python -m src.rl.offline.train_offline --algo iql` |
| `src/rl/offline/diffusion_policy.py` | `SinusoidalPosEmb`, `ConditionalNoisePredictor1D`, `DiffusionPolicyAgent` | `forward`, `forward_diffusion_sample`, `compute_loss`, `sample_action_chunk`, `select_action` | `python -m src.rl.offline.train_offline --algo diffusion` |

---

## 🚀 Commandes de Plomberie & Évaluation

```bash
# 1. Collecter les datasets Vision (.npz avec masques sémantiques) et Offline RL (.npz avec RTG)
python -c "from src.vision.dataset_utils import collect_vision_dataset; collect_vision_dataset(num_samples=2000)"
python -c "from src.rl.offline.dataset import collect_offline_trajectories; collect_offline_trajectories(num_steps=5000)"

# 2. Lancer l'arène de duel 1v1 en local
python scripts/race_arena.py --p1 stanley --p2 stanley_standard --difficulty hard

# 3. Lancer la suite d'évaluation comparative (exporte results/eval_summary.json et .csv)
python scripts/eval_suite.py --agents stanley_aggressive stanley_standard --difficulty hard --episodes 3
```
