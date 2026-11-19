"""Reinforcement Learning root package (`src/rl/`).

Regroupe :
- `src/rl/train_rl.py` : Baseline Stable-Baselines3 (PPO / SAC).
- `src/rl/online/`     : 14 algorithmes Online RL (Rainbow-Lite, PPO/TD3/SAC, DroQ/CrossQ, DrQ-v2, CURL, IMPALA, Mini-Dreamer, TD-MPC2, Self-Play).
- `src/rl/offline/`    : 5 algorithmes Imitation & Offline RL (DAgger, Decision Transformer, IQL, CQL, Diffusion Policy).
"""

from src.rl.train_rl import CustomTinyCNN, make_car_env, train_rl_agent

__all__ = ["CustomTinyCNN", "make_car_env", "train_rl_agent"]
