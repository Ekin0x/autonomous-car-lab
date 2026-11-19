"""Suite d'Évaluation Comparative & Benchmark Multi-Critères (`scripts/eval_suite.py`).

Évalue tout contrôleur ou agent RL sur `AutonomousCarEnv` selon 7 axes :
1. Récompense cumulée moyenne & écart-type
2. Progression / Complétion de tour (%)
3. Taux de sorties de piste (`off_track_rate`) & RMSE d'erreur latérale [m]
4. Vitesse moyenne [km/h] & taux de glisse (`drift_ratio`)
5. Performance en Duel 1v1 (`enable_opponent=True`) : taux de victoire, dépassements, collisions
6. Robustesse capteur (`VisualPerturbationWrapper` : retard FIFO + masques d'occlusion noirs)
7. Latence d'inférence moyenne et P95 (`ms/frame`)

Exporte automatiquement les résultats aux formats JSON (`results/eval_summary.json`)
et CSV (`results/eval_summary.csv`).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.controllers.stanley import StanleyController
from src.env.car_env import AutonomousCarEnv
from src.env.track import TrackDifficulty
from src.env.wrappers import VisualPerturbationWrapper


@dataclass
class EvalMetrics:
    """Structure standardisée d'une ligne du tableau comparatif du laboratoire."""

    agent_name: str
    condition: str                   # "clean_solo", "clean_1v1", "perturbed_1v1"
    difficulty: str
    num_episodes: int
    mean_reward: float
    std_reward: float
    lap_completion_pct: float
    off_track_rate: float
    rmse_lateral_error_m: float
    mean_speed_kmh: float
    drift_time_ratio: float
    win_rate_1v1: float
    collision_rate_1v1: float
    mean_latency_ms: float
    p95_latency_ms: float


def load_custom_agent_policy(
    algo_name: str,
    checkpoint_path: str | Path | None,
) -> Callable[[Dict[str, np.ndarray]], np.ndarray]:
    """Charge un agent codé par Victor (Vision, Online RL, Control LQR/MPC/CBF, ou Offline RL) et retourne `obs -> action`.

    Note :
        - Pour `"stanley_aggressive"` et `"stanley_standard"`, retourne directement la baseline.
        - Pour tous les algorithmes du laboratoire à coder par Victor, lève `NotImplementedError`.
    """
    if algo_name == "stanley_aggressive":
        ctrl = StanleyController(mode="aggressive")
        return lambda obs: ctrl.predict(obs)[0]
    if algo_name == "stanley_standard":
        ctrl = StanleyController(mode="standard")
        return lambda obs: ctrl.predict(obs)[0]

    raise NotImplementedError(
        f"TODO: implémenter par Victor — Branchement de l'agent '{algo_name}' (checkpoint={checkpoint_path}) dans eval_suite.py"
    )


def evaluate_policy_in_condition(
    agent_name: str,
    policy_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
    condition: str = "clean_1v1",
    difficulty: TrackDifficulty = "hard",
    num_episodes: int = 5,
    max_steps: int = 600,
    seed: int = 100,
) -> EvalMetrics:
    """Évalue `policy_fn` sur `num_episodes` dans la condition spécifiée et agrège les métriques."""
    enable_opp = "1v1" in condition
    use_perturb = "perturbed" in condition

    base_env = AutonomousCarEnv(
        render_mode=None,
        difficulty=difficulty,
        enable_opponent=enable_opp,
        max_episode_steps=max_steps,
        regenerate_track_on_reset=True,
        seed=seed,
    )
    env: Any = (
        VisualPerturbationWrapper(base_env, delay_steps=2, occlusion_prob=0.35)
        if use_perturb
        else base_env
    )

    ep_rewards: List[float] = []
    ep_completions: List[float] = []
    off_tracks = 0
    wins_1v1 = 0
    total_collisions = 0
    total_steps = 0
    drift_steps = 0
    sq_lat_errors: List[float] = []
    speeds_mps: List[float] = []
    latencies_ms: List[float] = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_rew = 0.0
        ep_off_track = False

        for _ in range(max_steps):
            t0 = time.perf_counter()
            action = policy_fn(obs)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            obs, rew, terminated, truncated, info = env.step(action)
            ep_rew += float(rew)
            total_steps += 1

            sq_lat_errors.append(float(info["lateral_error"]) ** 2)
            speeds_mps.append(float(info["speed"]))
            if info.get("is_drifting", False):
                drift_steps += 1
            if info.get("collision", False):
                total_collisions += 1
            if info.get("off_track", False):
                ep_off_track = True

            if terminated or truncated:
                break

        ep_rewards.append(ep_rew)
        if ep_off_track:
            off_tracks += 1
        completion = 100.0 * (base_env.ego_total_s / max(base_env.track.total_length, 1.0))
        ep_completions.append(completion)
        if enable_opp and base_env.ego_total_s >= base_env.opp_total_s and not ep_off_track:
            wins_1v1 += 1

    env.close()

    return EvalMetrics(
        agent_name=agent_name,
        condition=condition,
        difficulty=difficulty,
        num_episodes=num_episodes,
        mean_reward=float(np.mean(ep_rewards)),
        std_reward=float(np.std(ep_rewards)),
        lap_completion_pct=float(np.mean(ep_completions)),
        off_track_rate=float(off_tracks / max(num_episodes, 1)),
        rmse_lateral_error_m=float(np.sqrt(np.mean(sq_lat_errors))),
        mean_speed_kmh=float(np.mean(speeds_mps) * 3.6),
        drift_time_ratio=float(drift_steps / max(total_steps, 1)),
        win_rate_1v1=float(wins_1v1 / max(num_episodes, 1)) if enable_opp else 0.0,
        collision_rate_1v1=float(total_collisions / max(total_steps, 1)) if enable_opp else 0.0,
        mean_latency_ms=float(np.mean(latencies_ms)),
        p95_latency_ms=float(np.percentile(latencies_ms, 95)),
    )


def export_benchmark_results(
    results: List[EvalMetrics],
    out_dir: str | Path = "results",
) -> tuple[Path, Path]:
    """Sauvegarde la liste des `EvalMetrics` en JSON et en CSV et affiche un tableau récapitulatif."""
    res_dir = Path(out_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    json_path = res_dir / "eval_summary.json"
    csv_path = res_dir / "eval_summary.csv"

    dicts = [asdict(r) for r in results]
    json_path.write_text(json.dumps(dicts, indent=2), encoding="utf-8")

    if dicts:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dicts[0].keys()))
            writer.writeheader()
            writer.writerows(dicts)

    print("\n" + "=" * 112)
    print(
        f"{'Agent':<20} | {'Condition':<14} | {'Reward':>9} | {'Lap %':>7} | {'OffTrk':>6} | "
        f"{'RMSE(m)':>7} | {'Km/h':>6} | {'Win1v1':>6} | {'Lat(ms)':>7}"
    )
    print("-" * 112)
    for r in results:
        print(
            f"{r.agent_name:<20} | {r.condition:<14} | {r.mean_reward:9.1f} | "
            f"{r.lap_completion_pct:6.1f}% | {r.off_track_rate:6.2f} | "
            f"{r.rmse_lateral_error_m:7.3f} | {r.mean_speed_kmh:6.1f} | "
            f"{r.win_rate_1v1:6.2f} | {r.mean_latency_ms:7.3f}"
        )
    print("=" * 112)
    print(f"[EvalSuite] Rapports exportés : {json_path.resolve()} & {csv_path.resolve()}")
    return json_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Suite d'évaluation comparative Autonomous Car Lab")
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["stanley_aggressive", "stanley_standard"],
        help="Liste des agents à évaluer",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Chemin du checkpoint optionnel")
    parser.add_argument("--difficulty", type=str, choices=["easy", "medium", "hard", "mixed"], default="hard")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    all_metrics: List[EvalMetrics] = []
    conditions = ["clean_solo", "clean_1v1", "perturbed_1v1"]

    for agent_name in args.agents:
        policy_fn = load_custom_agent_policy(agent_name, args.checkpoint)
        for cond in conditions:
            m = evaluate_policy_in_condition(
                agent_name=agent_name,
                policy_fn=policy_fn,
                condition=cond,
                difficulty=args.difficulty,  # type: ignore[arg-type]
                num_episodes=args.episodes,
                max_steps=args.steps,
            )
            all_metrics.append(m)

    export_benchmark_results(all_metrics, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
