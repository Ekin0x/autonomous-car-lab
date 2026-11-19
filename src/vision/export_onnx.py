"""Export ONNX, quantization dynamique INT8 et benchmark de latence CPU (ms/frame).

Exporte `StateEstimatorCNN` vers ONNX, génère la version quantifiée INT8 via
`onnxruntime.quantization.quantize_dynamic`, vérifie la fidélité numérique des sorties et
compare les temps d'inférence CPU (moyenne, médiane P50, P95 et FPS).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from src.vision.state_estimator import StateEstimatorCNN


def export_and_quantize_onnx(
    checkpoint_path: str | Path = "checkpoints/state_estimator.pt",
    onnx_fp32_path: str | Path = "checkpoints/state_estimator_fp32.onnx",
    onnx_int8_path: str | Path = "checkpoints/state_estimator_int8.onnx",
    num_benchmark_runs: int = 500,
) -> Dict[str, float]:
    """Exporte le CNN PyTorch en ONNX FP32 + INT8 et mesure la latence CPU par frame."""
    ckpt = Path(checkpoint_path)
    fp32_file = Path(onnx_fp32_path)
    int8_file = Path(onnx_int8_path)
    fp32_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. Chargement du modèle PyTorch (ou initialisation propre si pas encore entraîné)
    model = StateEstimatorCNN(output_dim=3)
    if ckpt.exists():
        state_dict = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        print(f"[ONNX] Poids chargés depuis : {ckpt}")
    else:
        print(f"[ONNX] Aucun checkpoint trouvé à {ckpt}, export avec poids initialisés.")
    model.eval()

    # 2. Export ONNX FP32 avec axe batch dynamique
    dummy_input = torch.rand(1, 3, 64, 64, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(fp32_file),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["state_pred"],
        dynamic_axes={"image": {0: "batch_size"}, "state_pred": {0: "batch_size"}},
        dynamo=False,
    )
    onnx_model = onnx.load(str(fp32_file))
    onnx.checker.check_model(onnx_model)
    print(f"[ONNX] Modèle FP32 exporté et validé : {fp32_file} ({fp32_file.stat().st_size / 1024:.1f} KB)")

    # 3. Quantization dynamique INT8 (ciblant les couches Gemm / MatMul pour compatibilité CPU universelle)
    quantize_dynamic(
        model_input=str(fp32_file),
        model_output=str(int8_file),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    print(f"[ONNX] Modèle INT8 quantifié : {int8_file} ({int8_file.stat().st_size / 1024:.1f} KB)")

    # 4. Sessions ONNX Runtime CPU mono-thread (simulation réaliste calculateur embarqué)
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess_fp32 = ort.InferenceSession(
        str(fp32_file), sess_options=sess_options, providers=["CPUExecutionProvider"]
    )
    sess_int8 = ort.InferenceSession(
        str(int8_file), sess_options=sess_options, providers=["CPUExecutionProvider"]
    )

    # 5. Vérification de l'écart numérique sur un lot de 32 images aléatoires
    test_np = np.random.rand(32, 3, 64, 64).astype(np.float32)
    with torch.no_grad():
        out_torch = model(torch.from_numpy(test_np)).numpy()
    out_fp32 = sess_fp32.run(["state_pred"], {"image": test_np})[0]
    out_int8 = sess_int8.run(["state_pred"], {"image": test_np})[0]

    max_diff_fp32 = float(np.max(np.abs(out_torch - out_fp32)))
    max_diff_int8 = float(np.max(np.abs(out_torch - out_int8)))
    print(f"[ONNX] Écart max |PyTorch - ONNX FP32| : {max_diff_fp32:.2e}")
    print(f"[ONNX] Écart max |PyTorch - ONNX INT8| : {max_diff_int8:.4f}")

    # 6. Benchmark de latence CPU (batch_size = 1, temps réel image par image)
    single_np = np.random.rand(1, 3, 64, 64).astype(np.float32)
    single_torch = torch.from_numpy(single_np)

    # Warmup
    for _ in range(30):
        with torch.no_grad():
            _ = model(single_torch)
        _ = sess_fp32.run(["state_pred"], {"image": single_np})
        _ = sess_int8.run(["state_pred"], {"image": single_np})

    def _measure_latencies(fn) -> np.ndarray:
        times_ms = np.zeros(num_benchmark_runs, dtype=np.float64)
        for i in range(num_benchmark_runs):
            t0 = time.perf_counter()
            fn()
            times_ms[i] = (time.perf_counter() - t0) * 1000.0
        return times_ms

    with torch.no_grad():
        lat_torch = _measure_latencies(lambda: model(single_torch))
    lat_fp32 = _measure_latencies(lambda: sess_fp32.run(["state_pred"], {"image": single_np}))
    lat_int8 = _measure_latencies(lambda: sess_int8.run(["state_pred"], {"image": single_np}))

    print("\n" + "=" * 68)
    print(f"{'Moteur d_inférence CPU (Batch=1)':<32} | {'Moy (ms)':>8} | {'P50 (ms)':>8} | {'P95 (ms)':>8} | {'FPS':>7}")
    print("-" * 68)
    for name, arr in [
        ("PyTorch eager (FP32)", lat_torch),
        ("ONNX Runtime (FP32)", lat_fp32),
        ("ONNX Runtime (Dynamic INT8)", lat_int8),
    ]:
        mean_ms = float(np.mean(arr))
        p50_ms = float(np.percentile(arr, 50))
        p95_ms = float(np.percentile(arr, 95))
        fps = 1000.0 / max(mean_ms, 1e-6)
        print(f"{name:<32} | {mean_ms:8.3f} | {p50_ms:8.3f} | {p95_ms:8.3f} | {fps:7.0f}")
    print("=" * 68)

    return {
        "pytorch_fp32_mean_ms": float(np.mean(lat_torch)),
        "onnx_fp32_mean_ms": float(np.mean(lat_fp32)),
        "onnx_int8_mean_ms": float(np.mean(lat_int8)),
        "max_diff_fp32": max_diff_fp32,
        "max_diff_int8": max_diff_int8,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX + Quantization INT8 + Benchmark CPU")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/state_estimator.pt",
        help="Chemin du checkpoint PyTorch",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=500,
        help="Nombre d'itérations pour la mesure de latence CPU",
    )
    args = parser.parse_args()
    export_and_quantize_onnx(checkpoint_path=args.checkpoint, num_benchmark_runs=args.runs)


if __name__ == "__main__":
    main()
