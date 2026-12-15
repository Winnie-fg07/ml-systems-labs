import os
import io
import json
import time
import copy
import statistics
import platform

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse the exact CNN, Fashion-MNIST split, preprocessing and training code from Lab 7.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LAB7_SRC = os.path.join(ROOT, "lab07", "src")
sys_path_added = False
import sys
if LAB7_SRC not in sys.path:
    sys.path.insert(0, LAB7_SRC)
    sys_path_added = True
import lab7

LAB08 = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(LAB08, "results")
MODELS = os.path.join(LAB08, "models")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

BACKEND = "fbgemm"
CALIBRATION_COUNT = 500
SEED = 42


def set_backend():
    supported = torch.backends.quantized.supported_engines
    if BACKEND not in supported:
        raise RuntimeError(
            f"Quantization backend {BACKEND!r} is unavailable. "
            f"Supported engines: {supported}"
        )
    torch.backends.quantized.engine = BACKEND
    print("Quantized CPU backend:", torch.backends.quantized.engine)


def model_size_kb(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 1024.0


def evaluate(model, x, y, batch_size=512):
    model.eval()
    correct = 0
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            xb = x[start:start + batch_size].cpu()
            yb = y[start:start + batch_size].cpu()
            logits = model(xb)
            correct += (logits.argmax(1) == yb).sum().item()
    return correct / len(x)


def latency_ms(model, x, batch_size=1, warmup=10, runs=60):
    model.eval()
    xb = x[:batch_size].cpu()
    timings = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(xb)
        for _ in range(runs):
            start = time.perf_counter()
            model(xb)
            timings.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(timings)


def save_state_dict(model, filename):
    torch.save(model.state_dict(), os.path.join(MODELS, filename))


def manual_quantization(model):
    # Use the first convolution's weights; output-channel dimension is axis 0.
    weights = model.conv1.weight.detach().cpu().float()
    results = {}
    for bits in (8, 4, 2):
        qmax = (2 ** (bits - 1)) - 1

        # Symmetric per-tensor quantization, zero-point = 0.
        scale = weights.abs().max().clamp_min(1e-12) / qmax
        q = torch.round(weights / scale).clamp(-qmax, qmax)
        reconstructed = q * scale
        per_tensor_mse = torch.mean((weights - reconstructed) ** 2).item()

        # Symmetric per-output-channel quantization, zero-point = 0.
        channel_max = weights.abs().amax(dim=(1, 2, 3), keepdim=True)
        channel_scale = channel_max.clamp_min(1e-12) / qmax
        qc = torch.round(weights / channel_scale).clamp(-qmax, qmax)
        reconstructed_c = qc * channel_scale
        per_channel_mse = torch.mean((weights - reconstructed_c) ** 2).item()

        results[f"{bits}_bit"] = {
            "qmax": qmax,
            "per_tensor_mse": per_tensor_mse,
            "per_channel_mse": per_channel_mse,
        }
        print(
            f"{bits}-bit: per-tensor MSE={per_tensor_mse:.10f}; "
            f"per-channel MSE={per_channel_mse:.10f}"
        )
    return results


def dynamic_quantize(model):
    model_copy = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(
        model_copy, {nn.Linear}, dtype=torch.qint8
    )


class QuantizableCNN(nn.Module):
    """Same Lab 7 CNN, arranged as modules for eager static quantization."""
    def __init__(self, c1=32, c2=64, hidden=320):
        super().__init__()
        self.quant = torch.ao.quantization.QuantStub()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten(1)
        self.fc1 = nn.Linear(c2 * 49, hidden)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 10)
        self.dequant = torch.ao.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return self.dequant(x)


def make_static_quantized(model, calibration_x):
    qmodel = QuantizableCNN(
        model.conv1.out_channels,
        model.conv2.out_channels,
        model.fc1.out_features,
    ).cpu().eval()

    qmodel.conv1.load_state_dict(model.conv1.state_dict())
    qmodel.conv2.load_state_dict(model.conv2.state_dict())
    qmodel.fc1.load_state_dict(model.fc1.state_dict())
    qmodel.fc2.load_state_dict(model.fc2.state_dict())

    # Fuse Conv+ReLU and Linear+ReLU before preparing observers.
    torch.ao.quantization.fuse_modules(
        qmodel,
        [["conv1", "relu1"], ["conv2", "relu2"], ["fc1", "relu3"]],
        inplace=True,
    )
    qmodel.qconfig = torch.ao.quantization.get_default_qconfig(BACKEND)
    torch.ao.quantization.prepare(qmodel, inplace=True)

    # Calibrate with 500 randomly selected images from the training split.
    with torch.inference_mode():
        for start in range(0, len(calibration_x), 50):
            qmodel(calibration_x[start:start + 50].cpu())

    torch.ao.quantization.convert(qmodel, inplace=True)
    return qmodel.eval()


def export_and_check_onnx(model, example_x, test_x):
    onnx_path = os.path.join(RESULTS, "baseline.onnx")
    model = model.cpu().eval()
    dummy = example_x[:1].cpu()

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )

    import onnx
    import onnxruntime as ort

    graph = onnx.load(onnx_path)
    onnx.checker.check_model(graph)

    session = ort.InferenceSession(
        onnx_path, providers=["CPUExecutionProvider"]
    )
    sample = test_x[:128].cpu().numpy().astype(np.float32)
    with torch.inference_mode():
        torch_output = model(torch.from_numpy(sample)).cpu().numpy()
    ort_output = session.run(["logits"], {"input": sample})[0]
    max_abs_error = float(np.max(np.abs(torch_output - ort_output)))

    # ONNX Runtime latency, batch 1, median after warm-up.
    one = sample[:1]
    for _ in range(10):
        session.run(["logits"], {"input": one})
    times = []
    for _ in range(60):
        start = time.perf_counter()
        session.run(["logits"], {"input": one})
        times.append((time.perf_counter() - start) * 1000.0)

    return {
        "path": onnx_path,
        "max_absolute_error": max_abs_error,
        "agreement_below_1e-4": max_abs_error < 1e-4,
        "onnxruntime_batch1_latency_ms": statistics.median(times),
        "onnx_size_kb": os.path.getsize(onnx_path) / 1024.0,
    }


def record_variant(name, model, test_x, test_y):
    row = {
        "model": name,
        "test_accuracy": evaluate(model, test_x, test_y),
        "latency_batch1_ms": latency_ms(model, test_x, batch_size=1),
        "size_kb": model_size_kb(model),
    }
    print(
        f"{name}: accuracy={row['test_accuracy']:.4f}, "
        f"batch-1 latency={row['latency_batch1_ms']:.4f} ms, "
        f"size={row['size_kb']:.1f} KB"
    )
    return row


def create_plots(df):
    # Accuracy versus latency.
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(df["latency_batch1_ms"], df["test_accuracy"])
    for _, row in df.iterrows():
        ax.annotate(
            row["model"],
            (row["latency_batch1_ms"], row["test_accuracy"]),
            fontsize=8,
        )
    ax.set_xlabel("Batch-1 latency (ms; lower is better)")
    ax.set_ylabel("Test accuracy (higher is better)")
    ax.set_title("Accuracy versus latency")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "accuracy_vs_latency.png"), dpi=160)
    plt.close(fig)

    # Accuracy versus serialized state-dict size.
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(df["size_kb"], df["test_accuracy"])
    for _, row in df.iterrows():
        ax.annotate(
            row["model"],
            (row["size_kb"], row["test_accuracy"]),
            fontsize=8,
        )
    ax.set_xlabel("Serialized state-dict size (KB; lower is better)")
    ax.set_ylabel("Test accuracy (higher is better)")
    ax.set_title("Accuracy versus model size")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "accuracy_vs_size.png"), dpi=160)
    plt.close(fig)


def deployment_notes(df):
    baseline_acc = float(df.loc[df.model == "baseline", "test_accuracy"].iloc[0])

    # The thresholds are explicit heuristics, not universal hardware standards.
    accurate = df[df.test_accuracy >= baseline_acc - 0.02]
    if accurate.empty:
        accurate = df

    cloud = df.sort_values("test_accuracy", ascending=False).iloc[0]
    edge = accurate.sort_values("latency_batch1_ms").iloc[0]
    mobile = accurate.sort_values("size_kb").iloc[0]
    tiny = df.sort_values("size_kb").iloc[0]

    lines = [
        "Deployment choices based on this machine's measured results",
        "Heuristic: Edge/Mobile candidates must stay within 2 percentage points of baseline test accuracy.",
        "",
        f"Cloud: {cloud.model} — highest measured test accuracy ({cloud.test_accuracy:.4f}).",
        f"Edge: {edge.model} — fastest batch-1 model within the accuracy threshold ({edge.latency_batch1_ms:.3f} ms).",
        f"Mobile: {mobile.model} — smallest model within the accuracy threshold ({mobile.size_kb:.1f} KB).",
        f"TinyML: {tiny.model} — smallest measured model ({tiny.size_kb:.1f} KB). "
        "This is only a relative candidate; actual TinyML suitability requires target-device memory and operator checks.",
    ]
    with open(os.path.join(RESULTS, "deployment_recommendations.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    set_backend()

    print("Loading Lab 7 Fashion-MNIST data split...")
    data = lab7.get_data()
    x_train, y_train = data["Xtr"], data["ytr"]
    x_test, y_test = data["Xte"], data["yte"]

    checkpoint = os.path.join(ROOT, "lab07", "results", "baseline.pt")
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Expected trained baseline checkpoint: {checkpoint}")

    baseline = lab7.CNN(32, 64, 320)
    baseline.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    baseline.eval()
    print("Loaded baseline:", checkpoint)
    print("Baseline parameter count:", sum(p.numel() for p in baseline.parameters()))

    # Task 1: manual symmetric quantization.
    print("\n=== Task 1: Manual weight quantization ===")
    manual_results = manual_quantization(baseline)

    # Task 2: dynamic quantization of Linear layers.
    print("\n=== Task 2: Dynamic quantization ===")
    dynamic_baseline = dynamic_quantize(baseline)

    # Build the structured-pruned 50% model using the Lab 7 procedure.
    # Lab 7 saved its metrics but did not save this model's weights.
    print("\n=== Rebuilding Lab 7 structured-pruned 50% model ===")
    lab7.set_seed(SEED)
    pruned = lab7.structured_prune(baseline, 0.50)
    lab7.train(pruned, data, epochs=3, tag="Lab 8 rebuild: structured 50%")
    pruned.eval()

    # Build the distilled student using the Lab 7 architecture and loss.
    # Lab 7's distillation command saved summary metrics, not student weights.
    print("\n=== Rebuilding Lab 7 distilled student ===")
    with torch.inference_mode():
        teacher_logits = torch.cat([
            baseline(x_train[i:i + 1000])
            for i in range(0, len(x_train), 1000)
        ])
    lab7.set_seed(SEED)
    distilled = lab7.CNN(16, 32, 64)
    lab7.train(
        distilled,
        data,
        epochs=10,
        teacher_logits=teacher_logits,
        seed=SEED,
        tag="Lab 8 rebuild: distilled student",
    )
    distilled.eval()

    # Quantize the pruned and distilled variants dynamically as well.
    pruned_dynamic = dynamic_quantize(pruned)
    distilled_dynamic = dynamic_quantize(distilled)

    # Task 3: static post-training quantization with 500 random training images.
    print("\n=== Task 3: Static post-training quantization ===")
    generator = torch.Generator().manual_seed(SEED)
    selected = torch.randperm(len(x_train), generator=generator)[:CALIBRATION_COUNT]
    calibration_x = x_train[selected].cpu()
    static_baseline = make_static_quantized(baseline, calibration_x)

    # Task 4: ONNX export and ONNX Runtime validation.
    print("\n=== Task 4: ONNX export and verification ===")
    onnx_results = export_and_check_onnx(baseline, x_train, x_test)
    print("ONNX max absolute error:", onnx_results["max_absolute_error"])
    print("ONNX agreement < 1e-4:", onnx_results["agreement_below_1e-4"])
    print("ONNX Runtime batch-1 latency:", onnx_results["onnxruntime_batch1_latency_ms"], "ms")

    # Task 5: common test-set evaluation, batch-1 latency, and serialized size.
    print("\n=== Task 5: Model comparison ===")
    variants = [
        ("baseline", baseline),
        ("structured_pruned_50pct", pruned),
        ("distilled_student", distilled),
        ("dynamic_quant_baseline", dynamic_baseline),
        ("static_quant_baseline", static_baseline),
        ("pruned_plus_dynamic_quant", pruned_dynamic),
        ("distilled_plus_dynamic_quant", distilled_dynamic),
    ]

    rows = []
    for name, model in variants:
        rows.append(record_variant(name, model, x_test, y_test))
        safe_name = name + ".pt"
        save_state_dict(model, safe_name)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(os.path.join(RESULTS, "comparison.csv"), index=False)
    create_plots(comparison)
    deployment_notes(comparison)

    # Save the baseline model and all measured metrics as a machine-readable record.
    metrics = {
        "dataset": "Fashion-MNIST",
        "input_shape": [1, 1, 28, 28],
        "test_samples": int(len(x_test)),
        "training_samples": int(len(x_train)),
        "quantization_backend": BACKEND,
        "calibration_samples": CALIBRATION_COUNT,
        "manual_quantization": manual_results,
        "onnx": onnx_results,
        "models": rows,
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "platform": platform.platform(),
        },
    }
    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_state_dict(baseline, "baseline_fp32.pt")
    print("\nFinished. Results saved in:", RESULTS)
    print("Important files:")
    print(" - comparison.csv")
    print(" - metrics.json")
    print(" - accuracy_vs_latency.png")
    print(" - accuracy_vs_size.png")
    print(" - baseline.onnx")
    print(" - deployment_recommendations.txt")


if __name__ == "__main__":
    main()
