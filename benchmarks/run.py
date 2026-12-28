"""Single-thread FP32 model benchmarks with explicit CUDA verification."""

import argparse
import copy
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from deep_learning.data import fixtures
from deep_learning.models import Vision, dense

MODELS = {
    "dense": lambda: dense(8, 2),
    "resnet": lambda: Vision("resnet"),
    "vit": lambda: Vision("vit"),
}


def validate(model, x, y, device):
    """Check forward, loss, backward and a single SGD update against CPU."""

    def step(net):
        logits = net(x.to(next(net.parameters()).device))
        loss = cross_entropy(logits, y.to(logits.device))
        loss.backward()
        gradients = torch.cat([p.grad.flatten() for p in net.parameters()])
        torch.optim.SGD(net.parameters(), lr=0.01).step()
        return [
            v.detach().cpu()
            for v in (
                logits,
                loss,
                gradients,
                torch.nn.utils.parameters_to_vector(net.parameters()),
            )
        ]

    expected = step(copy.deepcopy(model))
    actual = step(copy.deepcopy(model).to(device))
    for a, b in zip(actual, expected):
        if not torch.isfinite(a).all():
            raise ArithmeticError("Nonfinite validation result")
        torch.testing.assert_close(a, b, rtol=1e-3, atol=2e-5)
    return max(float((a - b).abs().max()) for a, b in zip(actual, expected))


def measure(model, x, y, mode, device, warmup, repeats):
    net = copy.deepcopy(model).to(device)
    net.train(mode == "train")
    x, y = x.to(device), y.to(device)
    opt = torch.optim.SGD(net.parameters(), lr=0.01)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def step():
        if mode == "train":
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(x), y)
            loss.backward()
            opt.step()
            return loss.detach()
        with torch.inference_mode():
            return net(x)

    for _ in range(warmup):
        step()
    sync()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter_ns()
        result = step()
        sync()
        times.append((time.perf_counter_ns() - start) / 1e6)
        if not torch.isfinite(result).all():
            raise ArithmeticError("Nonfinite output")
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    return times, peak


def run(out, device="cpu", batches=(1, 32, 128), warmup=5, repeats=50, seed=42):
    if (
        device not in ("cpu", "cuda")
        or not batches
        or min(batches) < 1
        or max(batches) > 512
        or len(set(batches)) != len(batches)
        or repeats < 2
        or warmup < 1
    ):
        raise ValueError(
            "Require unique batches 1..512, warmup >=1 and repetitions >=2"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. No CPU fallback.")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    data = fixtures(seed, n=max(128, max(batches)))
    summary = []
    raw = []
    for name, build in MODELS.items():
        net = build()
        x, y = (
            (data["x"], data["y"])
            if name == "dense"
            else (data["images"], data["classes"])
        )
        for batch in batches:
            error = validate(net, x[:batch], y[:batch], device)
            for mode in ("inference", "train"):
                times, peak = measure(
                    net, x[:batch], y[:batch], mode, device, warmup, repeats
                )
                key = {"model": name, "batch": batch, "mode": mode, "device": device}
                raw.extend(
                    dict(**key, iteration=i + 1, ms=t) for i, t in enumerate(times)
                )
                summary.append(
                    dict(
                        **key,
                        median_ms=np.median(times),
                        p95_ms=np.percentile(times, 95),
                        items_per_s=batch * 1000 / np.mean(times),
                        peak_allocated_bytes=peak,
                        max_abs_error=error,
                    )
                )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("samples", raw), ("summary", summary)):
        with (out / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    metadata = {
        "cpu": cpu,
        "device": device,
        "seed": seed,
        "warmup": warmup,
        "repeats": repeats,
        "batches": batches,
        "python": platform.python_version(),
        "system": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "parity": "passed" if device == "cuda" else "CPU repeatability only",
    }
    (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 32, 128])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    run(Path("outputs/benchmarks") / args.device, **vars(args))
