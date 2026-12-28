# Benchmark protocol

Use a clean Python 3.12 environment with PyTorch 2.5–2.x, NumPy 2.0–2.3, Pillow and base R. Select the [PyTorch build](https://pytorch.org/get-started/locally/) for your driver. The [CPU workflow](../.github/workflows/labs.yml) gives the tested installation order.

```sh
python -m unittest benchmarks.test_run -v
python -m benchmarks.run
Rscript benchmarks/check.R outputs/benchmarks/cpu
```

The [Phase VII fixtures](../deep_learning/data.py) supply eight-feature rows for the dense network and 16×16 synthetic stripes for the small residual and vision transformer models. These workloads differ. Compare batch sizes and devices within a model. They measure execution costs on untrained networks and say nothing about predictive accuracy.

Each model runs inference and complete SGD steps at batch sizes 1, 32 and 128. After five warmups, each cell records 50 wall times in milliseconds. A training step includes gradient clearing, forward pass, cross entropy, backward pass and parameter update. Each cell starts from the same weights for that model. Timings exclude data generation and host-to-device transfer. GPU [synchronization](https://docs.pytorch.org/docs/stable/generated/torch.cuda.synchronize.html) brackets every measurement. Peak CUDA memory is the high-water mark of allocated PyTorch tensor bytes during the measured loop, including resident tensors.

The default matrix fixes seed 42 and one PyTorch intra-op thread. R independently verifies all 900 measurements, the median, linear p95 and throughput (batch size × 1000 / mean milliseconds). The latency chart uses logarithmic axes. Inspect environment.json before comparing runs. Shared runners have variable load. Use repeated runs on matched hardware for regression decisions. Custom runs accept --seed, --batches, --warmup and --repeats. The R check expects the standard release matrix.

## NVIDIA validation

```sh
python -m benchmarks.run --device cuda
Rscript benchmarks/check.R outputs/benchmarks/cuda
```

The CUDA path requires an available device. It compares FP32 logits, loss, gradients and parameters after one update with CPU at relative tolerance 0.001 and absolute tolerance 0.00002. Nonfinite or mismatched results fail. CPU-only runs check repeatability. A failed run may leave an earlier output directory, so consume results only on success.

For [manual GitHub validation](../.github/workflows/cuda.yml), set the repository variable CUDA_RUNNER to the unique label of an isolated, disposable Linux NVIDIA runner with the dependencies above and nvidia-smi. Dispatch from main. No pull request triggers GPU jobs. Only successful runs upload the CUDA report. The v1.1.0 release includes CPU measurements only.
