# XI–XX | Reproducible research examples

Run from the repository root in a new Python 3.12 environment. Allow several GB for the CPU wheels and output. No paid service or external model is required.

```sh
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-research.txt
python -m research.run --seed 42 --out outputs/study42
python -m unittest discover -s research/tests -v
Rscript research/check.R
python -c "from research.xiii_vision import backbones; backbones()"
```

The R script reads outputs/research-ci from the test command. Use a fresh output directory per run. The manifest hashes all files there and reports elapsed time and peak Python allocations per phase. Native library and device memory are excluded. Each module exposes run(seed, output_directory) and returns metrics and scatter coordinates. The runner produces research.png, interactive research.html, metrics.json and a short study report. See also the [classification panels](../platform_lab/) and [architecture](../docs/architecture.md).

## Study guide

| Lab | Question, method and check | Limits and scaling |
|---|---|---|
| [XI](xi_science.py) | Can a learned operator predict heat diffusion? Each sine mode k decays by exp(−0.1 k²). Compare a trainable spectral block against identity on 20 held-out signals. For u′=−u, separating variables gives u=exp(−t). Minimize the squared residual plus the initial error for the PINN. Compare a learned Euler field to the withheld tail. | FFT costs O(n log n). GP fitting costs O(n³). The Fourier example has four frequencies. Symbolic regression searches three one-term candidates only. |
| [XII](xii_governance.py) | Can similar selection rates hide different errors? Inspect group ROC and its low-FPR zoom, standardized partial AUC to 0.1 FPR, model card, permutation scores and group gaps at 0.5. | Sorting costs O(n log n). Fixed-seed Laplace noise illustrates a count mechanism. The exported raw sample is not private. |
| [XIII](xiii_vision.py) | How does overlap differ from classification? Compare mask and derived bounding-box intersection over union, examine CBAM-style attention and Grad-CAM, and contrast paired noisy views. | Convolution work scales with image area at fixed channels and kernel. Box extraction expects one object. Glyph curvature labels and contrast groups do not measure human emotions or demographic fairness. ResNet, EfficientNet, ConvNeXt, ViT and Swin use untrained forward checks. |
| [XIV](xiv_graphs.py) | How does message passing affect node predictions? Train GCN, GAT and GraphSAGE on a synthetic community graph. Group facts enter only the typed GraphML export. | Dense adjacency is O(n²). Evaluation is transductive with visible edges. |
| [XV](xv_generation.py) | How do generators differ? For z=(1−t)x₀+tx₁ the training velocity is x₁−x₀. Compare flow integration and diffusion sampling. Match synthetic stripe images to two learned word IDs. | Pairwise nearest-sample diagnostics cost O(n²) and cannot detect all mode collapse. The vocabulary has two words. |
| [XVI](xvi_world.py) | Does latent prediction improve on copying the current state? Compare video error energy to persistence. Image masking, motion-conditioned prediction, moving targets and a variance floor illustrate JEPA principles. | Repeated trajectories stay within splits. Only 16 distinct test trajectories. The conservation check concerns input mass. These are small illustrative predictors, not reproductions of I-JEPA or V-JEPA. |
| [XVII](xvii_agents.py) | Which tools may an agent call? Two deterministic roles check running means against maxima, log decisions and reject disallowed calls. approve_export asks for explicit consent before creating a separate file. | Computing every prefix here is O(n²). This is an in-process demonstration, not a security boundary. The local synthetic run writes audit.json automatically. |
| [XVIII](xviii_finance.py) | Does a long-only minimum-variance allocation beat equal weights on a synthetic suffix? Minimize wᵀΣw with unit weight sum. Compare one-step AR(1) error against zero, and report empirical loss quantiles and tail means. | Covariance uses O(p²) memory. No market data, fees or advice. |
| [XIX](xix_math.py) | How does entropy regularization affect transport? Alternate row and column scaling, verify both marginals, compare to independent coupling, and inspect KL divergence and the tensor Gram spectrum. | Each dense Sinkhorn step costs O(n²). Very small regularizers may require log-domain scaling. |
| [XX](xx_reproduce.py) | Why pair repetitions? Fit linear and quadratic models to identical splits, resample paired MSE reductions and produce [a report](run.py) with a percentile interval. | O(Bn) bootstrap storage. Only this controlled signal is tested. The generated report is a draft experiment record. |

XI also saves pendulum, periodic advection, random paths, logistic growth and chaos, state-space oscillator energy, queue delays, interacting agents, numerical integration, interpolation, evolutionary rate fitting and bootstrap diagnostics. The descriptive panel uses the packaged Iris data and a Shepp–Logan phantom. No clinical inference is intended. Compare the [JAX](ports/decay.py), [Julia](ports/decay.jl) and [MATLAB](ports/decay.m) decay checks. For optional tooling install jax and mcp version 1 in an isolated environment. Launch the aggregate-only stdio tool with python -m research.mcp_server.

Scatter colors encode the reference decay, group, shape, block, generated sign, horizontal motion, running maximum, time, source mass and repetition index respectively. Evaluation uses a shared seed but each lab generates its own data.

## Selected references

Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). [Neural ordinary differential equations](https://arxiv.org/abs/1806.07366). NeurIPS.

Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021). [Fourier neural operator for parametric partial differential equations](https://arxiv.org/abs/2010.08895). ICLR.

Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). [Flow matching for generative modeling](https://arxiv.org/abs/2210.02747). ICLR.

Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). [Self-supervised learning from images with a joint-embedding predictive architecture](https://arxiv.org/abs/2301.08243). CVPR.

Cuturi, M. (2013). [Sinkhorn distances: Lightspeed computation of optimal transport](https://arxiv.org/abs/1306.0895). NeurIPS.
