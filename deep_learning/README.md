# Phase VII | Neural network templates

Run from the repository root in a fresh Python 3.12 environment. The CPU examples use no downloads after installation. Install the appropriate CUDA wheel instead if needed.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-neural.txt
python -m deep_learning.data --seed 42 --n 128 --noise .15
python -m deep_learning.lab
python -m deep_learning.train --epochs 20 --trials 2 --track
python -m deep_learning.plots
python -m unittest discover -s deep_learning/tests -v
sqlite3 outputs/vii/runs.db < deep_learning/compare.sql
```

## Choose an entry point

| Module | Inputs and purpose |
|---|---|
| data | Change width, sequence steps, image size, noise, seed and imbalance threshold. The CLI exports a tensor dictionary to outputs/vii/fixtures.pt. Other demos generate independent in-memory defaults. Keep width 8 and images 16 by 16 for the supplied networks. |
| models.Vision | Noisy horizontal and vertical bars. CNN, stacked VGG-style convolutions, residual blocks, EfficientNet-style inverted bottlenecks with squeeze-excitation, ViT patch projection, CNN-LSTM, CNN-Transformer and CNN-attention. |
| models.Sequence | Predict the next two channels of a noisy harmonic sequence with spikes. RNN, LSTM, GRU and causal dilated TCN. |
| models.Language | Classify synthetic token streams by token presence with self-attention or an encoder. Predict shifted tokens with masked decoder-only attention or prefix-conditioned encoder-decoder attention. Maximum 64 input positions. |
| models.Graph | GCN, single-head GAT and mean GraphSAGE on a two-community graph. Transductive node training uses half the labels. For link prediction, pass only the adjacency returned by data.link_split into message passing. Dense adjacency costs quadratic memory. |
| lab | Batch perceptron, MLP, autoencoder, diagonal Gaussian VAE, contrastive views, JEPA-style latent prediction across feature blocks with a moving target, GAN and conditional GAN with separate updates, diffusion noise prediction and a PINN solving u' + u = 0 with u(0) = 1. |
| train | Full tabular MLP example with correlated columns and interaction effects. Stratified 60/20/20 split, AdamW, gradient clipping, StepLR, early stopping, optional Optuna search, checkpoint restore and logistic regression baseline. |
| plots | Default MLP run with loss curves, held-out confusion matrix, ROC and precision-recall, training gradients, validation activations, PCA, t-SNE and UMAP. A separate trained CNN-attention example produces attention and Grad-CAM maps. |

The 29 lab rows are small architectural exercises. They use one update per objective except three JEPA updates. The diffusion example trains a denoising objective only. The compact variants omit full published depths and pretrained weights. Compare parameter counts in models.csv. Single-step timings include optimizer setup and warmup. Losses use different units. Attention and saliency maps describe model behavior and cannot establish causality.

Only train automatically selects CUDA. The validation criterion is cross entropy. The test set is outside Optuna. Keep it separate when extending the templates. Each train invocation overwrites best.pt, while runs.db accumulates results. Use separate output directories for independent studies. The checkpoint contains optimizer, scheduler and model state, without the loader RNG state needed for exact replay. The --track option uses a local MLflow SQLite database. The plots command keeps its default fit separate under plot_fit.

## Alternative framework smoke tests

Each example checks a finite regression loss and changed predictions. Use separate environments for Keras and Flax. R Torch requires its native backend.

```sh
pip install tensorflow-cpu
python -m deep_learning.frameworks keras
# In another environment
pip install flax optax jax
python -m deep_learning.frameworks flax
Rscript -e 'install.packages("torch", repos="https://cloud.r-project.org"); torch::install_torch()'
Rscript deep_learning/torch.R
```

## Further reading

[PyTorch transformer layers](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html) |
[Keras Sequential](https://www.tensorflow.org/api_docs/python/tf/keras/Sequential) |
[Flax Linen](https://flax-linen.readthedocs.io/) |
[R Torch](https://torch.mlverse.org/docs/reference/optim_adam) |
[JEPA research code](https://github.com/facebookresearch/jepa) |
[Architecture map](../docs/architecture.md)
