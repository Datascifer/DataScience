# Phase IV synthetic datasets

Ten fixtures with seed 44 and 240 rows per file (2,400 total). All observations
are invented, not real-world observations. Regenerate from the repository root:

```bash
python -m data.generate_phase_iv
python -m data.generate_phase_iv --n 1200 --seed 123 --output-dir outputs/custom_clusters
```

Choose a number of rows divisible by 12 and at least 120. CSV floating-point
values are rounded to eight decimal places.

| File | Predictors | Reference |
|---|---|---|
| spherical.csv | x1–x2; 3 separated Gaussian blobs | 3 nominal labels |
| anisotropic.csv | x1–x2; affine-transformed blobs | 3 labels |
| moons.csv | x1–x2; noisy interlocking half circles | 2 labels |
| circles.csv | x1–x2; concentric rings | 2 labels |
| varying_density.csv | x1–x2; unequal Gaussian cluster dispersion | 3 labels |
| background_noise.csv | x1–x2; 3 blobs and uniform injected background | 3 labels plus -1 (40 default rows) |
| high_dimensional.csv | x1–x16; 4 signal, 4 redundant, 8 independent noise variables | 3 labels |
| nonnegative_counts.csv | x1–x12; three Poisson-rate profiles | 3 dominant profiles |
| swiss_roll.csv | x1–x3; noisy continuous manifold | continuous latent_coordinate, no classes |
| null.csv | x1–x2; single independent standard Gaussian cloud | no classes |

`row_id` is a unique per-file integer. The optional `reference_label` and
`latent_coordinate` are evaluation/plotting metadata. They are excluded from
every fitted clustering and embedding model. A reference label need not be an
obvious geometric cluster, and injected uniform background can land inside a
real blob by chance. The null and Swiss roll files intentionally have no
discrete ground truth. Never assign a reference label merely to make a metric
available.
