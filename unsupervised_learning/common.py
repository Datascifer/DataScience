"""Numeric-only scenario schema, validation and unsupervised preprocessing."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from data.generate_phase_iv import DATA_DIR, SCENARIOS

METADATA = {"row_id", "reference_label", "latent_coordinate"}


def load_data(scenario, path=None):
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    return pd.read_csv(Path(path) if path else DATA_DIR / f"{scenario}.csv")


def features(frame):
    """Return ONLY predictors and separately validate provenance columns.

    Exact schema: contiguous x1, x2, ... and optional recognized metadata.
    Reject unknown columns rather than accidentally training on ground truth.
    """
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate input columns")
    names = [c for c in frame.columns if c not in METADATA]
    if len(names) < 2 or set(names) != {f"x{i+1}" for i in range(len(names))}:
        raise ValueError("Use numeric x1, x2, ... predictors; only recognized metadata is allowed")
    X = frame[[f"x{i+1}" for i in range(len(names))]].copy()
    if len(X) < 30 or not all(pd.api.types.is_numeric_dtype(X[c]) for c in X):
        raise ValueError("Require at least 30 rows and numeric features")
    if X.isna().all().any() or np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Features cannot be entirely missing or infinite")
    if "row_id" in frame and (frame.row_id.isna().any() or not frame.row_id.is_unique):
        raise ValueError("row_id must be nonmissing and unique")
    if "reference_label" in frame:
        y = frame.reference_label
        if not pd.api.types.is_integer_dtype(y) or y.isna().any() or (y < -1).any():
            raise ValueError("Reference labels must be integers >= -1, with -1 for reference noise")
    if "latent_coordinate" in frame:
        c = frame.latent_coordinate
        if not pd.api.types.is_numeric_dtype(c) or not np.isfinite(c).all():
            raise ValueError("latent_coordinate must be finite and numeric")
    return X


def prepare(X, nonnegative=False):
    """Median fill and z-score per fit; NMF uses unscaled nonnegative data."""
    a = SimpleImputer(strategy="median").fit_transform(X)
    if nonnegative:
        if (a < 0).any():
            raise ValueError("NMF requires nonnegative features; do not shift arbitrary data silently")
        return a
    return StandardScaler().fit_transform(a)
