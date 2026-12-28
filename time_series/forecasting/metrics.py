"""Point and native probabilistic forecast metrics, with train-only MASE scaling."""

import numpy as np


def metrics(actual, pred, train, period, lo=None, hi=None):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(pred, dtype=float)
    y = np.asarray(train, dtype=float)
    if (
        a.size == 0
        or a.shape != p.shape
        or a.ndim != 1
        or not np.isfinite(a).all()
        or not np.isfinite(p).all()
    ):
        raise ValueError("Actual and prediction arrays must be matching finite vectors")
    if (
        isinstance(period, (bool, np.bool_))
        or not isinstance(period, (int, np.integer))
        or y.ndim != 1
        or not 1 <= period < len(y)
        or not np.isfinite(y).all()
    ):
        raise ValueError(
            "Train-only MASE scale requires finite history longer than period"
        )
    abs_e = np.abs(a - p)
    den = np.abs(a) + np.abs(p)
    smape = np.divide(2 * abs_e, den, out=np.zeros_like(abs_e), where=den > 0)
    scale = np.mean(np.abs(y[period:] - y[:-period]))
    result = {
        "mae": float(abs_e.mean()),
        "rmse": float(np.sqrt(np.mean((a - p) ** 2))),
        "smape_percent": float(100 * smape.mean()),
        "mase": float(abs_e.mean() / scale) if scale > 0 else np.nan,
        "interval_coverage": np.nan,
        "mean_interval_width": np.nan,
    }
    if (lo is None) != (hi is None):
        raise ValueError("Both interval bounds are required")
    if lo is not None:
        lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        if lo.shape != a.shape or hi.shape != a.shape:
            raise ValueError("Prediction interval shape mismatch")
        if np.isfinite(lo).all() and np.isfinite(hi).all():
            if (lo > hi).any():
                raise ValueError("Reversed prediction interval")
            result.update(
                interval_coverage=float(np.mean((a >= lo) & (a <= hi))),
                mean_interval_width=float(np.mean(hi - lo)),
            )
        elif not (np.isnan(lo).all() and np.isnan(hi).all()):
            raise ValueError("Interval bounds must be finite or entirely unavailable")
    return result
