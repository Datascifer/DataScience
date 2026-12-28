"""Daily chronological schema; unknown columns fail rather than leak."""
from pathlib import Path
import numpy as np
import pandas as pd
from data.generate_phase_v import DATA_DIR,SCENARIOS

METADATA={"anomaly_event","change_point","true_variance"}
FEATURES={"target","companion","x_known"}


def load_data(scenario, path=None):
    if scenario not in SCENARIOS: raise ValueError(f"Unknown scenario {scenario}")
    return validate(pd.read_csv(Path(path) if path else DATA_DIR/f"{scenario}.csv"))


def validate(frame):
    if frame.columns.duplicated().any() or not {"timestamp","target"}<=set(frame):
        raise ValueError("Unique timestamp and target columns required")
    if set(frame)-({"timestamp"}|FEATURES|METADATA): raise ValueError("Unexpected columns; explicitly map input schema")
    out=frame.copy()
    out["timestamp"]=pd.to_datetime(out.timestamp,errors="raise",utc=True).dt.tz_convert(None)
    if len(out)<30 or out.timestamp.isna().any() or not out.timestamp.is_monotonic_increasing or out.timestamp.duplicated().any():
        raise ValueError("Require at least 30 unique, increasing timestamps")
    if not (out.timestamp.diff().iloc[1:]==pd.Timedelta(days=1)).all():
        raise ValueError("This template requires regular daily data; resample deliberately before using")
    for col in set(out)-{"timestamp"}:
        if not pd.api.types.is_numeric_dtype(out[col]) or not np.isfinite(out[col]).all():
            raise ValueError(f"{col} must be finite numeric, no implicit interpolation")
    for col in {"anomaly_event","change_point"}&set(out):
        if not out[col].isin([0,1]).all(): raise ValueError(f"{col} must be binary")
    if "true_variance" in out and not (out.true_variance>0).all(): raise ValueError("True variance must be positive")
    return out.reset_index(drop=True)


def expanding_splits(n, horizon=14, folds=3, gap=0, window=None, min_train=36):
    """Nonoverlapping validation blocks, increasing origins; gap never observed."""
    if min(horizon,folds)<1 or gap<0 or (window is not None and window<min_train):
        raise ValueError("Invalid horizon/folds/gap/window")
    first=n-folds*horizon
    if first-gap<min_train: raise ValueError("Insufficient training history")
    for i in range(folds):
        start=first+i*horizon
        end=start-gap
        tr_start=0 if window is None else max(0,end-window)
        if end-tr_start<min_train: raise ValueError("Insufficient training history")
        yield slice(tr_start,end),slice(start,start+horizon)
