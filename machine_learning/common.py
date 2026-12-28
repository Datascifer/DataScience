"""Shared scenario schema and held-out split logic; no metadata leakage."""
import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
    GroupKFold, KFold, StratifiedKFold, train_test_split)
from data.generate_phase_iii import DATA_DIR

CLASSIFICATION = ("linear","nonlinear","multiclass","imbalanced","mixed","count_features","high_dimensional")
REGRESSION = ("regression","count_target","positive_target","tweedie_target")
METADATA = ("group_id","is_outlier")  # provenance only, never features


def load_data(scenario, path=None):
    return pd.read_csv(path or DATA_DIR/f"{scenario}.csv")


def features_target(frame):
    if "target" not in frame:
        raise ValueError("A target column is required")
    features=frame.drop(columns=["target",*METADATA],errors="ignore").copy()
    for col in features.select_dtypes(exclude="number"):
        values=features[col].astype(object)
        features[col]=values.where(values.notna(),np.nan)
    return features,frame.target


def split_data(frame, task, grouped=False, seed=44, test_size=.25):
    X,y=features_target(frame)
    if y.isna().any(): raise ValueError("Missing targets are unsupported")
    if task=="classification":
        if not np.issubdtype(y.dtype,np.integer) or not np.array_equal(np.unique(y),np.arange(y.nunique())):
            raise ValueError("Class labels must be contiguous integers starting at 0")
    groups=None
    if grouped:
        if "group_id" not in frame: raise ValueError("group_id required for grouped split")
        groups=frame.group_id
        train,test=next(GroupShuffleSplit(n_splits=1,test_size=test_size,random_state=seed).split(X,y,groups))
    else:
        train,test=train_test_split(np.arange(len(frame)),test_size=test_size,random_state=seed,
            stratify=y if task=="classification" else None)
    if task=="classification" and (y.iloc[train].nunique()!=y.nunique() or y.iloc[test].nunique()!=y.nunique()):
        raise ValueError("Both holdout sets must contain every class; revise grouping or seed")
    return X.iloc[train],X.iloc[test],y.iloc[train],y.iloc[test],None if groups is None else groups.iloc[train]


def make_cv(task, grouped=False, folds=3, seed=44):
    if grouped:
        return StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed) if task=="classification" else GroupKFold(n_splits=folds)
    return StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed) if task=="classification" else KFold(n_splits=folds,shuffle=True,random_state=seed)
