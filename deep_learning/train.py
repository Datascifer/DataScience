"""Validation selection, best checkpoint restore and single held-out comparison."""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import torch as t
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import fixtures
from .lab import update
from .models import dense


def split(seed):
    d = fixtures(seed, 512)
    trainval, test = train_test_split(
        np.arange(512), test_size=0.2, random_state=seed, stratify=d["y"]
    )
    train, val = train_test_split(
        trainval, test_size=0.25, random_state=seed, stratify=d["y"][trainval]
    )
    return d["x"], d["y"], train, val, test


def fit(data, seed, epochs, lr, device, checkpoint, patience=5):
    x, y, tr, va, _ = data
    t.manual_seed(seed)
    model = dense(8, 2).to(device)
    opt = t.optim.AdamW(model.parameters(), lr=lr)
    scheduler = t.optim.lr_scheduler.StepLR(opt, 5, 0.7)
    loader = DataLoader(TensorDataset(x[tr], y[tr]), batch_size=32, shuffle=True)
    history = []
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        total = 0
        for a, b in loader:
            total += len(b) * update(
                model, F.cross_entropy(model(a.to(device)), b.to(device)), opt
            )
        model.eval()
        with t.no_grad():
            val = F.cross_entropy(model(x[va].to(device)), y[va].to(device)).item()
        history.append((total / len(tr), val))
        scheduler.step()
        if val < best:
            best, last = val, epoch
            t.save(
                {
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": epoch,
                    "seed": seed,
                    "lr": lr,
                },
                checkpoint,
            )
        elif epoch - last >= patience:
            break
    saved = t.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    opt.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    with t.no_grad():
        assert np.isclose(
            best, F.cross_entropy(model(x[va].to(device)), y[va].to(device)).item()
        )
    return model.cpu(), best, history


def run(seed=42, epochs=20, trials=0, track=False, out="outputs/vii"):
    if epochs < 1 or trials < 0:
        raise ValueError("Invalid training budget")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    data = split(seed)
    device = "cuda" if t.cuda.is_available() else "cpu"
    lr = 0.01
    if trials:
        import optuna

        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(
            lambda trial: fit(
                data,
                seed,
                epochs,
                trial.suggest_float("lr", 0.001, 0.05, log=True),
                device,
                out / "trial.pt",
            )[1],
            n_trials=trials,
        )
        lr = study.best_params["lr"]
    model, best, history = fit(data, seed, epochs, lr, device, out / "best.pt")
    x, y, tr, _va, te = data
    with t.no_grad():
        prob = model(x[te]).softmax(1)[:, 1].numpy()
    baseline = LogisticRegression().fit(x[tr], y[tr]).score(x[te], y[te])
    metrics = {
        "validation_loss": best,
        "accuracy": float(((prob >= 0.5) == y[te].numpy()).mean()),
        "logistic": float(baseline),
    }
    with sqlite3.connect(out / "runs.db") as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS runs(seed INTEGER, lr REAL, validation_loss REAL, accuracy REAL, logistic REAL)"
        )
        db.execute("INSERT INTO runs VALUES (?,?,?,?,?)", (seed, lr, *metrics.values()))
    if track:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///" + str((out / "tracking.db").resolve()))
        with mlflow.start_run():
            mlflow.log_params(
                {"seed": seed, "lr": lr, "epochs": epochs, "device": device}
            )
            mlflow.log_metrics(metrics)
    print(metrics)
    return model, data, history, prob


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--track", action="store_true")
    run(**vars(p.parse_args()))
