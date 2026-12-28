"""Compare additive vs interaction-aware regression on a held-out test set."""
import argparse
from pathlib import Path
from visualization.common import save_png
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from data.generate_synthetic import DATA_DIR


def compare_models(df, predictors):
    X_train, X_test, y_train, y_test = train_test_split(
        df[predictors], df["y"], test_size=.25, random_state=42
    )
    models = {
        "additive_linear": LinearRegression(),
        "pairwise_interactions": make_pipeline(
            PolynomialFeatures(degree=2, interaction_only=True, include_bias=False),
            LinearRegression(),
        ),
    }
    results = []
    predictions = pd.DataFrame({"observed": y_test})
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        results.append({
            "model": name, "mae": mean_absolute_error(y_test, pred),
            "rmse": mean_squared_error(y_test, pred) ** .5,
            "r2": r2_score(y_test, pred), "test_rows": len(y_test),
        })
    return pd.DataFrame(results), predictions


def plot_diagnostics(predictions, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for row, name in enumerate(["additive_linear", "pairwise_interactions"]):
        actual = predictions.observed
        predicted = predictions[name]
        lo, hi = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        axes[row, 0].scatter(actual, predicted, alpha=.65)
        axes[row, 0].plot([lo, hi], [lo, hi], linestyle="--", color="black")
        axes[row, 0].set(xlabel="Observed", ylabel="Predicted", title=name)
        axes[row, 1].scatter(predicted, actual - predicted, alpha=.65)
        axes[row, 1].axhline(0, linestyle="--", color="black")
        axes[row, 1].set(xlabel="Predicted", ylabel="Residual (observed - predicted)")
    fig.tight_layout()
    save_png(fig, out / "heldout_regression_diagnostics.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["three_variables", "four_variables"],
                        default="four_variables")
    parser.add_argument("--input", type=Path, help="Override the scenario CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/regression"))
    args = parser.parse_args()
    predictors = ["x", "z"] if args.scenario == "three_variables" else ["x", "z", "w"]
    out = args.output_dir / args.scenario
    out.mkdir(parents=True, exist_ok=True)
    metrics, predictions = compare_models(pd.read_csv(args.input or DATA_DIR / f"{args.scenario}.csv"), predictors)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    plot_diagnostics(predictions, out)
    print(metrics.to_string(index=False))
