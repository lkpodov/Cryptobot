from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


DEFAULT_DPI = 150


def _save_placeholder(out_path: Path, title: str, reason: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axis("off")
    ax.set_title(title)
    ax.text(0.5, 0.5, f"N/A\n{reason}", ha="center", va="center")
    _save_fig(fig, out_path)


def _save_fig(fig, out_path: Path, dpi: int = DEFAULT_DPI) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, labels: List[str], out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_ylabel("True")
    ax.set_xlabel("Pred")
    _save_fig(fig, out_path)


def save_feature_importance(feature_names: List[str], importances: np.ndarray, out_path: Path, title: str, top_n: int = 30) -> None:
    imp = np.asarray(importances, dtype=float)
    if imp.size == 0 or len(feature_names) == 0:
        _save_placeholder(out_path, title, "empty feature importance")
        return
    idx = np.argsort(imp)[::-1][:top_n]
    names = [feature_names[i] for i in idx]
    vals = imp[idx]

    fig, ax = plt.subplots(figsize=(9, max(5, 0.28 * len(names) + 2)))
    order = np.arange(len(names))[::-1]
    ax.barh(order, vals[::-1], color="#1f77b4")
    ax.set_yticks(order)
    ax.set_yticklabels(names[::-1])
    ax.set_title(title)
    ax.set_xlabel("Importance")
    _save_fig(fig, out_path)


def save_rolling_metrics_plot(rolling_df: pd.DataFrame, out_path: Path, title: str = "Rolling metrics") -> None:
    if rolling_df is None or rolling_df.empty:
        _save_placeholder(out_path, title, "empty rolling metrics")
        return

    df = rolling_df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts")
    metrics = [m for m in ["logloss", "brier", "accuracy", "roc_auc"] if m in df.columns]
    if not metrics:
        _save_placeholder(out_path, title, "no supported columns")
        return

    windows = sorted(df["window"].dropna().unique().tolist()) if "window" in df.columns else []
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    axes = axes.flatten()
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(windows))))

    for ax, metric in zip(axes, metrics):
        if windows:
            for idx, window in enumerate(windows):
                sub = df[df["window"] == window]
                if sub.empty:
                    continue
                ax.plot(sub["ts"], sub[metric], label=f"w={int(window)}", color=colors[idx], linewidth=1.8)
        else:
            ax.plot(df["ts"], df[metric], linewidth=1.8)
        ax.set_title(metric)
        ax.grid(alpha=0.25)
        if metric in ("accuracy", "roc_auc"):
            ax.set_ylim(0.35, 0.75)
    for ax in axes[len(metrics):]:
        ax.axis("off")
    if windows:
        axes[0].legend(loc="best")
    fig.suptitle(title)
    _save_fig(fig, out_path)


def save_binary_model_plots(
    y_true: np.ndarray,
    proba_up: np.ndarray,
    rolling_df: pd.DataFrame,
    out_dir: Path,
    title_prefix: str = "",
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba_up).astype(float)

    roc_path = out_dir / "roc.png"
    pr_path = out_dir / "pr.png"
    cal_path = out_dir / "calibration.png"
    hist_path = out_dir / "proba_hist.png"
    rolling_path = out_dir / "rolling_metrics.png"

    try:
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_predictions(y, p, ax=ax)
        ax.set_title(f"{title_prefix}ROC")
        ax.grid(alpha=0.25)
        _save_fig(fig, roc_path)
    except Exception as e:
        _save_placeholder(roc_path, f"{title_prefix}ROC", str(e))

    try:
        fig, ax = plt.subplots(figsize=(6, 5))
        PrecisionRecallDisplay.from_predictions(y, p, ax=ax)
        ax.set_title(f"{title_prefix}PR")
        ax.grid(alpha=0.25)
        _save_fig(fig, pr_path)
    except Exception as e:
        _save_placeholder(pr_path, f"{title_prefix}PR", str(e))

    try:
        fig, ax = plt.subplots(figsize=(6, 5))
        CalibrationDisplay.from_predictions(y, p, n_bins=10, strategy="quantile", ax=ax)
        ax.set_title(f"{title_prefix}Calibration")
        ax.grid(alpha=0.25)
        _save_fig(fig, cal_path)
    except Exception as e:
        _save_placeholder(cal_path, f"{title_prefix}Calibration", str(e))

    try:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(p[y == 0], bins=25, alpha=0.65, label="DOWN (true)", color="#d62728")
        ax.hist(p[y == 1], bins=25, alpha=0.65, label="UP (true)", color="#2ca02c")
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(f"{title_prefix}P(UP) histogram")
        ax.set_xlabel("P(UP)")
        ax.set_ylabel("Count")
        ax.legend(loc="best")
        ax.grid(alpha=0.2)
        _save_fig(fig, hist_path)
    except Exception as e:
        _save_placeholder(hist_path, f"{title_prefix}P(UP) histogram", str(e))

    try:
        save_rolling_metrics_plot(rolling_df, rolling_path, title=f"{title_prefix}Rolling metrics")
    except Exception as e:
        _save_placeholder(rolling_path, f"{title_prefix}Rolling metrics", str(e))

    return {
        "roc": str(roc_path),
        "pr": str(pr_path),
        "calibration": str(cal_path),
        "proba_hist": str(hist_path),
        "rolling_metrics": str(rolling_path),
    }


def save_contrib_percent_bar(df_percent: pd.DataFrame, out_path: Path, title: str, top_n: int = 25) -> None:
    if df_percent is None or df_percent.empty:
        _save_placeholder(out_path, title, "empty contributions")
        return

    df = df_percent.copy()
    if "feature" not in df.columns or "percent" not in df.columns:
        _save_placeholder(out_path, title, "missing required columns")
        return

    if "contrib" in df.columns:
        signed = np.sign(df["contrib"].astype(float).values) * df["percent"].astype(float).values
    else:
        signed = df["percent"].astype(float).values

    if top_n and len(df) > top_n:
        df = df.iloc[:top_n].copy()
        signed = signed[:top_n]

    names = df["feature"].astype(str).values
    colors = ["#2ca02c" if x >= 0 else "#d62728" for x in signed[::-1]]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.28 * len(names) + 2)))
    order = np.arange(len(names))[::-1]
    ax.barh(order, signed[::-1], color=colors)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.set_yticks(order)
    ax.set_yticklabels(names[::-1])
    ax.set_title(title)
    ax.set_xlabel("Signed influence (%)")
    ax.grid(alpha=0.2, axis="x")
    _save_fig(fig, out_path)


def save_member_influence_bar(member_df: pd.DataFrame, out_path: Path, title: str) -> None:
    if member_df is None or member_df.empty:
        _save_placeholder(out_path, title, "empty member influence")
        return
    req = {"member", "weight", "proba_up", "weighted_proba"}
    if not req.issubset(set(member_df.columns)):
        _save_placeholder(out_path, title, f"missing columns: {sorted(req - set(member_df.columns))}")
        return

    df = member_df.copy().sort_values("weighted_proba", ascending=False)
    names = df["member"].astype(str).values
    vals = df["weighted_proba"].astype(float).values
    fig, ax = plt.subplots(figsize=(9, max(4, 0.28 * len(names) + 2)))
    order = np.arange(len(names))[::-1]
    ax.barh(order, vals[::-1], color="#1f77b4")
    ax.set_yticks(order)
    ax.set_yticklabels(names[::-1])
    ax.set_title(title)
    ax.set_xlabel("Weight x P(UP)")
    ax.grid(alpha=0.2, axis="x")
    _save_fig(fig, out_path)


def save_model_leaderboard_plot(df: pd.DataFrame, out_path: Path, title: str = "Holdout leaderboard") -> None:
    if df is None or df.empty:
        _save_placeholder(out_path, title, "empty leaderboard")
        return
    use = df.copy()
    if "split" in use.columns:
        use = use[use["split"] == "holdout"]
    if use.empty or "model" not in use.columns:
        _save_placeholder(out_path, title, "missing holdout rows")
        return
    use = use.sort_values("logloss")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].barh(use["model"], use["logloss"], color="#1f77b4")
    axes[0].set_title("Logloss (lower is better)")
    axes[0].grid(alpha=0.2, axis="x")
    axes[1].barh(use["model"], use["accuracy"], color="#2ca02c")
    axes[1].set_title("Accuracy")
    axes[1].set_xlim(0.45, max(0.6, float(use["accuracy"].max()) + 0.03))
    axes[1].grid(alpha=0.2, axis="x")
    fig.suptitle(title)
    _save_fig(fig, out_path)


def save_generalization_gap_plot(df: pd.DataFrame, out_path: Path, title: str = "CV vs holdout") -> None:
    if df is None or df.empty or "split" not in df.columns:
        _save_placeholder(out_path, title, "empty generalization data")
        return
    cv = df[df["split"] == "cv_mean"].set_index("model")
    hold = df[df["split"] == "holdout"].set_index("model")
    common = [m for m in cv.index if m in hold.index]
    if not common:
        _save_placeholder(out_path, title, "no common models")
        return
    comp = pd.DataFrame(
        {
            "cv_logloss": cv.loc[common, "logloss"],
            "holdout_logloss": hold.loc[common, "logloss"],
            "cv_accuracy": cv.loc[common, "accuracy"],
            "holdout_accuracy": hold.loc[common, "accuracy"],
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(common))
    w = 0.38
    axes[0].bar(x - w / 2, comp["cv_logloss"], width=w, label="CV", color="#1f77b4")
    axes[0].bar(x + w / 2, comp["holdout_logloss"], width=w, label="Holdout", color="#ff7f0e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(common, rotation=30, ha="right")
    axes[0].set_title("Logloss")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.2, axis="y")
    axes[1].bar(x - w / 2, comp["cv_accuracy"], width=w, label="CV", color="#1f77b4")
    axes[1].bar(x + w / 2, comp["holdout_accuracy"], width=w, label="Holdout", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(common, rotation=30, ha="right")
    axes[1].set_title("Accuracy")
    axes[1].set_ylim(0.45, max(0.6, float(comp[["cv_accuracy", "holdout_accuracy"]].max().max()) + 0.03))
    axes[1].grid(alpha=0.2, axis="y")
    fig.suptitle(title)
    _save_fig(fig, out_path)


def save_source_coverage_plot(df: pd.DataFrame, out_path: Path, title: str = "Source coverage") -> None:
    if df is None or df.empty:
        _save_placeholder(out_path, title, "empty source diagnostics")
        return
    use = df.copy()
    use = use.sort_values(["recent_only", "recent_non_nan_frac", "global_non_nan_frac"], ascending=[True, False, False])
    labels = use["source"].astype(str).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, 0.32 * len(labels) + 2)))
    order = np.arange(len(labels))[::-1]
    axes[0].barh(order, use["global_non_nan_frac"].astype(float).values[::-1], color="#1f77b4", label="global")
    axes[0].barh(order, use["recent_non_nan_frac"].astype(float).values[::-1], color="#2ca02c", alpha=0.7, label="recent")
    axes[0].set_yticks(order)
    axes[0].set_yticklabels(labels[::-1])
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_title("Coverage")
    axes[0].legend(loc="best")
    axes[0].grid(alpha=0.2, axis="x")
    ages = use["effective_age_days"].fillna(0).astype(float).values[::-1]
    colors = ["#d62728" if bool(x) else "#1f77b4" for x in use["recent_only"].astype(bool).values[::-1]]
    axes[1].barh(order, ages, color=colors)
    axes[1].set_yticks(order)
    axes[1].set_yticklabels(labels[::-1])
    axes[1].set_title("Effective age (days)")
    axes[1].grid(alpha=0.2, axis="x")
    fig.suptitle(title)
    _save_fig(fig, out_path)


def save_nan_summary_plot(df: pd.DataFrame, out_path: Path, title: str = "Top sparse features") -> None:
    if df is None or df.empty:
        _save_placeholder(out_path, title, "empty NaN summary")
        return
    use = df.copy().sort_values("nan_frac", ascending=False)
    labels = use["column"].astype(str).tolist()
    vals = use["nan_frac"].astype(float).values
    fig, ax = plt.subplots(figsize=(10, max(5, 0.28 * len(labels) + 2)))
    order = np.arange(len(labels))[::-1]
    ax.barh(order, vals[::-1], color="#d62728")
    ax.set_yticks(order)
    ax.set_yticklabels(labels[::-1])
    ax.set_xlim(0.0, 1.0)
    ax.set_title(title)
    ax.set_xlabel("NaN fraction")
    ax.grid(alpha=0.2, axis="x")
    _save_fig(fig, out_path)


def save_confidence_coverage_plot(df: pd.DataFrame, out_path: Path, title: str = "Confidence vs coverage") -> None:
    if df is None or df.empty:
        _save_placeholder(out_path, title, "empty confidence diagnostics")
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for model, sub in df.groupby("model"):
        sub = sub.sort_values("threshold")
        axes[0].plot(sub["threshold"], sub["coverage"], marker="o", label=model)
        if "accuracy" in sub.columns:
            axes[1].plot(sub["threshold"], sub["accuracy"], marker="o", label=model)
    axes[0].set_title("Coverage")
    axes[0].set_xlabel("Confidence threshold")
    axes[0].set_ylabel("Coverage")
    axes[0].grid(alpha=0.2)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Confidence threshold")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.45, 0.75)
    axes[1].grid(alpha=0.2)
    axes[0].legend(loc="best")
    fig.suptitle(title)
    _save_fig(fig, out_path)


def save_feature_importance_summary_plot(df: pd.DataFrame, out_path: Path, title: str = "Top features across models", top_n: int = 20) -> None:
    if df is None or df.empty:
        _save_placeholder(out_path, title, "empty feature importance summary")
        return
    use = df.copy()
    use["importance"] = pd.to_numeric(use["importance"], errors="coerce")
    use = use.dropna(subset=["importance"])
    if use.empty:
        _save_placeholder(out_path, title, "invalid feature importance")
        return
    use["rank"] = use.groupby("model")["importance"].rank(method="first", ascending=False)
    use["score"] = 1.0 / use["rank"]
    agg = use.groupby("feature", as_index=False)["score"].sum().sort_values("score", ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(10, max(5, 0.28 * len(agg) + 2)))
    order = np.arange(len(agg))[::-1]
    ax.barh(order, agg["score"].astype(float).values[::-1], color="#9467bd")
    ax.set_yticks(order)
    ax.set_yticklabels(agg["feature"].astype(str).values[::-1])
    ax.set_title(title)
    ax.set_xlabel("Aggregated rank score")
    ax.grid(alpha=0.2, axis="x")
    _save_fig(fig, out_path)


def save_monthly_stability_plot(
    df: pd.DataFrame,
    out_path: Path,
    title: str = "Monthly stability",
) -> None:
    if df is None or df.empty:
        _save_placeholder(out_path, title, "empty monthly metrics")
        return
    use = df.copy()
    use["month_ts"] = pd.to_datetime(use["month"].astype(str) + "-01", utc=True, errors="coerce")
    use = use.dropna(subset=["month_ts"]).sort_values(["model", "month_ts"])
    if use.empty:
        _save_placeholder(out_path, title, "invalid monthly metrics")
        return

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for model, sub in use.groupby("model"):
        axes[0].plot(sub["month_ts"], sub["roc_auc"], marker="o", linewidth=1.8, label=model)
        axes[1].plot(sub["month_ts"], sub["accuracy"], marker="o", linewidth=1.8, label=model)
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_title("Monthly ROC AUC")
    axes[0].set_ylim(0.4, 0.7)
    axes[0].grid(alpha=0.2)
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_title("Monthly accuracy")
    axes[1].set_ylim(0.4, 0.65)
    axes[1].grid(alpha=0.2)
    axes[0].legend(loc="best")
    fig.suptitle(title)
    _save_fig(fig, out_path)


def save_experiment_comparison_plot(
    df: pd.DataFrame,
    out_path: Path,
    title: str = "Experiment comparison",
) -> None:
    if df is None or df.empty:
        _save_placeholder(out_path, title, "empty experiment comparison")
        return
    use = df.copy().sort_values("best_model_logloss")
    if "profile" not in use.columns:
        use["profile"] = use["experiment_name"].astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].barh(use["profile"], use["best_model_logloss"], color="#1f77b4")
    axes[0].set_title("Best model holdout logloss")
    axes[0].grid(alpha=0.2, axis="x")

    delta = pd.to_numeric(use["baseline_logloss_delta"], errors="coerce")
    axes[1].barh(use["profile"], delta, color="#2ca02c")
    axes[1].set_title("Baseline logloss delta")
    axes[1].axvline(0.0, color="black", linewidth=1.0)
    axes[1].grid(alpha=0.2, axis="x")
    fig.suptitle(title)
    _save_fig(fig, out_path)


def save_regime_metric_heatmap(
    df: pd.DataFrame,
    out_path: Path,
    *,
    metric: str,
    title: str,
    value_range: tuple[float, float] | None = None,
) -> None:
    if df is None or df.empty or metric not in df.columns:
        _save_placeholder(out_path, title, "empty regime metrics")
        return
    use = df.copy()
    use = use[use["entry_type"].astype(str) == "model"].copy()
    if use.empty:
        _save_placeholder(out_path, title, "no model rows")
        return
    use["label"] = use["axis"].astype(str) + ":" + use["bucket"].astype(str)
    pivot = use.pivot_table(index="label", columns="model", values=metric, aggfunc="mean")
    if pivot.empty:
        _save_placeholder(out_path, title, "no pivotable rows")
        return
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(pivot.columns)), max(4, 0.35 * len(pivot.index) + 2)))
    values = pivot.to_numpy(dtype=float)
    kwargs = {}
    if value_range is not None:
        kwargs["vmin"] = value_range[0]
        kwargs["vmax"] = value_range[1]
    im = ax.imshow(values, aspect="auto", **kwargs)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([str(x) for x in pivot.columns], rotation=30, ha="right")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([str(x) for x in pivot.index])
    ax.set_title(title)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save_fig(fig, out_path)


def save_regime_bucket_coverage_plot(df: pd.DataFrame, out_path: Path, title: str = "Regime bucket coverage") -> None:
    if df is None or df.empty:
        _save_placeholder(out_path, title, "empty regime bucket summary")
        return
    use = df.copy()
    use["label"] = use["axis"].astype(str) + ":" + use["bucket"].astype(str)
    use = use.sort_values(["coverage", "count"], ascending=[False, False])
    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, 0.3 * len(use) + 2)))
    order = np.arange(len(use))[::-1]
    labels = use["label"].astype(str).tolist()[::-1]
    axes[0].barh(order, use["coverage"].astype(float).values[::-1], color="#1f77b4")
    axes[0].set_yticks(order)
    axes[0].set_yticklabels(labels)
    axes[0].set_title("Coverage")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].grid(alpha=0.2, axis="x")
    axes[1].barh(order, use["count"].astype(float).values[::-1], color="#2ca02c")
    axes[1].set_yticks(order)
    axes[1].set_yticklabels(labels)
    axes[1].set_title("Count")
    axes[1].grid(alpha=0.2, axis="x")
    fig.suptitle(title)
    _save_fig(fig, out_path)


def save_regime_monthly_stability_plot(
    df: pd.DataFrame,
    out_path: Path,
    title: str = "Regime monthly stability",
) -> None:
    if df is None or df.empty:
        _save_placeholder(out_path, title, "empty regime temporal summary")
        return
    use = df.copy()
    if "month" not in use.columns:
        _save_placeholder(out_path, title, "missing month column")
        return
    use["month_ts"] = pd.to_datetime(use["month"].astype(str) + "-01", utc=True, errors="coerce")
    use = use.dropna(subset=["month_ts"]).sort_values(["axis", "bucket", "model", "month_ts"])
    if use.empty:
        _save_placeholder(out_path, title, "invalid regime monthly data")
        return
    use["label"] = use["axis"].astype(str) + ":" + use["bucket"].astype(str) + ":" + use["model"].astype(str)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for label, sub in use.groupby("label"):
        axes[0].plot(sub["month_ts"], sub["roc_auc"], marker="o", linewidth=1.6, label=label)
        axes[1].plot(sub["month_ts"], sub["logloss"], marker="o", linewidth=1.6, label=label)
    axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_title("Monthly ROC AUC")
    axes[0].set_ylim(0.35, 0.75)
    axes[0].grid(alpha=0.2)
    axes[1].set_title("Monthly logloss")
    axes[1].grid(alpha=0.2)
    axes[0].legend(loc="best")
    fig.suptitle(title)
    _save_fig(fig, out_path)
