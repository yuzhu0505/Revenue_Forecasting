import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from pathlib import Path

import matplotlib.font_manager as fm

def _setup_font():
    candidates = ["Microsoft JhengHei", "微軟正黑體", "Arial Unicode MS", "DejaVu Sans"]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), "DejaVu Sans")
    plt.rcParams["font.family"] = chosen
    plt.rcParams["axes.unicode_minus"] = False

_setup_font()

CONTROLLABLE = ["AverageRate", "MinimumRate", "MaximumRate", "StopSellCount", "AvailableQuantity"]


def _save(fig, path: Path, name: str):
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _get_explainer(model, model_name: str, X_background):
    raw = getattr(model, "model", model)
    if model_name in ("XGBoost", "LightGBM", "CatBoost"):
        return shap.TreeExplainer(raw)
    return shap.Explainer(raw, X_background)


def run_shap_analysis(model, model_name: str, X_train: pd.DataFrame,
                       X_test: pd.DataFrame, figures_dir: Path, results_dir: Path):
    print(f"\n[SHAP] Running analysis for {model_name}...")
    shap_dir = figures_dir / "shap" / model_name
    shap_dir.mkdir(parents=True, exist_ok=True)

    explainer = _get_explainer(model, model_name, X_train)
    shap_values_test = explainer(X_test)
    sv = shap_values_test.values  # (n_samples, n_features)

    # --- 1. Beeswarm summary plot ---
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(sv, X_test, feature_names=X_test.columns.tolist(),
                      show=False, max_display=13)
    plt.title(f"[{model_name}] SHAP Summary Plot", fontsize=13)
    plt.tight_layout()
    _save(plt.gcf(), shap_dir, "shap_summary_beeswarm.png")

    # --- 2. Feature importance bar ---
    mean_abs_shap = np.abs(sv).mean(axis=0)
    importance_df = pd.Series(mean_abs_shap, index=X_test.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    importance_df.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"[{model_name}] SHAP Feature Importance", fontsize=13)
    ax.set_xlabel("Mean |SHAP value|")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    plt.tight_layout()
    _save(fig, shap_dir, "shap_importance_bar.png")

    # --- 3. Dependence plots for controllable features ---
    for feat in CONTROLLABLE:
        if feat not in X_test.columns:
            continue
        feat_idx = list(X_test.columns).index(feat)
        # colour by HolidayTag if available, else Day_Type
        colour_feat = "HolidayTag" if "HolidayTag" in X_test.columns else "Day_Type"
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(
            feat, sv, X_test,
            interaction_index=colour_feat,
            ax=ax, show=False,
        )
        ax.set_title(f"[{model_name}] SHAP Dependence: {feat} (colour={colour_feat})", fontsize=12)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        plt.tight_layout()
        _save(fig, shap_dir, f"shap_dependence_{feat}.png")

    # --- 4. Interaction: AverageRate × Day_Type ---
    if "AverageRate" in X_test.columns and "Day_Type" in X_test.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(
            "AverageRate", sv, X_test,
            interaction_index="Day_Type",
            ax=ax, show=False,
        )
        ax.set_title(f"[{model_name}] SHAP: AverageRate × Day_Type", fontsize=12)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        plt.tight_layout()
        _save(fig, shap_dir, "shap_interaction_avgrate_daytype.png")

    # --- 5. Waterfall plots for 3 representative days ---
    y_true = X_test.copy()  # just for indexing
    rev_vals = shap_values_test.base_values + sv.sum(axis=1)
    low_idx = int(np.argmin(rev_vals))
    high_idx = int(np.argmax(rev_vals))
    mid_idx = int(np.argsort(rev_vals)[len(rev_vals) // 2])

    for label, idx in [("low", low_idx), ("mid", mid_idx), ("high", high_idx)]:
        fig, ax = plt.subplots(figsize=(8, 6))
        shap.waterfall_plot(shap_values_test[idx], show=False, max_display=13)
        plt.title(f"[{model_name}] SHAP Waterfall ({label} Revenue) - {X_test.index[idx].date()}", fontsize=11)
        plt.tight_layout()
        _save(plt.gcf(), shap_dir, f"shap_waterfall_{label}.png")

    # --- 6. Pricing insights CSV ---
    _export_pricing_insights(sv, X_test, model_name, results_dir)

    print(f"[SHAP] {model_name} done. Figures saved to {shap_dir}")


def _export_pricing_insights(sv, X_test: pd.DataFrame, model_name: str, results_dir: Path):
    if "AverageRate" not in X_test.columns:
        return

    feat_idx = list(X_test.columns).index("AverageRate")
    df = X_test.copy()
    df["shap_AverageRate"] = sv[:, feat_idx]
    df["Revenue_pred_approx"] = sv.sum(axis=1)

    # Group by Day_Type × HolidayTag
    group_cols = [c for c in ["Day_Type", "HolidayTag"] if c in df.columns]
    if not group_cols:
        return

    summary = (
        df.groupby(group_cols)
        .agg(
            AverageRate_mean=("AverageRate", "mean"),
            AverageRate_p25=("AverageRate", lambda x: x.quantile(0.25)),
            AverageRate_p75=("AverageRate", lambda x: x.quantile(0.75)),
            shap_AverageRate_mean=("shap_AverageRate", "mean"),
            n_days=("AverageRate", "count"),
        )
        .reset_index()
    )
    summary["Model"] = model_name
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"pricing_insights_{model_name}.csv"
    summary.to_csv(out_path, index=False)
    print(f"[SHAP] Pricing insights saved to {out_path}")
