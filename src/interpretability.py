import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import shap.utils._general as _shap_utils
import shap.plots._waterfall as _shap_waterfall
from pathlib import Path

import matplotlib.font_manager as fm
from src.config import CATEGORICAL_FEATURES

try:
    import shap.plots._labels as _shap_labels
except ImportError:
    _shap_labels = None


def _format_value_fixed(s, format_str="%0.3f"):
    if not isinstance(s, str):
        s = f"{float(s):,.2f}".rstrip("0").rstrip(".")
    s = s.replace("−", "-")
    return s


for _mod in [_shap_utils, _shap_waterfall, _shap_labels]:
    if _mod and hasattr(_mod, "format_value"):
        _mod.format_value = _format_value_fixed

def _setup_font():
    candidates = ["Microsoft JhengHei", "微軟正黑體", "Arial Unicode MS", "DejaVu Sans"]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), "DejaVu Sans")
    plt.rcParams["font.family"] = chosen
    plt.rcParams["axes.unicode_minus"] = False

_setup_font()

CONTROLLABLE = ["AverageRate", "MinimumRate", "MaximumRate"]


def _save(fig, path: Path, name: str):
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _expand_waterfall_xlim(fig, pct=0.3, predicted_value=None):
    for ax_ in fig.axes:
        try:
            ax_.tick_params(labeltop=False, top=False)
            xl, xr = ax_.get_xlim()
            ax_.set_xlim(xl, xr + (xr - xl) * pct)
            if predicted_value is not None:
                formatted_pred = _format_value_fixed(predicted_value)
                ax_.text(predicted_value, 1.02, f"= {formatted_pred}",
                         transform=ax_.get_xaxis_transform(),
                         ha="left", va="bottom", fontsize=11, fontweight="bold", color="black")
        except (ValueError, AttributeError):
            pass


def _get_explainer(model, model_name: str, X_background):
    raw = getattr(model, "model", model)
    if model_name in ("XGBoost", "LightGBM", "CatBoost", "RandomForest"):
        return shap.TreeExplainer(raw)
    return shap.Explainer(raw, X_background)


def run_shap_analysis(model, model_name: str, X_train: pd.DataFrame,
                       X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series,
                       figures_dir: Path, results_dir: Path,
                       specific_dates: list = None):
    print(f"\n[SHAP] Running analysis for {model_name}...")
    shap_dir = figures_dir / "shap" / model_name
    if shap_dir.exists():
        for _old in shap_dir.glob("*.png"):
            _old.unlink()
    shap_dir.mkdir(parents=True, exist_ok=True)

    explainer = _get_explainer(model, model_name, X_train)
    shap_values_train = explainer(X_train)
    shap_values_test  = explainer(X_test)
    sv_train = shap_values_train.values  # (n_train, n_features) — for interpretability plots
    sv       = shap_values_test.values   # (n_test,  n_features) — for waterfall only

    # Display copy: cast categorical columns to pd.Categorical so SHAP shows gray
    X_train_display = X_train.copy()
    for col in CATEGORICAL_FEATURES:
        if col in X_train_display.columns:
            X_train_display[col] = pd.Categorical(X_train_display[col])

    # --- 1. Beeswarm summary plot ---
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(sv_train, X_train_display, feature_names=X_train_display.columns.tolist(),
                      show=False, max_display=15)
    plt.title(f"[{model_name}] SHAP Summary Plot", fontsize=13)
    plt.tight_layout()
    _save(plt.gcf(), shap_dir, "shap_summary_beeswarm.png")

    # --- 2. Feature importance bar ---
    mean_abs_shap = np.abs(sv_train).mean(axis=0)
    importance_df = pd.Series(mean_abs_shap, index=X_train_display.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    importance_df.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"[{model_name}] SHAP Feature Importance", fontsize=13)
    ax.set_xlabel("Mean |SHAP value|")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    plt.tight_layout()
    _save(fig, shap_dir, "shap_importance_bar.png")

    # --- 3. Dependence plots for controllable features ---
    for feat in CONTROLLABLE:
        if feat not in X_train_display.columns:
            continue
        colour_feat = "IsHoliday" if "IsHoliday" in X_train_display.columns else "WeekdayTag"
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(
            feat, sv_train, X_train_display,
            interaction_index=colour_feat,
            ax=ax, show=False,
        )
        ax.set_title(f"[{model_name}] SHAP Dependence: {feat} (colour={colour_feat})", fontsize=12)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        plt.tight_layout()
        _save(fig, shap_dir, f"shap_dependence_{feat}.png")

    # --- 4. Interaction: AverageRate × IsHoliday ---
    if "AverageRate" in X_train_display.columns and "IsHoliday" in X_train_display.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(
            "AverageRate", sv_train, X_train_display,
            interaction_index="IsHoliday",
            ax=ax, show=False,
        )
        ax.set_title(f"[{model_name}] SHAP: AverageRate × IsHoliday", fontsize=12)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
        plt.tight_layout()
        _save(fig, shap_dir, "shap_interaction_avgrate_isholiday.png")

    # --- 5. Waterfall plots for 3 representative days (test set) ---
    rev_vals = shap_values_test.base_values + sv.sum(axis=1)
    low_idx = int(np.argmin(rev_vals))
    high_idx = int(np.argmax(rev_vals))
    mid_idx = int(np.argsort(rev_vals)[len(rev_vals) // 2])

    for label, idx in [("low", low_idx), ("mid", mid_idx), ("high", high_idx)]:
        plt.figure(figsize=(10, 7))
        sv_obj = shap_values_test[idx]
        pred_val = sv_obj.base_values + sv_obj.values.sum()
        actual_val = y_test.iloc[idx]
        date_label = X_test.index[idx].date()
        
        shap.waterfall_plot(sv_obj, show=False, max_display=13)
        _expand_waterfall_xlim(plt.gcf(), predicted_value=pred_val)
        plt.title(f"[{model_name}] SHAP Waterfall ({label} Revenue) - {date_label}\n(Actual: {actual_val:,.0f})", fontsize=11)
        _save(plt.gcf(), shap_dir, f"shap_waterfall_{label}.png")

    # --- 6. Waterfall plots for specific dates ---
    if specific_dates:
        for date_str in specific_dates:
            ts = pd.Timestamp(date_str)
            if ts in X_train.index:
                idx = X_train.index.get_loc(ts)
                sv_obj = shap_values_train[idx]
                actual_val = y_train.iloc[idx]
                date_label = X_train.index[idx].date()
            elif ts in X_test.index:
                idx = X_test.index.get_loc(ts)
                sv_obj = shap_values_test[idx]
                actual_val = y_test.iloc[idx]
                date_label = X_test.index[idx].date()
            else:
                print(f"[SHAP] 日期 {date_str} 不在資料範圍內，略過")
                continue
            
            pred_val = sv_obj.base_values + sv_obj.values.sum()
            plt.figure(figsize=(10, 7))
            shap.waterfall_plot(sv_obj, show=False, max_display=13)
            _expand_waterfall_xlim(plt.gcf(), predicted_value=pred_val)
            plt.title(f"[{model_name}] SHAP Waterfall - {date_label}\n(Actual: {actual_val:,.0f})", fontsize=11)
            _save(plt.gcf(), shap_dir, f"shap_waterfall_{date_label}.png")
            print(f"[SHAP] Waterfall saved: {date_label}")

    # --- 7. Pricing insights CSV ---
    _export_pricing_insights(sv_train, X_train, model_name, results_dir)

    print(f"[SHAP] {model_name} done. Figures saved to {shap_dir}")


def _export_pricing_insights(sv, X_data: pd.DataFrame, model_name: str, results_dir: Path):
    if "AverageRate" not in X_data.columns:
        return

    feat_idx = X_data.columns.get_loc("AverageRate")
    df = X_data.copy()
    df["shap_AverageRate"] = sv[:, feat_idx]
    df["Revenue_pred_approx"] = sv.sum(axis=1)

    # Group by IsHoliday × WeekdayTag
    group_cols = [c for c in ["IsHoliday", "WeekdayTag"] if c in df.columns]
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
