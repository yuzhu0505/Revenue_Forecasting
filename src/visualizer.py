import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
from pathlib import Path

import matplotlib.font_manager as fm

def _setup_font():
    candidates = ["Microsoft JhengHei", "微軟正黑體", "Arial Unicode MS", "DejaVu Sans"]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), "DejaVu Sans")
    plt.rcParams["font.family"] = chosen
    plt.rcParams["axes.unicode_minus"] = False

_setup_font()

TAIL_DAYS = 90  # 銜接圖中 training 尾段顯示天數


def _save(fig, path: Path, name: str):
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_timeseries(train_df: pd.DataFrame, test_df: pd.DataFrame,
                              figures_dir: Path):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train_df.index, train_df["Revenue"], color="steelblue", linewidth=0.8, label="Training Revenue")
    ax.plot(test_df.index, test_df["Revenue"], color="tomato", linewidth=0.8, label="Testing Revenue")
    ax.axvline(test_df.index[0], color="gray", linestyle="--", linewidth=1.2, label="Train/Test Split")
    ax.set_title("Revenue Time Series", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue (NTD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    _save(fig, figures_dir, "timeseries.png")


def plot_insample(train_df: pd.DataFrame, train_preds: np.ndarray,
                   figures_dir: Path, model_name: str):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train_df.index, train_df["Revenue"], color="steelblue", linewidth=0.8,
            label="Actual", alpha=0.8)
    ax.plot(train_df.index, train_preds, color="orange", linewidth=0.8,
            label="Predicted", alpha=0.8)
    ax.set_title(f"[{model_name}] In-Sample Prediction (Training)", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue (NTD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    _save(fig, figures_dir / model_name, "insample.png")


def plot_transition(train_df: pd.DataFrame, train_preds: np.ndarray,
                    test_df: pd.DataFrame, test_preds: np.ndarray,
                    figures_dir: Path, model_name: str):
    tail_train = train_df.iloc[-TAIL_DAYS:]
    tail_preds = train_preds[-TAIL_DAYS:]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(tail_train.index, tail_train["Revenue"], color="steelblue", linewidth=0.9,
            label="Actual (Train tail)", alpha=0.85)
    ax.plot(tail_train.index, tail_preds, color="orange", linewidth=0.9,
            label="Predicted (Train tail)", alpha=0.85)
    ax.plot(test_df.index, test_df["Revenue"], color="green", linewidth=0.9,
            label="Actual (Test)", alpha=0.85)
    ax.plot(test_df.index, test_preds, color="red", linewidth=0.9,
            label="Predicted (Test)", alpha=0.85)
    ax.axvline(test_df.index[0], color="gray", linestyle="--", linewidth=1.2, label="Train/Test Split")
    ax.set_title(f"[{model_name}] Train Tail → Test Transition", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue (NTD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=45)
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    _save(fig, figures_dir / model_name, "transition.png")


def plot_testing_only(test_df: pd.DataFrame, test_preds: np.ndarray,
                       smape_val: float, figures_dir: Path, model_name: str):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(test_df.index, test_df["Revenue"], color="steelblue", linewidth=1.0,
            label="Actual", marker="o", markersize=2)
    ax.plot(test_df.index, test_preds, color="tomato", linewidth=1.0,
            label=f"Predicted (SMAPE={smape_val:.2f}%)", marker="o", markersize=2)
    ax.set_title(f"[{model_name}] Testing Period Prediction", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Revenue (NTD)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=45)
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    _save(fig, figures_dir / model_name, "testing.png")


def plot_residuals(test_df: pd.DataFrame, test_preds: np.ndarray,
                   figures_dir: Path, model_name: str):
    residuals = test_df["Revenue"].values - test_preds
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(test_df.index, residuals, color="purple", linewidth=0.8, alpha=0.8)
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[0].set_title(f"[{model_name}] Residuals Over Time", fontsize=12)
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Residual (Actual - Predicted)")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    axes[0].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    axes[1].hist(residuals, bins=30, color="purple", alpha=0.7, edgecolor="white")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title(f"[{model_name}] Residual Distribution", fontsize=12)
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    plt.tight_layout()
    _save(fig, figures_dir / model_name, "residuals.png")
