"""
TFT（Temporal Fusion Transformer）實驗腳本

安裝環境（Python 3.14 不相容 torch/pytorch-forecasting，需用 Python 3.12 venv）：
  py -3.12 -m venv .venv312
  .venv312\\Scripts\\activate
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install lightning==2.5.0 pytorch-forecasting==1.0.0
  python run_tft.py

CUDA 13.1 向下相容 cu128 (CUDA 12.8) wheel，無需額外設定。
若 cu128 不存在，改用 cu121 或 cu124。
"""
import sys
import io
import warnings
import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
warnings.filterwarnings("ignore")

from src.config import DATA_END, FIGURES_DIR, MODELS_DIR
from src.data_loader import load_and_prepare
from src.feature_engineering import add_temporal_features
from src.evaluator import evaluate
from src.visualizer import plot_testing_only, plot_residuals, plot_transition

BASELINES = {
    "STL + XGBoost": {"R2": 0.4759, "MAE": 38_358, "RMSE": 54_299, "SMAPE": 32.52},
    "純 XGBoost":    {"R2": 0.4707, "MAE": 38_877, "RMSE": 54_566, "SMAPE": 33.77},
    "LightGBM":      {"R2": 0.430,  "MAE": 42_324, "RMSE": 56_634, "SMAPE": 37.31},
}

MAX_ENCODER_LENGTH = 365

# TFT 超參數
HIDDEN_SIZE = 64
ATTENTION_HEAD_SIZE = 4
DROPOUT = 0.1
HIDDEN_CONTINUOUS_SIZE = 32
MAX_EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 3e-3
GRADIENT_CLIP_VAL = 0.1
PATIENCE = 15

KNOWN_CATS = [
    "WeekdayTag", "HolidayTag", "VocationTag",
    "CelebrationTag", "ActivityTag", "Month", "Day_Type",
]
KNOWN_REALS = [
    "AverageRate", "MinimumRate", "MaximumRate",
    "StopSellCount", "AvailableQuantity", "Revenue_Lag364",
]
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
MEDIAN_IDX = 2  # index of 0.5 in QUANTILES


def prepare_tft_dataframe(df: pd.DataFrame, lag364_fill: float) -> pd.DataFrame:
    """Convert date-indexed DataFrame to flat TFT format with continuous time_idx."""
    out = df.copy()
    out["hotel"] = "hotel_A"
    out["time_idx"] = range(len(out))
    out["Revenue_Lag364"] = out["Revenue_Lag364"].fillna(lag364_fill)
    for col in KNOWN_CATS:
        out[col] = (
            pd.to_numeric(out[col], errors="coerce")
            .fillna(0).astype(int).astype(str)
        )
    if "Revenue_Lag_Holiday_Pos" in out.columns:
        out = out.drop(columns=["Revenue_Lag_Holiday_Pos"])
    return out.reset_index(drop=True)


def extract_median(raw) -> np.ndarray:
    """Extract median predictions from pytorch-forecasting predict() output."""
    if isinstance(raw, (list, tuple)):
        raw = raw[0]
    if hasattr(raw, "cpu"):
        arr = raw.cpu().numpy()
    else:
        arr = np.array(raw)
    print(f"  predict() 輸出 shape: {arr.shape}")
    if arr.ndim == 3:
        return arr[0, :, MEDIAN_IDX]   # (1, horizon, n_quantiles) → (horizon,)
    if arr.ndim == 2:
        return arr[:, MEDIAN_IDX]       # (horizon, n_quantiles) → (horizon,)
    return arr                           # fallback: already 1D


def main():
    import torch
    from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
    from pytorch_forecasting.data import GroupNormalizer
    from pytorch_forecasting.metrics import QuantileLoss
    import lightning as L
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

    # GPU check
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA 不可用，改用 CPU（訓練速度較慢）")

    # [1] 載入資料與切分
    df = load_and_prepare()
    df = add_temporal_features(df)
    test_start = pd.Timestamp(DATA_END) - relativedelta(months=3) + pd.Timedelta(days=1)
    train_df = df.loc[:test_start - pd.Timedelta(days=1)]
    test_df  = df.loc[test_start:]
    n_train, n_test = len(train_df), len(test_df)
    max_pred_len = n_test
    print(f"Train: {train_df.index[0].date()} ~ {train_df.index[-1].date()} ({n_train} 天)")
    print(f"Test : {test_df.index[0].date()} ~ {test_df.index[-1].date()} ({n_test} 天)")

    # [2] 準備 TFT 格式 DataFrame（整體做，保持 time_idx 連續）
    lag364_mean = float(train_df["Revenue_Lag364"].mean())
    tft_full  = prepare_tft_dataframe(df, lag364_mean)
    tft_train = tft_full[tft_full["time_idx"] < n_train].copy()
    tft_test  = tft_full[tft_full["time_idx"] >= n_train].copy()

    # 驗證集 = 訓練期最後 max_pred_len 天；val_cutoff 是訓練-only 的最後一個 time_idx
    val_cutoff = n_train - max_pred_len - 1  # 1340 - 89 - 1 = 1250

    # [3] 建立 TimeSeriesDataSet
    print(f"\n建立 TimeSeriesDataSet（val_cutoff time_idx={val_cutoff}）...")
    training_dataset = TimeSeriesDataSet(
        tft_train[tft_train["time_idx"] <= val_cutoff],
        time_idx="time_idx",
        target="Revenue",
        group_ids=["hotel"],
        min_encoder_length=MAX_ENCODER_LENGTH // 2,   # 182
        max_encoder_length=MAX_ENCODER_LENGTH,          # 365
        min_prediction_length=1,
        max_prediction_length=max_pred_len,             # 89
        time_varying_known_categoricals=KNOWN_CATS,
        time_varying_known_reals=KNOWN_REALS,
        time_varying_unknown_reals=["Revenue"],
        target_normalizer=GroupNormalizer(groups=["hotel"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=False,
    )
    val_dataset = TimeSeriesDataSet.from_dataset(
        training_dataset, tft_train, predict=True, stop_randomization=True,
    )
    # Windows on Windows 必須 num_workers=0，否則 DataLoader 會死鎖
    train_loader = training_dataset.to_dataloader(
        train=True, batch_size=BATCH_SIZE, num_workers=0,
    )
    val_loader = val_dataset.to_dataloader(
        train=False, batch_size=BATCH_SIZE, num_workers=0,
    )
    print(f"  訓練樣本: {len(training_dataset)}, 驗證樣本: {len(val_dataset)}")

    # [4] 建立模型
    tft = TemporalFusionTransformer.from_dataset(
        training_dataset,
        learning_rate=LEARNING_RATE,
        hidden_size=HIDDEN_SIZE,
        attention_head_size=ATTENTION_HEAD_SIZE,
        dropout=DROPOUT,
        hidden_continuous_size=HIDDEN_CONTINUOUS_SIZE,
        loss=QuantileLoss(quantiles=QUANTILES),
        reduce_on_plateau_patience=4,
    )
    n_params = sum(p.numel() for p in tft.parameters())
    print(f"  TFT 參數量: {n_params:,}")

    # [5] 訓練
    (MODELS_DIR / "TFT").mkdir(parents=True, exist_ok=True)
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(MODELS_DIR / "TFT"),
        filename="tft-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
    )
    early_stop_cb = EarlyStopping(
        monitor="val_loss", patience=PATIENCE, mode="min", verbose=True,
    )
    trainer = L.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        gradient_clip_val=GRADIENT_CLIP_VAL,
        callbacks=[checkpoint_cb, early_stop_cb],
        enable_progress_bar=True,
        log_every_n_steps=5,
    )
    print("\n訓練中...")
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)
    best_val = checkpoint_cb.best_model_score
    print(f"  最佳 val_loss: {float(best_val):.4f}")
    print(f"  Checkpoint: {checkpoint_cb.best_model_path}")

    # [6] 載入最佳 checkpoint 並預測測試集
    best_tft = TemporalFusionTransformer.load_from_checkpoint(checkpoint_cb.best_model_path)
    best_tft.eval()

    # 合併訓練期最後 MAX_ENCODER_LENGTH 行（作為 encoder 上下文）+ 測試行
    context = tft_train.iloc[-MAX_ENCODER_LENGTH:].copy()
    combined = pd.concat([context, tft_test], ignore_index=True)
    # time_idx 欄已在 prepare_tft_dataframe 設好，concat 不影響

    test_dataset = TimeSeriesDataSet.from_dataset(
        training_dataset, combined, predict=True, stop_randomization=True,
    )
    test_loader = test_dataset.to_dataloader(
        train=False, batch_size=1, num_workers=0,
    )
    print(f"\n測試集樣本數: {len(test_dataset)}")

    print("預測中...")
    with torch.no_grad():
        raw = best_tft.predict(test_loader, mode="quantiles", return_x=False)

    median_preds = extract_median(raw)
    median_preds = np.maximum(median_preds, 0.0)

    y_test = test_df["Revenue"].values
    if len(median_preds) != len(y_test):
        raise ValueError(
            f"預測長度不符: predict={len(median_preds)}, actual={len(y_test)}. "
            "請確認 max_prediction_length 設定正確。"
        )

    # [7] 評估
    test_m = evaluate(y_test, median_preds)

    sep = "-" * 72
    print(f"\n{'='*72}")
    print("TFT（Temporal Fusion Transformer）結果")
    print(sep)
    print(f"  [Test] R²={test_m['R2']:.4f}  MAE={test_m['MAE']:>10,.0f}"
          f"  RMSE={test_m['RMSE']:>10,.0f}  SMAPE={test_m['SMAPE']:.2f}%")

    print(f"\n── 比較（Test）──")
    print(f"  {'模型':<36}  {'R²':>7}  {'MAE':>10}  {'SMAPE':>8}")
    print(f"  {'-'*65}")
    print(f"  {'TFT':<36}  {test_m['R2']:>7.4f}  {test_m['MAE']:>10,.0f}  {test_m['SMAPE']:>7.2f}%")
    for name, b in BASELINES.items():
        print(f"  {name:<36}  {b['R2']:>7.4f}  {b['MAE']:>10,.0f}  {b['SMAPE']:>7.2f}%")
    print(f"{'='*72}\n")

    # [8] 圖表輸出
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train_preds_nan = np.full(len(train_df), np.nan)  # TFT 無 in-sample 預測
    plot_transition(train_df, train_preds_nan, test_df, median_preds, FIGURES_DIR, "TFT")
    plot_testing_only(test_df, median_preds, test_m["SMAPE"], FIGURES_DIR, "TFT")
    plot_residuals(test_df, median_preds, FIGURES_DIR, "TFT")
    print(f"圖表已儲存至 {FIGURES_DIR / 'TFT'}")


if __name__ == "__main__":
    main()
