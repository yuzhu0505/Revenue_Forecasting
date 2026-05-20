# 飯店營收預測專案 - 開發日誌

## 1. 初始設定與基準線
- **目標**：預測未來 3 個月（90 天）的飯店營收。
- **限制**：不使用遞迴預測；模型必須直接利用日曆特徵與可控因素進行預測，以避免對未來日期產生資料外洩（Data Leakage）。
- **架構設計**：採用原生類別特徵 (Native Categorical Features) 處理機制。將 `HolidayTag`, `Month`, `Day_Type` 等變數轉型為 Pandas 的 `category` 型態，讓 XGBoost (enable_categorical=True)、CatBoost (cat_features) 與 LightGBM 能以原生演算法處理類別分支，而非單純的數值切分。
- **初始挑戰**：即便使用了類別特徵，基礎模型仍未能精準捕捉到 2026 年春節的巨大高峰。SHAP 瀑布圖分析顯示，2026 年特殊的「春節標籤 + 特定定價組合」（例如低平均房價配上 1900 元起跳價）與歷史模式脫節，導致模型給予了預測負面懲罰。

## 2. 資料品質優化
- **VocationTag 修正**：手動修正了 Excel 原始資料中不正確的 `VocationTag`（寒假標籤）。這讓 2026 年春節預測從 ~13.9 萬提升至 ~14.6 萬，證實了精確標籤對模型的重要性。
- **SHAP 繪圖修復**：針對原生類別資料導致 SHAP 報錯的問題，將 `shap.TreeExplainer` 的參數設定為 `feature_perturbation='tree_path_dependent'`，成功支援帶有類別特徵的模型解釋，並修復了負號顯示亂碼問題。
- **結果**：在原始營收空間下，最佳模型（CatBoost）的 R² 分數穩定在 ~0.41 左右。

## 3. 實驗迭代紀錄
*註：所有實驗最終皆透過 Git 還原至基準線，以維持最佳預測環境。*

- **實驗一：移除極端房價 (`MinimumRate`, `MaximumRate`)**
  - *假設*：極端定價可能會在節日時誤導模型。
  - *結果*：整體 R² 下降（CatBoost 0.41 -> 0.39）。顯示這兩個特徵在非節日期間仍帶有重要的基準資訊。
- **實驗二：移除停售計數 (`StopSellCount`)**
  - *假設*：對特定模型來說可能屬於噪訊。
  - *結果*：XGBoost 表現飆升至 R² 0.42，但 CatBoost 跌至 0.33。顯示不同模型對特徵的敏感度差異極大。
- **實驗三：移除可用房量 (`AvailableQuantity`)**
  - *假設*：與其他控房因素特徵冗餘。
  - *結果*：XGBoost 微幅進步至 0.43，其餘模型維持穩定。
- **實驗四：對目標變數進行 Log 轉換 (`np.log1p`)**
  - *假設*：Log 轉換能處理極端高峰與偏態分佈。
  - *結果*：還原回原始空間後的 R² 暴跌至 ~0.17。實驗確認模型轉向優化比例誤差而非絕對金額誤差，對追求高峰絕對準確度的任務不適用。

## 4. 工具與基礎建設
- **SHAP 分析工具**：建立 `src/shap_analysis_tool.py` 獨立腳本，可針對指定日期產出預測拆解的瀑布圖。

## 5. 目前狀態與後續步驟
- **目前基準**：回歸原始 `Revenue` 預測，保留所有 5 個可控變數，並使用原生類別處理機制。最佳 R² 約為 **0.41**。
- **後續行動**：計畫導入長效型滯後特徵（`Revenue_Lag364`, `Revenue_Lag90`），挑戰更高的準確度。

---

## 6. SHAP 重構與工具建設

### 問題診斷
透過 SHAP 瀑布圖比較 2023/2024/2025/2026 春節最高峰日，確認 2026 預測失準的根本原因：
- **2026-02-18**：`AverageRate=6,313`（歷年 13k–23k），`MinimumRate=1,900`
- 模型 SHAP：`MinimumRate` 貢獻 **−59,174**，`AverageRate` 貢獻 **−5,771**，遠大於 `HolidayTag` 的 +115,721，導致最終預測（174,173）遠低於實際（283,739）
- 結論：飯店 2026 年採低價高住策略為 OOD 訊號，模型無法辨別「低房價＋春節高峰」的組合

### SHAP 工具改進
- **訓練資料解釋**：beeswarm summary 與 dependence plots 改為使用 train set（1,341 筆），確保散點密度與顏色梯度有意義
- **類別特徵灰色顯示**：在 `X_train_display` 中將類別特徵轉型為 `pd.Categorical`，讓 SHAP beeswarm 以灰色點呈現，視覺上與連續特徵區分
- **新增 `run_shap_only.py`**：獨立腳本，載入已儲存的 `.pkl` 模型直接重跑 SHAP，支援 `--dates` 參數指定任意日期產出瀑布圖，不需重新訓練
- **顯示修正**：
  - 負號亂碼（SHAP 使用 U+2212 unicode minus，Microsoft JhengHei 字型不支援）→ monkey-patch `format_value` 改回 ASCII `-`
  - 右上角 f(x) 文字重疊 → waterfall 後展開 xlim 18%，讓 `f(x)` 與 `= value` 兩個 tick label 不再互蓋

---

## 7. 加入年度滯後特徵 Revenue_Lag364

### 動機
SHAP 診斷確認 2026 春節預測失準源於 OOD 定價，而非節日本身。
加入去年同期營收作為特徵，讓模型在預測時有「去年這天賺了多少」的直接錨點。

### 實作
- 在 `add_temporal_features` 中新增 `df["Revenue_Lag364"] = df["Revenue"].shift(364)`
- **364 天 = 52 週**：恰好保留同星期幾，避免引入星期偏移
- **NaN 處理**：前 364 筆（2022-06-01 ~ 2023-05-31）為 NaN，全落在 train set，XGBoost / LightGBM / CatBoost 均可原生處理，不填值
- **無資料外洩**：test set 預測 2026-02 ~ 2026-04，lag 值指向 2025-02 ~ 2025-04（已在訓練集）

### 預期效果
- 2026-02-18 的 `Revenue_Lag364` ≈ 2025-02-19 的實際營收（春節旺季），應提供大幅正向 SHAP 貢獻
- SMAPE 預期明顯下降（尤其測試集含整個春節週期）

### Trade-off
- `Revenue_Lag364` 為非可控特徵，在峰值日的 SHAP 貢獻可能超越定價特徵，削弱「定價建議」的解釋力
- 特徵數 12 → 13，需全面重新訓練（Optuna 50 trials × 3 models）

### 結果

加入 `Revenue_Lag364` 後，三個模型重新訓練（Optuna 50 trials）結果：

| Model | MAE | RMSE | SMAPE | R² | 訓練時間 |
|-------|-----|------|-------|----|---------|
| XGBoost | 39,967 | 54,674 | 34.80% | **0.469** | 73s |
| LightGBM | 52,157 | 69,393 | 44.58% | 0.144 | 21s |
| CatBoost | 43,172 | 61,516 | 38.16% | 0.327 | 5,025s |

**與加入前的比較（基準：R² ≈ 0.41）：**
- XGBoost：0.41 → **0.469**（+0.059，提升最顯著）
- CatBoost：0.41 → 0.327（略降，可能因超參數搜索收斂到不同局部最優）
- LightGBM：0.41 → 0.144（明顯下降，Lag364 與 LabelEncoder 編碼方式相容性待確認）

**結論**：`Revenue_Lag364` 對 XGBoost 效果顯著，確認年度週期錨點有助於改善預測。XGBoost 成為三模型中最佳，SMAPE 34.80%、R² 0.469。

---

## 8. 農曆對齊滯後特徵 Revenue_Lag_Holiday_Pos

### 問題
`Revenue_Lag364`（固定位移 364 天）無法對齊農曆節日：
- 農曆節日每年偏移 10–30 天，52 週的位移根本不對應同一個節日
- 例：2026-02-17 春節初一 → Lag364 指向 2025-02-18（春節已結束 20 天後的普通日，Revenue ≈ 35k），正確錨點應是 2025-01-29（春節初一，Revenue ≈ 175k）

### 實作
在 `_compute_holiday_aligned_lag()` 中：
1. 對每段連續相同 HolidayTag（≠ 0）的日期，標記第 0、1、2... 天（day_offset）
2. 建立查詢表 `(year, HolidayTag, day_offset) → Revenue`
3. HolidayTag ≠ 0 的日期 → 查詢去年同一假期同一位置的 Revenue
4. 無對應位置（假期長度不一致）→ 保持 NaN

**技術注意**：HolidayTag 在 DataFrame 中以 float 儲存（`0.0`, `5.0`），需透過 `pd.to_numeric().astype(int).astype(str)` 正規化，否則字串比對會失敗。

### 實驗版本對比
| 版本 | 說明 | XGBoost R² |
|------|------|------------|
| Lag364 only（13 特徵）| 基準 | 0.469 |
| Lag_Holiday_Pos（14 特徵）| 同位置對齊，兩特徵並存 | **0.471** |
| Avg 版（去年同 tag 平均）| 整段假期均值 | 略低於 Pos |
| Combined（填入式）| `pos.fillna(lag364)` 合一 | 0.448（↓）|
| Lag364 + Lag91 + Lag182 | 加入中期 lag | 0.446（↓）|

最終採用 **Lag364 + Lag_Holiday_Pos 雙特徵並存**：讓模型自行學習何時使用哪個錨點。合併成單一特徵反而降低表現，因為樹模型需要兩個欄位才能在 NaN 與非 NaN 之間做條件判斷。

**結論**：14 特徵版本（Lag364 + Lag_Holiday_Pos）小幅改善 XGBoost，R² 0.469 → 0.471。

---

## 9. LightGBM 嚴重過擬合診斷與修正

### 問題
加入 Lag 特徵後，LightGBM 出現嚴重過擬合：
- Train R² = 0.86，Test R² = 0.144（差距 0.72）
- 遠遜於 XGBoost（Test R² 0.471）與 CatBoost（0.327）

### 嘗試一：收緊搜索空間（tuner.py）
調整 `_lgbm_space` 參數範圍：
- `num_leaves`: 15–63 → 15–31（LightGBM 為葉優先生長，num_leaves 直接控制複雜度）
- `min_child_samples`: 30–150 → 50–200（提高每葉最少樣本數下限）
- `n_estimators`: 100–800 → 100–500
- 新增 `min_split_gain`: 0.0–2.0（剪枝無意義的分裂）

結果：Train R² 從 0.86 降至 0.70（過擬合減少），但 Test R² 僅微升至 0.153。搜索空間收緊無法解決根本問題。

### 嘗試二：更換編碼方式（根本原因確認）
**診斷**：LightGBM 設定 `categorical_feature=cat_cols` 時，會對類別特徵使用 Fisher 最優分裂（Optimal Split），在小樣本的 TimeSeriesSplit 早期 fold 中容易記憶訓練資料的類別組合，導致泛化失敗。

**修正方案**：
- `encode_for_lgbm` 改用 `OrdinalEncoder`（與 XGBoost 相同）
- `LGBMModel.fit()` 移除 `categorical_feature=cat_cols`，讓 LightGBM 以數值方式處理所有特徵

| 版本 | Train R² | Test R² |
|------|----------|---------|
| 原始（LabelEncoder + categorical_feature）| 0.86 | 0.144 |
| 收緊搜索空間後 | 0.70 | 0.153 |
| **OrdinalEncoder + 無 categorical hint** | **0.81** | **0.430** |

### 最終三模型結果（14 特徵）

| Model | MAE | RMSE | SMAPE | R² |
|-------|-----|------|-------|----|
| XGBoost | 38,877 | 54,566 | 33.77% | **0.471** |
| LightGBM | 42,324 | 56,634 | 37.31% | 0.430 |
| CatBoost | 43,172 | 61,516 | 38.16% | 0.327 |

**結論**：LightGBM 過擬合的根本原因是原生類別分裂在小樣本 fold 上過度記憶。改用 OrdinalEncoder 後，Test R² 從 0.144 大幅提升至 0.430，與 XGBoost 差距僅 0.041。

---

## 10. STL 系列實驗

### 10.1 STL + XGBoost（簡化版）

**動機**：之前嘗試把 STL 趨勢當「特徵」加入失敗（R² 0.471 → 0.425），原因是 STL 趨勢與 `Revenue_Lag364` 高度相關，只增加多重共線性。本次改變思路，改成**分解預測目標本身**：

- STL(period=7, robust=True) 分解 `y_train` → `seasonal_train` + `deseasonal_train`
- 週季節係數依 `dayofweek` 平均擴展到測試集（7 個平均值查表）
- XGBoost 預測 `deseasonal`（原始 14 特徵不變），最終加回季節項

**結果**：

| 指標 | 純 XGBoost | STL + XGBoost | 差距 |
|------|-----------|--------------|------|
| R² | 0.4707 | **0.4759** | +0.0052 |
| MAE | 38,877 | **38,358** | −519 |
| RMSE | 54,566 | **54,299** | −267 |
| SMAPE | 33.77% | **32.52%** | −1.25% |

四個指標全部小幅改善。週季節係數符合直覺：Sat +27,632 >> Fri +13,727 >> Mon +8,554 >> Sun +3,046 >> Thu −11,978 > Tue −19,481 ≈ Wed −21,558。

**改善幅度有限的原因**：主要波動來自春節/國定假日（年度異常），period=7 的 STL 只去除週內高低差異，std 僅縮小 2.3%（136,268 → 133,120）。

**腳本**：`run_stl_xgboost.py`

---

### 10.2 STL + Holt-Winters + ARIMA + XGBoost（論文完整架構）

**架構**（參考旅遊需求預測論文的三模型分工）：

1. STL(period=7) → seasonal + deseasonal
2. **Holt-Winters**(seasonal_periods=7) 預測測試集季節項
3. **ARIMA(1,1,1)** 擬合 deseasonal → in-sample 殘差 + 測試集線性預測
4. **XGBoost** 以 ARIMA 殘差為目標訓練（捕捉 ARIMA 無法解釋的非線性部分）
5. 最終預測 = HW 季節預測 + ARIMA 線性預測 + XGBoost 殘差預測

**結果**：R²=−0.34，SMAPE=54.26%，大幅退步。

**失敗根本原因**：ARIMA 做 90 天外插時只能給出「漂移直線」（drift），完全無法預測春節高峰。XGBoost 被訓練成修正 ARIMA 的 in-sample 小殘差（std≈59k），當測試集 ARIMA 預測值與實際相差超過 100k 時（春節週），XGBoost 的修正量遠不足以補救，最終崩壞。

論文架構適合**短期（1~7 天）預測**場景；90 天長程外插使 ARIMA 成為整個 pipeline 的瓶頸。

**腳本**：`run_paper_method.py`

---

### 最終模型排名（14 特徵，Test 2026-02-01 ~ 2026-04-30）

| 模型 | MAE | RMSE | SMAPE | R² |
|------|-----|------|-------|----|
| **STL + XGBoost** | **38,358** | **54,299** | **32.52%** | **0.476** |
| 純 XGBoost | 38,877 | 54,566 | 33.77% | 0.471 |
| LightGBM | 42,324 | 56,634 | 37.31% | 0.430 |
| CatBoost | 43,172 | 61,516 | 38.16% | 0.327 |

**最終最佳方案**：STL(period=7) + XGBoost，R²=0.476，SMAPE=32.52%。

---

## Section 11：替代模型實驗與特徵工程探索（2026-05）

### 11.1 SARIMAX(1,1,1)(1,1,1)[7]

**動機**：以統計時間序列模型為基準，納入相同的 13 個外生特徵（類別→one-hot，數值→StandardScaler，Lag NaN→訓練集均值填補）。

**實作**（`run_sarima.py`）：
- 差分階數：d=1, D=1（一般差分 + 週季節差分，period=7）
- 外生特徵：CONTROLLABLE_FEATURES（5 個）+ Revenue_Lag364 + Revenue_Lag_Holiday_Pos + 類別 one-hot（pd.get_dummies, drop_first=True）
- 以 statsmodels SARIMAX 訓練，直接呼叫 `result.forecast(steps=89, exog=X_test)` 做 90 天外插

**結果**：

| 指標 | Train | Test |
|------|-------|------|
| R² | 0.81 | −0.93 |
| MAE | — | ~85,000 |
| SMAPE | — | 125.44% |
| AIC | 33,335.6 | — |

**失敗根本原因**：雙重差分（d=1, D=1）做 90 步外插時，undifferencing 會指數累積誤差。模型在訓練集表現良好（R²=0.81），但測試集完全崩壞。這是 SARIMAX 的固有限制：適合短期（1~7 天）預測，不適合 90 天長程外插。

---

### 11.2 XGBoost Tweedie 損失函數

**動機**：Tweedie 分佈（compound Poisson-Gamma）的 log link 保證預測非負，且對極端值更穩健，適合有長尾的營收分佈。

**實作**（`run_tweedie_xgboost.py`）：
1. 固定架構超參數，用 `TimeSeriesSplit` CV 掃描 `tweedie_variance_power` p ∈ {1.1, 1.2, …, 1.9}
2. 最佳 p=1.7（CV RMSE 最小）
3. 固定 p=1.7，Optuna 50 trials 調架構超參數

**結果**：

| 指標 | Test |
|------|------|
| R² | 0.348 |
| SMAPE | 38.64% |

（vs. 純 XGBoost baseline：R²=0.471，SMAPE=33.77%）

**失敗根本原因**：營收的極端值（春節）由管理決策驅動，並非 compound Poisson 結構。log link 壓縮了春節高峰的預測值——模型看到低 AverageRate（2026 春節策略），log link 再進一步縮小預測值，導致比 MSE 損失更差的表現。

---

### 11.3 Prophet 節假日效應建模

**動機**：Prophet 把每種 HolidayTag 視為獨立節假日效應，可以直接學到「春節 = 高峰」的關聯，不受樹模型葉節點均值限制。

**實作**（`run_prophet.py`）：
- 從非零 HolidayTag 建立 Prophet holiday DataFrame（6 種節假日類型，共 112 天）
- 加入 6 個 regressor：AverageRate、MinimumRate、MaximumRate、StopSellCount、AvailableQuantity、Revenue_Lag364
- `seasonality_mode="additive"`，yearly + weekly 季節性

**結果**：

| 指標 | Train | Test |
|------|-------|------|
| R² | 0.81 | −0.07 |
| SMAPE | — | 44.60% |

**失敗根本原因**：Prophet 的 regressor 是線性的。2026 春節 AverageRate 僅為歷史均值的一半（低價策略），線性 regressor 給出強烈負向修正，與節假日效應的正向信號衝突。非線性的「低價 × 春節 = 高佔房 × 高營收」交互效應無法被 additive 線性模型捕捉。

---

### 11.4 特徵工程探索（ReservationCount / RoomNights Lag364）

**動機**：原始 Excel 有 ReservationCount 和 RoomNights 被 DROP_COLUMNS 排除（直接用有 data leakage），但 Lag364 版本（去年同日值）對測試集安全。2026 春節的 AverageRate_Lag364 指向 2025 春節高房價，可提供正向錨點。

**新增 5 個特徵**：
- `ReservationCount_Lag364`、`RoomNights_Lag364`：去年同日訂房／占房數
- `AverageRate_Lag364`、`MinimumRate_Lag364`：去年同日房價
- `RateSpread`：MaximumRate − MinimumRate（定價幅度）

**三次實驗結果**：

| 實驗 | 特徵數 | XGBoost Test R² | SMAPE |
|------|--------|-----------------|-------|
| 加入全部 5 個新特徵 | 19 | 0.424 | 36.44% |
| 移除高相關特徵後 | 17 | 0.397 | 38.2% |
| 完全回退 | 15 | **0.471** | **33.77%** |

**失敗根本原因**：ReservationCount_Lag364 與 RoomNights_Lag364 和 Revenue_Lag364 的相關係數超過 0.90，引入強烈多重共線性。Optuna 在擴大的特徵空間中以 50 trials 找到不同的超參數（max_depth 6→3、learning_rate 0.008→0.004），泛化能力反而下降。SHAP 分析顯示 Revenue_Lag364 的重要性從第 1 名跌至第 10 名——票數被相關特徵瓜分。

**決策**：完全回退至 15 個特徵，特徵工程路線關閉。

---

### Section 11 總結

| 方法 | Test R² | SMAPE | 失敗原因 |
|------|---------|-------|----------|
| SARIMAX(1,1,1)(1,1,1)[7] | −0.93 | 125.44% | 90 天外插誤差爆炸 |
| XGBoost Tweedie (p=1.7) | 0.348 | 38.64% | log link 壓縮春節高峰 |
| Prophet + Holiday | −0.07 | 44.60% | 線性 regressor 無法捕捉非線性交互 |
| 特徵工程（Lag + Spread） | 0.424 | 36.44% | 多重共線性破壞 Optuna 搜尋路徑 |
| **純 XGBoost（baseline）** | **0.471** | **33.77%** | — |

**結論**：現有 15 個特徵的 XGBoost 仍為最佳單模型。2026 春節預測不準的根本問題（OOD 低房價策略）無法由模型架構解決，屬於業務決策變化。

---

## Section 12：TFT（Temporal Fusion Transformer）實驗（2026-05）

### 動機

TFT 是目前學術界與業界最受推薦的多步時序預測神經網路架構，具備：
- Variable Selection Network（VSN）：自動學習特徵重要性
- Multi-head attention：跨時間步的長程依賴
- 原生支援「已知未來特徵」（房價、假日標籤）與「未知未來特徵」（Revenue）的分離建模
- 不受葉節點均值限制，理論上能學到比 XGBoost 更極端的春節高峰值

### 環境設置

Python 3.14.4 不被 torch/pytorch-forecasting 支援（官方上限 3.12），需另建環境：
- 安裝 Python 3.12，建立 `.venv312`
- 安裝 `torch 2.11.0+cu128`（CUDA 12.8 wheel，相容 CUDA 13.1 Driver）
- 安裝 `lightning==2.5.0`、`pytorch-forecasting==1.7.0`

### 實作（`run_tft.py`）

**特徵角色分配**：

| 特徵 | TFT 角色 |
|------|----------|
| AverageRate, MinimumRate, MaximumRate, StopSellCount, AvailableQuantity | `time_varying_known_reals` |
| Revenue_Lag364 | `time_varying_known_reals`（測試期值指向 2025 同期，已知）|
| WeekdayTag, HolidayTag, VocationTag, CelebrationTag, ActivityTag, Month, Day_Type | `time_varying_known_categoricals` |
| Revenue | `time_varying_unknown_reals`（target）|
| Revenue_Lag_Holiday_Pos | 排除（NaN ~95%）|

**模型架構**：
- hidden_size=64，attention_head_size=4，dropout=0.1，hidden_continuous_size=32
- 總參數量：342,075
- max_encoder_length=365，max_prediction_length=90
- 損失函數：QuantileLoss（分位數 [0.1, 0.25, 0.5, 0.75, 0.9]）
- 取 0.5 分位數（中位數）作為點預測

**訓練設定**：
- GPU：NVIDIA GeForce RTX 3050（CUDA 可用）
- EarlyStopping（patience=15，monitor=val_loss）
- ModelCheckpoint（save_top_k=1）

### 結果

| 指標 | Train（in-sample）| Test |
|------|-------------------|------|
| 最佳 val_loss | 25,738.7 | — |
| R² | — | −1.44 |
| MAE | — | 92,972 |
| RMSE | — | 117,237 |
| SMAPE | — | 81.68% |

EarlyStopping 在 epoch 15 停止（最佳 epoch 為 epoch 0）。

### 失敗根本原因

**單一實體資料量不足，導致即時過擬合**：

1. **模型容量遠超資料多樣性**：342K 參數面對 1 個飯店、~980 個高度重疊的訓練窗口，模型在 epoch 0 後立即開始記憶訓練序列。訓練 loss 從 100k 降至 12k，但 val_loss 從 25k 升至 54k。

2. **驗證集只有 1 個樣本**：僅有 1 條 90 天的驗證序列，val_loss 的隨機雜訊極大，EarlyStopping 在最佳 epoch 為 epoch 0 的情況下等了 15 個 epoch 才停止，而這 15 個 epoch 已充分過擬合。

3. **TFT 設計假設**：TFT 的 attention 機制設計用於從多實體中學習跨實體的共同時序模式（幾十到幾百個飯店/門市）。單一實體的情況下，attention 無法學到跨序列的泛化規律。

### Section 12 總結

| 方法 | Test R² | SMAPE | 失敗原因 |
|------|---------|-------|----------|
| TFT（hidden=64，epoch 0 最佳）| −1.44 | 81.68% | 單實體過擬合，342K 參數 vs 1 間飯店 |
| **純 XGBoost（baseline）** | **0.471** | **33.77%** | — |

**結論**：TFT 在單一飯店場景下因資料多樣性不足而嚴重過擬合，不適用於此資料集。若未來能取得多間飯店的聯合資料，TFT 的跨實體學習能力可能發揮優勢。當前最佳方案仍為 15 特徵 XGBoost，R²=0.471。
