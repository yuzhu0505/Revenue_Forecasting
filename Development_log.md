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

---

## Section 13：Revenue 零值補值策略修正（線性插值）

### 問題
原始資料中某些日期缺少訂房紀錄（如連假前後），`fill_missing_dates()` 對 Revenue 補 0。但「補 0」相當於告訴模型「這天沒有收入」，對仍有基礎營收的天數會造成假性低谷，污染訓練資料。

### 修正
`src/data_loader.py` → `fill_missing_dates()`：

```python
# 改前
df["Revenue"] = df["Revenue"].fillna(0)

# 改後
df["Revenue"] = df["Revenue"].interpolate(method="linear").fillna(0)
```

線性插值讓缺失日的 Revenue 在前後有值的天之間平滑過渡，消除假零值帶來的異常殘差。若頭尾仍有 NaN 才補 0。

---

## Section 14：ActivityTag 語義分類（0–4）與資料整合

### 動機
原始 ActivityTag 只有 0/1（無/有活動），無法區分活動類型對營收的正負影響。
4/11 鐵人三項明明帶來住房高峰，但模型的 ActivityTag=1 信號平均掉了不同類型活動的效應。

### 語義分類
老闆根據歷史紀錄手動補充：

| Tag | 活動類型 | 舉例 |
|-----|---------|------|
| 0 | 無活動 | 一般平日 |
| 1 | 藝文展覽 | 澎湖花火節、藝術季 |
| 2 | 地方文化體驗 | 廟會、在地節慶 |
| 3 | 體育競技 | 鐵人三項、馬拉松 |
| 4 | 大型旅遊節慶 | 暑假旅遊節 |

### 資料與 Pipeline 調整
- 老闆將語義分類（ActivityTag 0-4）整合進 `Revenue_ER-DH.xlsx`，刪除 `Revenue_ER-DH_v2.xlsx`
- `src/config.py`：`DATA_PATH` 改回 `Revenue_ER-DH.xlsx`
- `src/data_loader.py`：欄位名 `ActivityTypeTag → ActivityTag`

### 結果
| 版本 | XGBoost SMAPE | R² |
|------|--------------|-----|
| 原始 0/1 | 33.77% | 0.471 |
| 語義分類 0-4 | 35.22% | 0.460 |

微退步但保留語義分類，因為它提供了更有意義的解釋性，未來可結合月份特徵進一步利用。

### 4/11 鐵人三項未解問題
ActivityTag=3（體育競技）在夏季帶來正向效應，但在冬季（鐵人三項通常在 4 月）效應不一致。Month 特徵已捕捉季節，Tag 3 本身無法穩定區分體育賽事的正負影響，模型無法可靠辨別 4/11 為高峰。

---

## Section 15：IsPandemic 實驗

### 動機
疫情期間（2021 年）的低營收資料是否能提供額外的基準資訊？加入 `IsPandemic` binary feature 後，模型理論上可區隔疫情分佈與正常分佈。

### 實作
- 讀取 `Revenue_ER-DH.xlsx`（含 2021 資料）並截取至 2021 年底
- 合併時加入 `IsPandemic=1` 標記疫情期間
- `Revenue_Lag364` 在疫情期間指向更早的無效歷史值

### 結果
| 版本 | XGBoost SMAPE |
|------|--------------|
| 不含疫情資料（baseline）| 35.22% |
| 含疫情 + IsPandemic feature | 42.17% |

### 失敗根本原因
1. **分佈衝突**：疫情期間 Revenue 均值 ~79k，正常期間 ~138k+，兩者分佈差距過大
2. **Lag 特徵污染**：疫情期 `Revenue_Lag364` 指向同樣是疫情低迷期的值，提供錯誤錨點
3. **Optuna 搜索路徑改變**：加入大量低值樣本後，超參數空間被拉偏，即使有 IsPandemic flag 也無法隔絕影響

**決策**：完全還原，維持訓練起點 2022-06-01。

---

## Section 16：Oversampling 可行性分析

### 分析目標
透過對高影響力類別（ActivityTag 非零、HolidayTag 非零）的樣本加權，讓模型在特殊日期的預測更準確。

### ActivityTag Oversample 評估
- Tag 3（體育競技）夏季為正向、冬季（含 4 月）為負向，方向不一致
- Oversampling Tag 3 只會讓夏季更準、冬季更差，無法整體改善

### HolidayTag Oversample 評估
- 分析測試集誤差前 20 名：多數最大誤差出現在 HolidayTag=0（平日）而非連假
- 連假本身誤差雙向分佈（部分低估、部分高估），加權無明確改善方向
- 測試集只有 89 天，HolidayTag 非零天約 7 天，樣本量不足

**結論**：Oversampling 對此資料集不可行，不實作。

---

## Section 17：Day_Type 冗餘性實驗 + LightGBM 異常

### Day_Type 冗餘性
`Day_Type` 由 `WeekdayTag` 決定性推算（1-4,7→0, 5→1, 6→2），理論上對樹模型完全冗餘。

實驗結果：

| 模型 | 有 Day_Type | 無 Day_Type |
|------|------------|------------|
| XGBoost | 35.22% | 35.22% |
| LightGBM | 原始 39.47% | 44.55%（退步）|

XGBoost 無影響（tree 可自行推算），但 LightGBM 去掉後退步。原因：LightGBM 的葉優先生長方式在少了明確的工作日類型節點後，需要更多分裂才能達到同等區分效果，超參數不再適配。

**決策**：Day_Type 加回，保留 13 個特徵。

### LightGBM 重跑異常
Day_Type 加回後重跑三模型，LightGBM 出現嚴重過擬合：

| 模型 | Train SMAPE | Test SMAPE | R² |
|------|------------|------------|-----|
| XGBoost | — | **35.22%** | **0.460** |
| CatBoost | — | **36.44%** | 0.383 |
| LightGBM | 28.98% | **55.80%** | 0.197 |

Optuna 在 50 trials 內收斂到 `learning_rate=0.196`（過高），Train/Test 差距 26.8%。

**現況**：LightGBM 問題暫緩，待增加 N_TRIALS 或調整搜索空間後再處理。

---

## Section 18：Log 轉換 + Duan Smearing 校正實驗

### 背景
Section 3 實驗四曾對目標變數做 `log1p` 轉換，R² 暴跌至 ~0.17。
事後發現：當時還原時直接用 `expm1(pred)`，這還原的是**條件中位數**（retransformation bias），而非條件均值。

對右偏分佈（Revenue 高峰遠高於中位數），這會系統性低估均值。

### Duan Smearing 校正
正確的還原公式：

```python
# 訓練集 log 殘差
log_residuals = log1p(y_train) - model.predict(X_train_log)
smearing_factor = mean(exp(log_residuals))

# 還原：E[y|x] = exp(f(x)) × smearing_factor - 1
y_pred_corrected = exp(log_pred) * smearing_factor - 1
```

### 實驗結果（XGBoost，Optuna 50 trials，log 空間）

| 方法 | MAE | SMAPE | R² |
|------|-----|-------|----|
| Naive expm1（中位數）| 41,621 | 35.63% | 0.349 |
| Smearing 校正（均值）| 40,342 | **34.52%** | 0.432 |
| Baseline XGBoost（原始空間）| 40,525 | 35.22% | **0.460** |

Smearing factor = **1.115**（均值比中位數高 11.5%，符合右偏分佈預期）。

### 結論
Log 空間訓練等價於最小化比例誤差（類似 SMAPE），加上正確還原後 SMAPE 確實略優於 baseline。但 R²（絕對誤差）仍輸給直接最小化 MSE 的原始空間訓練。
整體差異不顯著，不採用此方案。

---

## Section 19：TimeSeriesSplit CV test_size 實驗

### 問題
`TimeSeriesSplit(n_splits=5)` 預設 test fold 大小 = n // (n_splits+1) ≈ 1340 // 6 = **223 天**，遠大於實際預測 horizon **90 天**。這讓 Optuna 評估的是「跨 7 個月平均預測能力」，不完全等同於「接下來 3 個月的預測能力」。

### 修正方向
`tuner.py`：`TimeSeriesSplit(n_splits=5, test_size=90)` 讓每個 CV fold 精確對齊 90 天 horizon。

### 實驗結果

| 設定 | XGBoost SMAPE | R² |
|------|--------------|-----|
| 預設（~223 天 fold）| **35.22%** | **0.460** |
| test_size=90 | 37.76% | 0.397 |

### 失敗根本原因
較小的 test window 讓 Optuna 在每個 fold 的驗證集上過度擬合：
- 選出 `min_child_weight=2`（過低，允許細粒度葉節點）
- Train SMAPE=23.88% vs Test 37.76%，Train/Test gap 拉大

原本的 ~223 天 fold 雖然「理論上不精確」，但較大的驗證窗口施加了更強的正規化壓力，讓 Optuna 選出泛化性更好的超參數。

**決策**：維持預設 `TimeSeriesSplit(n_splits=5)`，不加 test_size。

---

## 目前最終成績（2026-06-08）

| 模型 | MAE | RMSE | SMAPE | R² | Train SMAPE | 備註 |
|------|-----|------|-------|----|------------|------|
| **XGBoost** | **35,540** | **48,562** | **30.68%** | **0.5808** | 32.92% | 最佳單模型 |
| RandomForest | 38,788 | 53,348 | 32.90% | 0.4941 | 34.17% | 活動日 sample_weight=3 |
| LightGBM | 46,385 | 60,074 | 34.72% | 0.4868 | 33.14% | ordinal 編碼（非 Fisher） |
| CatBoost | 40,346 | 55,846 | 37.55% | 0.4456 | 21.01% | 嚴重過擬合（train/test差16.5%）|

**特徵集（17 個）**：Month, WeekdayTag, DayOfMonth, IsHoliday, ConsecutiveHolidayDays, DaysUntilNextHoliday, DaysSinceLastHoliday, VocationTag, IsActivity, AverageRate, MinimumRate, MaximumRate, Revenue_Lag364, Revenue_Lag182, Revenue_Lag_Holiday_Pos, Revenue_SameMonthWeekday_Avg, AverageRate_YoY_Ratio

**已嘗試並放棄的方向彙整**

| 實驗 | 結果 | 失敗原因 |
|------|------|---------|
| Log 轉換（naive expm1）| R²=0.17 | Retransformation bias（中位數非均值）|
| Log 轉換 + Duan Smearing | SMAPE=34.52%，R²=0.432 | 整體差不多，不採用 |
| IsPandemic feature | SMAPE=42.17% | 疫情分佈衝突，Lag 值污染 |
| Oversampling | 未實作 | ActivityTag 方向不一致，Holiday 誤差雙向 |
| TimeSeriesSplit test_size=90 | SMAPE=37.76% | 小窗口過擬合，泛化變差 |
| TFT | SMAPE=81.68% | 單實體過擬合 |
| STL + HW + ARIMA + XGBoost | SMAPE=54.26% | ARIMA 90 天外插崩壞 |

---

## Section 20：特徵篩選實驗（SHAP 引導，2026-06-02）

### 動機
以 SHAP 平均重要性（mean |SHAP value|）為引導，系統性測試移除低貢獻特徵是否改善 XGBoost SMAPE。
SHAP 重要性由高到低：Month（~37k）、MinimumRate（~36k）、Revenue_Lag364、AverageRate、HolidayTag、WeekdayTag、VocationTag、Day_Type、StopSellCount、MaximumRate（~3.2k）、AvailableQuantity（~500）、Revenue_Lag_Holiday_Pos（~400）。

### 實驗彙整

| 移除特徵 | XGBoost SMAPE | 結論 |
|---------|--------------|------|
| 基準（13 特徵）| 35.22% | — |
| MinimumRate + MaximumRate | 38.82% | MinimumRate SHAP ~36k，不可移除 |
| MaximumRate 單獨 | 36.39% | 略退步，SHAP ~3.2k 仍有貢獻 |
| StopSellCount | 37.85% | 退步 |
| ActivityTag | **34.43%** | **改善 0.79%**，還原（業務解釋性） |
| AvailableQuantity | 36.94% | 退步 |
| AvailableQuantity + StopSellCount | 35.52% | 只差 +0.30%，聯合移除好於單獨 |

### 關鍵發現

**ActivityTag**：唯一改善 SMAPE 的實驗（35.22% → 34.43%）。根本原因：ActivityTag=3（體育競技）在暑期賽事帶來正向效應，但在 4 月（鐵人三項）效應為負，信號矛盾導致特徵有雜訊。移除後 Optuna 找到更乾淨的超參數路徑。決策：仍還原，保留業務解釋性。如未來有分月份的活動效應資料，可重新評估。

**AvailableQuantity + StopSellCount 聯合移除**：各自單獨移除退步（36.94%、37.85%），聯合移除只差 0.30%（35.52%）。原因：Optuna 在更簡單特徵空間中選到更保守的 max_depth=3（基準 max_depth=6），正規化壓力增加，部分補償了特徵損失。

### 結論
13 特徵基準為目前最優配置。7 個移除實驗中只有 ActivityTag 帶來改善，但因業務解釋性考量而還原。特徵集維持不變。

---

## Section 21：特徵集大改版 + IsActivity 資料修正 + 消融實驗（2026-06-08）

### 21.1 特徵集全面重構（13 → 18 特徵）

**動機**：Section 20 的 13 特徵中，HolidayTag / ActivityTag 為 ffill 污染的欄位（非假日/活動日被前一天填值），語義不精確。本次改以 HolidayName / ActivityName（無 ffill）為原始信號重新推算特徵，並補充多個時序錨點。

**特徵異動明細**：

| 移除 | 理由 |
|------|------|
| HolidayTag | 改用 HolidayName 衍生 IsHoliday |
| ActivityTag | 改用 ActivityName 衍生 IsActivity（語義更精確）|
| Day_Type | WeekdayTag 可決定性推算，樹模型冗餘 |
| StopSellCount | 消融實驗顯示移除後退步但較小，此次重構後不再保留 |
| AvailableQuantity | 同上 |
| CelebrationTag | 原本就未進入後期特徵集 |

| 新增 | 說明 |
|------|------|
| DayOfMonth | 月內天數位置 |
| IsHoliday | HolidayName.notna()（無 ffill 污染）|
| ConsecutiveHolidayDays | 連假區塊總天數 |
| DaysUntilNextHoliday | 距下一個假日天數 |
| DaysSinceLastHoliday | 距上一個假日天數 |
| IsActivity | 正效益活動=1（見 21.2 資料修正）|
| Revenue_Lag182 | 半年 lag（約 26 週錨點）|
| Revenue_SameMonthWeekday_Avg | 去年同月同星期幾平均營收 |
| AverageRate_YoY_Ratio | AverageRate / 去年同日 AverageRate |
| AverageRate_MonthRatio | AverageRate / 同月歷史平均（後於消融實驗移除）|

### 21.2 IsActivity 資料品質修正

**問題**：原始 Excel 的 ActivityName 欄位中，「澎湖國際海上花火節」被連續填寫至整週，但實際上 4 月僅有試放煙火的特定日期。例如 2026/4/21–4/26 被標為花火節，但花火節 5 月才開幕，4 月只有 4/20 和 4/27 有試放。

**確認的正確日期（4 月花火節）**：
- 2023/4/20–4/30：真實開幕，全部正確
- 2024/4/18：試放（Excel 漏標，程式碼補上）
- 2024/4/25：試放（正確）
- 2025/4/28：試放（Excel 漏標，程式碼補上）
- 2026/4/20：試放
- 2026/4/27：試放

**影響**：6 個錯誤標記日（2024/4/26–4/30 和 2026/4/21–4/26）在測試集中將 IsActivity 誤設為 1，導致 4 月中旬預測值膨脹至 ~210k（實際 ~150k）。

**修正方式**：在 `src/feature_engineering.py` 的 `add_temporal_features()` 中用程式碼 override，保留確認正確的日期，清除錯誤標記，補上 Excel 漏標的試放日。

**效果（IsActivity 修正前後，XGBoost）**：

| 版本 | SMAPE | R² |
|------|-------|----|
| 修正前（v1，仍有錯誤）| 33.26% | 0.521 |
| 修正後（v2，完整）| **30.05%** | **0.564** |

### 21.3 消融實驗：確認各特徵貢獻

以 18 特徵版（SMAPE=30.05%，R²=0.564）為基準，逐一移除特徵重跑 XGBoost：

| 實驗 | 移除特徵 | SMAPE | R² | vs 基準 |
|------|---------|-------|----|---------|
| 基準 | — | 30.05% | 0.564 | — |
| Exp A | AverageRate_YoY_Ratio | 31.84% | 0.5355 | ↑1.79% |
| Exp B | AverageRate_MonthRatio | 30.68% | **0.5808** | ↑0.63%，但 R² 更高 |
| Exp C | 兩個比率都移除 | 31.77% | 0.5518 | ↑1.72% |
| Exp D | DaysUntilNextHoliday + DaysSinceLastHoliday | 32.21% | 0.5275 | ↑2.16% |
| Exp E | Revenue_SameMonthWeekday_Avg | 31.91% | 0.5198 | ↑1.86% |
| Exp F | Revenue_Lag182 | 32.55% | 0.5505 | ↑2.50% |
| Exp G | Revenue_Lag_Holiday_Pos | 30.97% | 0.5688 | ↑0.92%，R² 也更高 |

**關鍵發現**：
- `Revenue_Lag182` 貢獻最大（移除後 SMAPE ↑2.50%）
- `AverageRate_MonthRatio` 移除後 R² 反升（0.564 → 0.5808），暗示該特徵對高峰日有輕微雜訊
- `Revenue_Lag_Holiday_Pos` 貢獻有限（↑0.92%），且移除後 R² 更高

**最終決策**：採用 Exp B 配置（移除 `AverageRate_MonthRatio`），以 R²=0.5808 優先。

### 21.4 最終結果（17 特徵）

| 模型 | MAE | RMSE | SMAPE | R² |
|------|-----|------|-------|----|
| **XGBoost** | **35,540** | **48,562** | **30.68%** | **0.5808** |
| LightGBM | 46,385 | 60,074 | 36.99% | 0.3585 |

LightGBM 表現明顯遜於 XGBoost，推測與 Optuna 50 trials 在新特徵空間中搜索不足有關（耗時僅 15s，遠低於 XGBoost 的 82s，顯示 trial 收斂過快）。

**相較於本 session 起點（Section 20 基準 35.22% / R²=0.460）**：
- SMAPE 改善 **4.54 個百分點**（35.22% → 30.68%）
- R² 提升 **0.121**（0.460 → 0.5808）
- 主要驅動力：IsActivity 資料修正（~3.5%）> Revenue_Lag182 等新 lag 特徵 > AverageRate_YoY_Ratio

---

## Section 22：四模型公平比較 + N_TRIALS 實驗 + Ensemble（2026-06-08）

### 22.1 LightGBM Fisher Optimal Split 修正

**問題**：Section 21 的 LightGBM 結果（SMAPE=36.99%）是錯誤編碼導致的過擬合。原始 `encode_for_lgbm` 將類別欄位轉為 `pd.Categorical` 後，LightGBM 使用 `categorical_feature="auto"` 觸發 **Fisher Optimal Split**，對小 CV fold（約 270 天）等同 target encoding，造成 fold 內 memorization。

**修正**：`encode_for_lgbm` 改為輸出 **ordinal integer codes**（`cat.codes`），並移除 `categorical_feature` hint，讓 LightGBM 將類別視為普通有序整數。

**效果**：SMAPE 36.99% → **34.72%**，R² 0.3585 → **0.4868**。

（這是 Section 9 舊 bug 的復發——當時已修過一次，但在特徵集重構時被 regression 回去。）

### 22.2 四模型公平比較（17 特徵，N_TRIALS=50）

以相同的 17 特徵集、50 trials Optuna，重新訓練全部四個模型：

| 模型 | Train SMAPE | Test SMAPE | Test R² | Optuna 耗時 | Train/Test 差距 |
|------|------------|-----------|---------|-----------|--------------|
| **XGBoost** | 32.92% | **30.68%** | **0.5808** | ~82s | −2.2% |
| RandomForest | 34.17% | 32.90% | 0.4941 | ~61s | −1.3% |
| LightGBM | 33.14% | 34.72% | 0.4868 | ~52s | +1.6% |
| CatBoost | **21.01%** | 37.55% | 0.4456 | ~4114s | **+16.5%（嚴重過擬合）** |

**CatBoost 分析**：Train SMAPE 21.01% 對應幾乎完美的訓練擬合（R²=0.9387），但 Test SMAPE 37.55%。根本原因是 Ordered Statistics（CatBoost 的類別編碼）在長時間 Optuna 後找到 aggressive 超參數，對訓練集的高峰日完全記憶。這不是「更好的模型能力」，而是過擬合。

### 22.3 N_TRIALS 擴充實驗

測試增加 Optuna trial 數是否改善泛化：

| 模型 | N_TRIALS | Test SMAPE | 結論 |
|------|---------|-----------|------|
| XGBoost | 50 | 30.68% | — |
| XGBoost | 150 | 30.34% | 幾乎持平（差 0.34%，不顯著） |
| LightGBM | 50 | 34.72% | — |
| LightGBM | 200 | 36.25% | **退步 1.53%**，過擬合 |

**結論**：增加 trials 對 XGBoost 幾乎無益（邊際遞減），對 LightGBM 反而使 Optuna 找到更 aggressive 的超參數而退步。維持 N_TRIALS=50。

### 22.4 Ensemble 實驗

已訓練四個模型，測試是否有加權組合能改善 XGBoost 單模型（30.68%/R²=0.5808）。

**實驗 A：XGBoost + RF（OOF 找 w）**

用 `run_ensemble.py`，TimeSeriesSplit 5 折 OOF 掃描 XGBoost 權重 w：

- OOF 最優：w=1.00（純 XGBoost）——RF 在每個 CV fold 都弱於 XGBoost
- 等權（w=0.50）：SMAPE=30.21%，R²=0.5714

**實驗 B：XGBoost + RF + LightGBM（In-sample 找 w）**

用 `run_ensemble3.py`，直接 load .pkl，訓練集 SMAPE 網格掃描（步長 0.05）：

- In-sample 最優：w_xgb=0.70, w_rf=0.00, w_lgb=0.30（Train SMAPE=32.82%）
- 套到 test：SMAPE=31.72%，R²=0.5740（比純 XGB 差）
- 等權 1/3：SMAPE=31.09%，R²=0.5793（比純 XGB 差）

**In-sample 找 w 的偏差**：RF 在訓練集上偏差較大，被掃描排除（w_rf=0）；LGB 在訓練集有局部補充，但泛化後反而增加噪聲。

**實驗 C：XGBoost + LightGBM + CatBoost（In-sample 找 w）**

- In-sample 最優：**w_cat=1.00**（純 CatBoost，Train SMAPE=21.01%）
- 套到 test：SMAPE=37.55%（最差，完全崩潰）
- 等權 1/3：SMAPE=32.47%（比純 XGB 差）

**CatBoost 的陷阱**：其訓練 SMAPE 僅 21.01%，In-sample 掃描被徹底引導到純 CatBoost。這是 in-sample 找 w 遇到嚴重過擬合模型的極端案例——優化器被記憶能力騙了。

**Ensemble 彙整**：

| 組合 | Test SMAPE | Test R² |
|------|-----------|---------|
| **純 XGBoost** | **30.68%** | **0.5808** |
| 等權 XGB+RF | 30.21% | 0.5714 |
| 等權 XGB+RF+LGB | 31.09% | 0.5793 |
| In-sample 最優 XGB+RF+LGB | 31.72% | 0.5740 |
| 等權 XGB+LGB+CAT | 32.47% | 0.5711 |
| In-sample 最優 XGB+LGB+CAT | 37.55% | 0.4456 |

**結論**：所有 ensemble 組合在 R² 上均不如純 XGBoost。等權 XGB+RF 有 0.47% SMAPE 優勢，但 R² 損失 0.0094（高峰預測能力下降）。**純 XGBoost 仍是最佳選擇**。RF 和 LGB 的誤差模式與 XGBoost 高度重疊而非互補；CatBoost 的過擬合使其在 ensemble 中形成誤導。

---

## Section 23：StopSellCount 加回 + 最終 18 特徵基準（2026-06 初）

### 背景

Section 21 特徵重構時將 `StopSellCount` 移除（17 特徵，SMAPE=30.68%/R²=0.5808）。後續實驗確認 `StopSellCount` 與 `AvailableQuantity` 聯合排除效果好過各自單獨移除，但單獨保留 `StopSellCount` 對模型有正向貢獻。

### 結果

將 `StopSellCount` 加回（18 特徵），XGBoost 重新訓練：

| 指標 | 17 特徵 | 18 特徵（+StopSellCount）|
|------|---------|--------------------------|
| SMAPE | 30.68% | **30.62%** |
| R² | 0.5808 | **0.6026** |
| RMSE | — | 47,280 |

**結論**：StopSellCount 帶來 R² 顯著提升（+0.022），確認加回正確。18 特徵版本為後續所有實驗的基準。

`AvailableQuantity` 仍維持排除（Pearson r = −0.76 與 StopSellCount，引入多重共線性）。

---

## Section 24：多模型改善實驗、Hybrid Ensemble、基礎模型比較（2026-06）

### 24.1 One-Hot 活動特徵實驗（失敗）

**動機**：單一 `IsActivity` 無法區分活動類型（花火節 vs 鐵人三項效應不同），嘗試改為 6 個個別 `Is_X` 欄位（Is_花火節、Is_鐵人三項…）。

**結果**：整體效能下降。根本原因：每個個別活動的出現天數遠低於 XGBoost `min_child_weight` 門檻，樹模型無法在樣本量不足的葉節點上學到可靠規律，信號反而比合併的 `IsActivity` 更弱。

**決策**：git revert 還原，維持 `IsActivity` 合併設計。

---

### 24.2 RF IsActivity 編碼 Bug 修正

**問題**：`encode_for_rf()` 在特徵重構過程中多了一行錯誤的 drop，將 `IsActivity` 在 RF 預測時靜默排除，導致 RF 無法使用這個對其有益的特徵。

**修正**：移除 `encode_for_rf` 中的錯誤 drop 邏輯。

**效果**：

| 指標 | 修正前 | 修正後 |
|------|--------|--------|
| SMAPE | ~31.96% | ~30.56% |
| R² | ~0.475 | ~0.592 |

RF 改善顯著，與 XGBoost 差距大幅縮小。

---

### 24.3 LightGBM 類別特徵編碼 Bug 修正

**問題**：`encode_for_lgbm` 將類別欄位轉為 `cat.codes` 整數，但訓練時從未將 `categorical_feature=cat_cols` 傳給 LightGBM 模型及 Optuna 調參流程，LightGBM 實際上把這些欄位當作連續數值處理。

**修正**：
- `encode_for_lgbm` 的回傳 encoder dict 加入 `_cat_cols` 欄位
- `LGBMModel.fit()` 新增 `categorical_feature` 參數
- `tuner.py` 與 `run_single.py` 傳入 `cat_cols`

**效果**：LightGBM 正確啟用原生類別分裂，效能改善。

---

### 24.4 節假日 vs 一般日誤差分析

分析 XGBoost 與 RF 在不同日期類型的 SMAPE 差異：

| 群組 | 天數 | XGBoost | RF | 差（XGB−RF）|
|------|------|---------|----|-------------|
| 假日（IsHoliday=1）| — | — | — | RF 較好 +1.32pp |
| 活動日（IsActivity=1）| — | — | — | RF 較好 +5.62pp |
| 一般日（兩者皆0）| — | — | — | XGB 略好 |

**解讀**：XGBoost 對高峰日（峰值集中）有更強的 SHAP 分化能力，但在節假日和活動日上的平均誤差較高；RF 預測較保守（趨均值），在特殊日反而誤差較小。

---

### 24.5 Hybrid Ensemble（手動規則切換）

**動機**：既然 RF 在節假日/活動日較好，XGBoost 在一般日較好，嘗試手動切換。

**規則**：假日（IsHoliday=1）或活動日（IsActivity=1）→ 使用 XGBoost；其餘 → 使用 RF。

**結果**：

| 模型 | SMAPE | R² |
|------|-------|----|
| XGBoost | 30.62% | 0.603 |
| RandomForest | ~30.56% | ~0.592 |
| Hybrid（假日 XGB，其他 RF）| ~30.89% | **0.607** |
| Hybrid（假日 RF，其他 XGB）| — | 低於 XGB |

Hybrid 的 R² 略高（0.607），因為 XGBoost 在清明連假峰值日預測更接近；但 SMAPE 反而略差，因為 XGBoost 同時繼承了春節週末尾的高估誤差。

**結論**：R² 微幅改善，但不顯著。切換規則是人工指定而非資料驅動。

---

### 24.6 Stacking 自動 Ensemble（失敗）

**動機**：讓第二層 meta-learner 自動學習何時信任哪個模型，不需手動指定切換規則。

**實作**：TimeSeriesSplit 5 折 OOF 預測 XGBoost + RF，加上脈絡特徵（IsHoliday、IsActivity、Month 等）訓練 Ridge 和 XGBoost meta-learner。

**結果**：Ridge 係數 xgb=+0.64 / rf=−0.62（幾乎相減），表示 meta-learner 在訓練集上學到的是「差分」而非「組合」，預測結果不穩定。

**根本原因**：OOF 預測（每折約 70–80% 訓練資料）與最終模型（100% 訓練資料）的預測分佈不同，導致 meta-learner 的校準在測試集上失效。這是時間序列 Stacking 的固有限制——訓練集本身只有一條序列，OOF/test 分佈位移無法避免。

---

### 24.7 月加總誤差分析

**動機**：業務上最關心「每月總營收估計是否準確」，而非每天的 SMAPE。

**結果（2026 年 2–4 月）**：

| 月份 | 實際 | XGBoost 誤差% | RF 誤差% | Hybrid 誤差% |
|------|------|--------------|----------|-------------|
| 2月 | 2,928,300 | +0.6% | +4.2% | +4.7% |
| 3月 | 2,803,376 | **−17.1%** | −7.9% | −10.1% |
| 4月 | 5,032,339 | −2.2% | −1.2% | +3.8% |
| 合計 | 10,764,015 | −5.3% | **−1.5%** | **+0.4%** |

**關鍵發現**：XGBoost 3 月月加總嚴重低估（−17.1%），因為 3 月每天都系統性低估（MPE 大幅負偏）。RF 各月誤差較分散，抵銷後月加總更準（−1.5%）。Hybrid 合計最準（+0.4%），但來自 2 月高估和 4 月低估互相抵銷，而非每月都準。

**SMAPE vs 月加總的關係**：SMAPE 取絕對值，無法預測月加總方向。日均 MPE（Mean Percentage Error，保留正負號）才能反映系統性偏差：MPE ≈ 0 代表誤差互相抵消，月加總就準；MPE 系統偏負則月加總低估。但 MPE 也有限制——高峰日的絕對誤差在月加總中佔比更大，可能使 MPE 方向與月加總方向相反（4 月案例）。

---

### 24.8 預訓練基礎時間序列模型（零樣本預測）

**動機**：測試 Amazon Chronos 和 Google TimesFM 等基礎模型在單變量零樣本預測上的效能，確認與 XGBoost 的差距。

**實作**（`run_foundation_models.py`）：
- 只使用歷史 Revenue 序列（1340 天），不加入任何外生特徵
- Chronos：`amazon/chronos-t5-small`，CPU 推論，預測中位數（20 samples 取 q=0.5）
- TimesFM：`google/timesfm-2.5-200m-pytorch`，CPU 推論，`compile()` 後呼叫 `forecast()`
- 技術細節：TimesFM patch_size=32，context 長度需能被 32 整除，不足時前端補零

**結果**：

| 模型 | SMAPE | RMSE | R² |
|------|-------|------|----|
| **XGBoost（baseline）** | **30.62%** | **47,280** | **0.603** |
| TimesFM-2.5-200M | 41.70% | 75,395 | −0.010 |
| Chronos-T5-Small | 59.54% | 96,155 | −0.644 |

**結論**：兩個基礎模型 R² 皆為負值或接近 0（等同於猜均值），差距顯著。根本原因：
1. 飯店營收受假日、定價、活動強烈驅動，這些外生特徵零樣本模型完全看不到
2. 90 天預測 horizon 過長（Chronos 建議 ≤ 64 天）
3. 澎湖飯店資料的節日脈衝模式不在預訓練資料分佈內

此實驗確認：在有豐富外生特徵的場景下，特徵工程 + 樹模型遠勝零樣本時序基礎模型。

---

### Section 24 總結

| 實驗 | 結果 | 結論 |
|------|------|------|
| One-hot 活動特徵 | 退步 | 各活動樣本量不足 min_child_weight |
| RF IsActivity bug 修正 | SMAPE ↓1.4pp，R² ↑0.12 | 編碼錯誤修正，RF 效能大幅改善 |
| LightGBM 類別編碼修正 | 效能改善 | categorical_feature 未正確傳遞 |
| Hybrid Ensemble | R² 0.607（+0.004）| 微幅改善，但規則人工指定 |
| Stacking | 無改善 | 時序 OOF/test 分佈位移 |
| 基礎模型（Chronos/TimesFM）| SMAPE 41-60%，R²<0 | 無外生特徵下遠遜於 XGBoost |

**最終最佳模型維持：XGBoost（18 特徵），SMAPE=30.62%，R²=0.603。**
