# [🧪 模擬進化驗證中・勿落真錢] Argon NBA v1.5 — 四層隔離量化籃球預測系統

> **本金保護硬閘口狀態：`[🧪 模擬進化驗證中・勿落真錢]`（`PHASE2_LIVE_UNLOCKED = False`）**
> 本系統已完成 **Phase 1.5 對抗審計工程修正與 2,643 場嚴格時序無洩漏重測**。未經人工審閱拍板前，所有實盤推送與自動巡邏下單接口均由 [`argon_nba/safety_gate.py`](argon_nba/safety_gate.py) 硬性封鎖。

---

## 一、四層隔離架構（Phase 1.5 無洩漏升級版）

- **100% 純 Python 標準庫**：零第三方付費或外部套件依賴，可直接於 GitHub Actions 免費環境執行增量更新與測試。
- **Layer 1（[`argon_nba/layer1_ratings.py`](argon_nba/layer1_ratings.py)）**：
  - 每 100 回合對手修正 `ORtg` / `DRtg` 與 48 分鐘標準化 `Pace`（消除加時虛增回合）。
  - **雙時間尺度解耦**：球隊相對攻守效率採用 `40` 日半衰期 ＋ 低收縮 `ridge_eff = 4.0`（經 `2023-24` 分塊交叉驗證選取凍結）；聯盟整體得分與節奏基準採用 `11.0` 日短半衰期（跟貼季內吹罰尺度變化），並將季後賽觀測還原至常規賽尺度。
  - **Four Factors 籃球版 xG**：拆解進攻端與防守端短期三分／罰球運氣波動。
- **Layer 2（[`argon_nba/layer2_situational.py`](argon_nba/layer2_situational.py)）**：
  - **雙時間軸嚴格陣容隔離**：
    - `mode="open_t6h"`（用於 Benchmark B 對開盤線）：物理隔絕目標賽事任何 Boxscore／正選／出場分鐘欄位（突變測試驗證變動為 `0.000000`），只用 `< game_utc` 最近 5 場滾動輪換與賽程疲勞。
    - `mode="close_t30m"`（用於 Benchmark A 與實戰 T-30m）：只允許使用「官方正選 5 人（`starter_player_ids`）」及「歷史 Top-8 核心輪換中明確缺陣者」，100% 剔除第 9–15 名板凳末端球員，杜絕大比數垃圾時間上陣人數洩漏。
  - 賽程疲勞矩陣（主客 `B2B`、`3-in-4`、`4-in-6`、高原主場加成）及球員缺陣對 `Pace` 之邊際影響。
- **Layer 3（[`argon_nba/layer3_simulator.py`](argon_nba/layer3_simulator.py)）**：
  - 雙變量常態分佈 ＋ 加時（OT）三組件右偏混合分佈（嚴禁足球泊松模型）。
  - 於 `2023-24` 凍結線性斜率校準（`actual_margin ~ α + β * raw_margin`）、按預期節奏縮放之異方差 `σ_margin(pace)`、主勝率 Probit 校準、以及顯式 `is_playoff`（季後賽／附加賽）降速修正。
- **Layer 4（[`argon_nba/layer4_decision.py`](argon_nba/layer4_decision.py)）**：
  - 唯一允許讀取 `market_*` 之決策層，只評估低抽水池：**單場讓分盤（Spread）** 與 **單場大小分（Total）**（模擬馬會 `1.88 / 1.88`，盈虧線 `53.19%`）。
  - 內置 `LINE_DRIFT_AGAINST` 逆風護盾、條件式 `MODEL_BLIND_SPOT_CAP`（無核心傷停支撐時 `6.5 / 9.0` 分或獨行 EV `>8%` 攔截；確認 Top-8 核心缺陣且尖端 Steam 同向時放寬至 `12.0 / 15.0` 分），並預置純函式 `evaluate_hkjc_lag_ev(...)` 供 Phase 2 計算馬會即時滯後價差 EV。

---

## 二、Phase 1.0 vs Phase 1.5 樣本外盲測對照摘要（`N = 2,642` 場未見 OOS 賽事）

完整數據與分桶細節請參閱 [`reports/walkforward_report.md`](reports/walkforward_report.md)。

| 審計指標（`2024-25`＋`2025-26` 未見賽事） | Phase 1.0 | Phase 1.5 `open_t6h`（零目標場欄位） | Phase 1.5 `close_t30m`（正選+Top8缺陣） | 尖端收盤線／目標 |
| :--- | :---: | :---: | :---: | :---: |
| **純模型 Margin MAE / RMSE** | 11.403 / 14.581 | **11.224 / 14.341** | **11.112 / 14.226** | `10.809 / 13.892` |
| **純模型 Total MAE / RMSE** | 15.004 / 18.843 | **14.681 / 18.404** | **14.663 / 18.370** | `14.307 / 17.934` |
| **純模型 Win LogLoss** | 0.6125 | **0.5989** | **0.5940** | `0.5808` |
| **純模型主勝率 Win ECE** | 6.56% | **1.36%** | **1.61%** | 目標 **`<= 2.50%`** |
| **純模型 >65% 熱門勝率偏差** | +7.27% | **+0.05%** | **+0.47%** | 目標 **`±2.50%` 內** |
| **OOS `actual_margin ~ pred_margin` 斜率** | ~1.486 | **1.058** | **1.074** | 理想無偏 **`~1.000`** |
| **OOS 季後賽+附加賽 Total MAE (`N=181`)** | — | **13.59** | **13.59** | 優於收盤線 `14.03` |

- **乾淨零洩漏 `open_t6h` Benchmark B（對開盤線 @ 馬會 `1.88`）**：
  - **Total Open**：`p >= 53.2%` 共 `1,728` 注（`935-793-0`），ATS **`54.11%`**，平均 CLV **`+1.093` 分（`+2.26%`）**，馬會 `1.88` ROI **`+1.72%`**；高信心 `p >= 57.5%` 共 `842` 注（`472-370-0`），ATS **`56.06%`**，平均 CLV **`+1.555` 分（`+3.19%`）**，馬會 `1.88` ROI **`+5.39%`**。
  - **Spread Open**：剝離臨場陣容前視後，`p >= 53.2%` 共 `1,819` 注，ATS `51.07%`（CLV `+0.273` 分 / `+0.76%`），馬會 `1.88` ROI `-3.98%`；`p >= 57.5%` 共 `1,070` 注，ATS `52.62%`（CLV `+0.409` 分 / `+1.15%`，美盤 `-110` `+0.45%` ROI，馬會 `1.88` `-1.08%` ROI），誠實反映單靠早盤無臨場傷停資訊打讓分不足以跨越馬會 6.8% 抽水。

---

## 三、本地執行與測試指令

```bash
# 1. 執行全套反時序洩漏、open_t6h/close_t30m 隔離、AST 靜態反賠率掃描及單元測試
pytest -v
python3 -m unittest discover -s tests -v

# 2. 增量回填或更新 ESPN NBA 賽季數據（輸出壓縮 .jsonl.gz）
python3 scripts/backfill_espn.py --seasons 2024 2025 2026 --workers 24

# 3. 重跑嚴格時序 Walk-Forward 樣本外盲測並更新報告
python3 scripts/run_walkforward.py
```
