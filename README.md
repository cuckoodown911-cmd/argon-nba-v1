# [🧪 模擬進化驗證中・勿落真錢] Argon NBA v1.0 — 四層隔離量化籃球預測系統

> **本金保護硬閘口狀態：`[🧪 模擬進化驗證中・勿落真錢]`（`PHASE2_LIVE_UNLOCKED = False`）**
> 本系統目前處於 **Phase 1 歷史回填與嚴格時序 Walk-Forward 樣本外盲測驗貨階段**。未經人工審閱拍板前，所有實盤推送與自動巡邏下單接口均由 [`argon_nba/safety_gate.py`](argon_nba/safety_gate.py) 硬性封鎖。

---

## 一、系統設計原則

- **100% 純 Python 標準庫**：零第三方付費或外部套件依賴（無需 `pip install`），可直接於 GitHub Actions 免費環境 24/7 增量更新與測試。
- **嚴格四層隔離（絕不洩漏未來或莊家賠率）**：
  - **Layer 1（[`argon_nba/layer1_ratings.py`](argon_nba/layer1_ratings.py)）**：純籃球每 100 回合（Per 100 Possessions）對手修正進攻效率 `ORtg`、防守效率 `DRtg`、48 分鐘標準化節奏 `Pace`（指數時間衰減半衰期 40 日 ＋ 跨季收縮 ＋ Ridge/L2 正則化），配合 **Four Factors 籃球版 xG**（拆出進攻端 45% 與防守端 65% 三分短期運氣波動）。
  - **Layer 2（[`argon_nba/layer2_situational.py`](argon_nba/layer2_situational.py)）**：賽程疲勞矩陣（區分主客背靠背 `Home/Away B2B`、`3-in-4`、`4-in-6`、連續作客及丹佛／猶他高原主場加成）＋ **球員層輪換缺陣影響（Player Impact）**（由 `< game_date` 歷史 Boxscore 計算經驗貝葉斯收縮之每 36 分鐘攻守貢獻，對比近期基準陣容避免重複扣分；同時支援賽前傷停 `Out / Doubtful` 及臨場 T-30m 正選 5 人重算）。
  - **Layer 3（[`argon_nba/layer3_simulator.py`](argon_nba/layer3_simulator.py)）**：**雙變量常態分佈模擬器 ＋ 加時（OT）尾部混合修正**（嚴禁足球泊松模型）。於 `2023-24` 驗證集校準 `σ_margin`、`σ_total` 與相關係數，並為接近賽事（`|μ_margin_reg| <= 3.5`）顯式啟動末節戰術犯規／三分追平加時率加成與多節 OT 右偏總分混合分佈。
  - **Layer 4（[`argon_nba/layer4_decision.py`](argon_nba/layer4_decision.py)）**：全系統唯一允許讀取 `market_*` 欄位之決策層。執行 **兩階段貝葉斯後驗融合**（純籃球模型似然 ＋ 全球尖端盤去水先驗 ＋ 開盤至收盤 Steam 資金流向），嚴格只評估 **單場讓分盤（Spread）** 與 **單場大小分（Total）**（模擬香港馬會 ~6.8% 抽水級別 `1.88 / 1.88`，盈虧平衡線 `53.19%`；硬性禁止串關與高抽水獨贏），內置 `LINE_DRIFT_AGAINST` 逆風護盾與 `EV_CAP_WINNERS_CURSE` 上限帽。

---

## 二、Phase 1 樣本外盲測核心硬數字摘要（`N = 2,643` 場未見 NBA 賽事）

完整數據與分桶細節請參閱 [`reports/walkforward_report.md`](reports/walkforward_report.md)。

- **嚴格時序切分**：回填最近 3 個完整 NBA 賽季共 **`3,962` 場**正式賽事（`data/historical/games_2024..2026.jsonl.gz`）。以 `2023-24`（1,319 場）作暖身與參數校準並完全凍結；於 **`2024-25` ＋ `2025-26` 共 `2,643` 場未見賽事** 執行嚴格美東日曆日邊界（`< game_date_et` 且 `< game_utc`）Walk-Forward 盲測。

| 評估對象（2,642 場具完整盤口之未見賽事） | Margin MAE | Margin RMSE | Total MAE | Total RMSE | Win LogLoss | Win Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **純籃球模型（Layer 1–3，100% 零賠率）** | 11.403 | 14.581 | 15.004 | 18.843 | 0.6125 | 0.2116 |
| **全球尖端收盤線（Closing Market Prior）** | 10.809 | 13.892 | 14.307 | 17.934 | 0.5807 | 0.1990 |
| **兩階段貝葉斯融合後驗（Layer 4 Posterior）** | **10.800** | **13.883** | 14.311 | 17.943 | **0.5803** | **0.1988** |

- **早盤純籃球模型真實收盤價值（Open-to-Close CLV，100% 零收盤資訊洩漏）**：
  - 純模型對開盤讓分線（信心門檻 `>= 57.5%`，共 `1,326` 注）：ATS 命中率 **`53.32%`**（越過馬會 `53.19%` 盈虧線），平均收盤 CLV **`+0.303` 分（`+0.84%`）**，模擬馬會 `1.88` 平注 ROI **`+0.24%`**（美盤 `-110` ROI **`+1.79%`**）。
  - 純模型對開盤大小分線（信心門檻 `>= 56.0%`，共 `1,437` 注）：成功捕捉 **`+0.815` 分（`+1.63%`）正向收盤 CLV**，惟實際 ATS 命中率為 **`52.40%`**（於美盤 `-110` 剛好打平 `+0.04%` ROI，但在馬會 `1.88` 抽水下為 **`-1.49%` ROI**）。
- **直撼尖端收盤線 ＋ 順勢 Steam 共振（`steam >= +0.5`）**：
  - 由於後驗模型已嚴格向尖端市場收縮（Spread ECE `1.10%`、Total ECE `1.45%`，無頂部過熱高估），於收盤線仍具正 EV（`>= +0.0%` @ `1.88`）且與 Steam 共振之精選注項極少：Spread 共 `37` 注（`23-14-0`，ATS `62.16%`，馬會 ROI `+16.86%`）、Total 共 `63` 注（`39-24-0`，ATS `61.90%`，馬會 ROI `+16.38%`）；但提高至 `EV >= +2.0%` 後注數跌至個位數且回落虧損，反映在無滯後價差下直撼收盤線並無大樣本穩賺空間，實戰必須依賴捕捉馬會相對全球尖端盤之滯後價差。

---

## 三、本地執行與測試指令

```bash
# 1. 執行反時序洩漏、AST 靜態反賠率掃描及四層數學單元測試
python3 -m unittest discover -s tests -v

# 2. 增量回填或更新 ESPN NBA 賽季數據（輸出壓縮 .jsonl.gz）
python3 scripts/backfill_espn.py --seasons 2024 2025 2026 --workers 24

# 3. 重跑嚴格時序 Walk-Forward 樣本外盲測並更新報告
python3 scripts/run_walkforward.py
```
