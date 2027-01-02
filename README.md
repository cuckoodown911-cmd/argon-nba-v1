# [🧪 模擬進化驗證中・勿落真錢] Argon NBA v1.5 — 四層隔離量化籃球與布里斯本時區紙上巡邏系統

[![布里斯本即時主看板](https://img.shields.io/badge/Live_Dashboard-Brisbane_AEST-2563eb?style=for-the-badge)](./docs/autopilot_latest.md)
[![TEST 一鍵即掃＋推送 Telegram & Muse](https://img.shields.io/badge/TEST_NBA-Run_Scan_%2B_Push_Telegram_%26_Muse-16a34a?style=for-the-badge)](https://github.com/cuckoodown911-cmd/argon-nba-v1/issues/new?title=%5BTEST%5D+%E7%AB%8B%E5%8D%B3%E6%B8%AC%E8%A9%A6+Argon+NBA+v1.5+%E6%8E%83%E6%8F%8F%E4%B8%A6%E7%99%BC%E9%80%81+Telegram+%E5%90%8C+Muse&body=%E7%9B%B4%E6%8E%A5%E6%92%B3%E4%B8%8B%E9%9D%A2%E7%B6%A0%E8%89%B2%E3%80%8CCreate%E3%80%8D%E6%88%96%E3%80%8CSubmit+new+issue%E3%80%8D%E5%8D%B3%E5%8F%AF%EF%BC%88%E4%B8%8D%E5%BF%85%E6%94%B9%E4%BB%BB%E4%BD%95%E5%AD%97%EF%BC%89%E3%80%82%E9%9B%B2%E7%AB%AF%E6%9C%83%E6%96%BC+15+%E7%A7%92%E5%85%A7%E9%87%8D%E8%B7%91+Brisbane+AEST+%E6%8E%83%E6%8F%8F%E3%80%81%E7%99%BC%E9%80%81%E6%B8%AC%E8%A9%A6%E5%BF%AB%E5%A0%B1%E5%8E%BB+Telegram+%E5%90%8C+Muse%EF%BC%8C%E5%AE%8C%E6%88%90%E5%BE%8C%E6%9C%83%E8%87%AA%E5%8B%95%E5%9B%9E%E8%A6%86%E4%B8%A6%E9%97%9C%E9%96%89%E6%AD%A4%E6%B8%AC%E8%A9%A6%E5%96%AE%E3%80%82)
[![雙盲原始資料包](https://img.shields.io/badge/Blind_Raw_Packet-For_Gemini-4f46e5?style=for-the-badge)](./docs/daily_raw_packet.md)
[![紙上戰績與 CLV 圖表](https://img.shields.io/badge/Paper_Results_%26_CLV-SVG_Chart-0284c7?style=for-the-badge)](./docs/results.md)
[![2643場盲測審計報告](https://img.shields.io/badge/Walk--Forward_Audit-2643_Games-9333ea?style=for-the-badge)](./reports/walkforward_report.md)

> **本金保護硬閘口狀態：`[🧪 模擬進化驗證中・勿落真錢]`（`PHASE2_LIVE_UNLOCKED = False`）**
> 系統已啟動 **Phase 2 紙上模擬雙盲巡邏（澳洲布里斯本時區 `Australia/Brisbane`, AEST = UTC+10，全年無夏令時間）**。所有主看板、帳本、Telegram 與 Muse 推送均強制冠上 `[🧪 模擬進化驗證中・勿落真錢]` 水印，嚴禁真錢落注直至紙上實盤累積足夠樣本並經人工審批解鎖。

---

## 一、Phase 2 24/7 布里斯本時區自動巡邏架構

- **100% 純 Python 標準庫**：零第三方付費或外部套件依賴，直接於 GitHub Actions 免費 24/7 自動運行（每 15 分鐘離峰巡邏：`7,22,37,52 * * * *`）。
- **布里斯本時區（`Australia/Brisbane`, AEST = UTC+10）四階段動態觸發**：
  1. **朝早晨間總覽（`07:00–07:45 AEST`）＋ `T-6h` 早盤初篩（開賽前 4–8 小時）**：使用嚴格零目標場欄位 `mode="open_t6h"` 掃描未來 44 小時 NBA 賽程並鎖定初盤。
  2. **`T-90m` 官方傷停覆核（開賽前 55–130 分鐘）**：即時拉取 ESPN 官方傷停名單（`Out / Doubtful / Day-To-Day`），以 `mode="close_t30m"` 重算並追蹤 Steam。
  3. **`T-30m` 臨場正選 5 人決策（開賽前 5–50 分鐘）**：核對 ESPN 臨場正選 5 人與最新傷停，透過 [`evaluate_hkjc_lag_ev`](argon_nba/layer4_decision.py) 實測 **Pinnacle 全球尖端去水共識線 vs 馬會/零售盤口（模擬馬會 1.88）** 之真實線位滯後 EV，配合 `LINE_DRIFT_AGAINST` 及條件式 `MODEL_BLIND_SPOT_CAP` 護盾，通過門檻即記入 `data/paper_ledger.jsonl` 並推送 Telegram ＋ Muse。
  4. **`FT` 賽後自動核銷與增量更新**：每日自動將最新完場 2026-27 NBA 賽事增量寫入 `data/historical/games_2027.jsonl.gz`，核銷紙上單比分、CLV% 與模擬馬會 `1.88` 盈虧，更新 [`docs/results.md`](docs/results.md) 與 [`docs/results_chart.svg`](docs/results_chart.svg)。
- **馬會籃球盤口狀態說明**：特區政府自 2026 年 4 月暫停馬會籃球博彩推出（`bet.hkjc.com` 尚未開售籃球盤口）。系統現以 **Pinnacle 全球尖端 Guest API** 作尖端基準，對比 **DraftKings 零售線 @ 模擬馬會 `1.88`** 測算滯後價差；並已於 [`argon_nba/live_feeds.py`](argon_nba/live_feeds.py) 預置 `data/hkjc_live_override.json` 即插即用介面，日後馬會復推籃球開盤即可無縫切換。

---

## 二、GitHub Secrets 設定（Telegram & Muse 推送）

於倉庫 **Settings → Secrets and variables → Actions** 設定與 `argon-football-v2` 相同之 5 個 Secrets（若未設定則自動安全跳過推送，不影響看板與雙盲資料包更新）：
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`
- `SMTP_USER`
- `SMTP_APP_PASSWORD`
- `MUSE_EMAIL_TO`

---

## 三、Phase 1.5 樣本外盲測核心硬數字摘要（`N = 2,642` 場未見 OOS 賽事）

完整數據與分桶細節見 [`reports/walkforward_report.md`](reports/walkforward_report.md)。

| 審計指標（`2024-25`＋`2025-26` 未見賽事） | Phase 1.0 | Phase 1.5 `open_t6h`（零目標場欄位） | Phase 1.5 `close_t30m`（正選+Top8缺陣） | 尖端收盤線／目標 |
| :--- | :---: | :---: | :---: | :---: |
| **純模型 Margin MAE / RMSE** | 11.403 / 14.581 | **11.224 / 14.341** | **11.112 / 14.226** | `10.809 / 13.892` |
| **純模型 Total MAE / RMSE** | 15.004 / 18.843 | **14.681 / 18.404** | **14.663 / 18.370** | `14.307 / 17.934` |
| **純模型 Win LogLoss** | 0.6125 | **0.5989** | **0.5940** | `0.5808` |
| **純模型主勝率 Win ECE** | 6.56% | **1.36%** | **1.61%** | 目標 **`<= 2.50%`** |
| **純模型 >65% 熱門勝率偏差** | +7.27% | **+0.05%** | **+0.47%** | 目標 **`±2.50%` 內** |
| **OOS `actual_margin ~ pred_margin` 斜率** | ~1.486 | **1.058** | **1.074** | 理想無偏 **`~1.000`** |
| **OOS 季後賽+附加賽 Total MAE (`N=181`)** | — | **13.59** | **13.59** | **優於收盤線 `14.03`** |

---

## 四、本地指令

```bash
# 1. 執行全套反洩漏、四層數學及 Phase 2 單元測試
pytest -v

# 2. 手動執行一次 Brisbane AEST 即時紙上巡邏（乾跑不發通知）
python3 -m argon_nba.autopilot --mode auto --force-notify --dry-run-notify

# 3. 重跑三季 2,643 場嚴格時序 Walk-Forward 樣本外盲測
python3 scripts/run_walkforward.py
```
