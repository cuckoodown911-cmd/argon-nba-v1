"""Argon NBA v1.5 — Phase 2 24/7 布里斯本時區（Brisbane AEST, UTC+10）三段自動巡邏與紙上模擬核銷引擎.

核心流程（100% 純 Python 標準庫、嚴格維持 `[🧪 模擬進化驗證中・勿落真錢]` 紙上觀察）：
1. **增量同步本季最新完場賽事**：自動將過去 3 日 ESPN 新完場 NBA 賽事增量寫入 `data/historical/games_2027.jsonl.gz`，確保每日 Layer 1/2 評分與輪換數據零過期。
2. **賽後自動核銷（`FT`）**：檢查 `data/paper_ledger.jsonl` 中尚未結算之過往紙上注項，抓回 ESPN 完場比分與收盤線，計算精確 Win/Loss/Push、收盤 CLV% 及模擬馬會 `1.88` / 美盤 `-110` 損益。
3. **動態三段賽前巡邏（以每場跳球倒數計時，全系統採用 Brisbane AEST UTC+10）**：
   - `T-6h` 早盤初篩（距開賽 `240–480` 分鐘，或布里斯本朝早 `06:45–07:45 AEST` 晨間快報）：以嚴格零目標場欄位 `mode="open_t6h"` 掃描全場並鎖定初盤水位基準。
   - `T-90m` 傷停覆核（距開賽 `55–130` 分鐘）：拉取官方 ESPN `injuries`（`Out / Doubtful`），以 `mode="close_t30m"` 重算並追蹤 `T-6h -> T-90m` Steam 跳線。
   - `T-30m` 臨場正選 5 人決策（距開賽 `5–50` 分鐘）：核對 ESPN 正選 5 人與最新傷停，透過 `evaluate_hkjc_lag_ev` 比對「Pinnacle 全球尖端去水共識線 vs 馬會/零售盤口（模擬馬會 1.88）」及條件式護盾（`LINE_DRIFT_AGAINST` + `MODEL_BLIND_SPOT_CAP`），符合門檻則記入 `data/paper_ledger.jsonl` 並推送 Telegram + Muse！
4. **自動輸出四份公開文件**：
   - `docs/autopilot_latest.md`（Brisbane AEST 主看板）
   - `docs/daily_raw_packet.md`（100% 雙盲純客觀資料包給 Gemini）
   - `docs/results.md` ＋ `docs/results_chart.svg`（紙上實戰戰績與 CLV 向量圖）
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from argon_nba.espn_client import fetch_and_parse_game
from argon_nba.frozen_params import (
    FROZEN_L1_BASELINE_HALF_LIFE_DAYS,
    FROZEN_L1_HALF_LIFE_DAYS,
    FROZEN_L1_RIDGE_EFF,
    FROZEN_L1_RIDGE_PACE,
    FROZEN_L2_PLAYER_HALF_LIFE_DAYS,
    FROZEN_LAYER4_CONFIG,
    FROZEN_SIMULATOR_CALIBRATION,
)
from argon_nba.layer1_ratings import Layer1EfficiencyEngine
from argon_nba.layer2_situational import Layer2SituationalEngine
from argon_nba.layer3_simulator import Layer3GaussianSimulator, norm_cdf
from argon_nba.layer4_decision import HKJCLagDecision, evaluate_hkjc_lag_ev
from argon_nba.live_feeds import (
    NBA_ABBR_TO_ZH,
    LiveUpcomingGame,
    fetch_upcoming_nba_slate,
    live_game_to_pregame_context,
)
from argon_nba.notify import send_muse_email, send_telegram_message
from argon_nba.raw_packet import generate_daily_raw_packet
from argon_nba.results_chart import (
    compute_paper_stats,
    load_paper_ledger,
    render_results_markdown,
    render_results_svg,
)
from argon_nba.safety_gate import (
    BRISBANE_TZ,
    BRISBANE_TZ_LABEL,
    SIMULATION_BANNER,
    format_brisbane,
    format_protected_header,
)
from argon_nba.schema import (
    LINEUP_MODE_CLOSE_T30M,
    LINEUP_MODE_OPEN_T6H,
    assert_no_market_fields,
    strip_market_fields,
)
from scripts.backfill_espn import (
    backfill_events_into_season,
    list_completed_events_in_date_range,
)

DATA_DIR = REPO_ROOT / "data"
HIST_DIR = DATA_DIR / "historical"
DOCS_DIR = REPO_ROOT / "docs"
STATE_PATH = DATA_DIR / "autopilot_state.json"
LEDGER_PATH = DATA_DIR / "paper_ledger.jsonl"
HKJC_OVERRIDE_PATH = DATA_DIR / "hkjc_live_override.json"
DASHBOARD_PATH = DOCS_DIR / "autopilot_latest.md"
RAW_PACKET_PATH = DOCS_DIR / "daily_raw_packet.md"
RESULTS_MD_PATH = DOCS_DIR / "results.md"
RESULTS_SVG_PATH = DOCS_DIR / "results_chart.svg"


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_ledger(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_all_pure_history(hist_dir: Path = HIST_DIR) -> list[dict[str, Any]]:
    """載入近季（含 2026-27 本季）全部已完場賽事並強制剝離所有 `market_*` 欄位."""
    games: list[dict[str, Any]] = []
    for p in sorted(hist_dir.glob("games_*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                clean = strip_market_fields(json.loads(s))
                assert_no_market_fields(clean)
                games.append(clean)
    games.sort(key=lambda g: (str(g["game_utc"]), str(g["game_id"])))
    return games


def classify_stage(mins_to_tipoff: float) -> str:
    """根據距開賽分鐘數判定巡邏階段（無死區間隙）."""
    if mins_to_tipoff <= 5.0:
        return "TIPPING"
    if mins_to_tipoff <= 50.0:
        return "T30M"
    if mins_to_tipoff <= 150.0:
        return "T90M"
    if mins_to_tipoff <= 480.0:
        return "T6H"
    return "EARLY"


def _evaluate_game_pools_lag(
    game: LiveUpcomingGame,
    sim_pred: Any,
    stage: str,
) -> tuple[HKJCLagDecision | None, HKJCLagDecision | None]:
    """對單場之單場讓分盤（SPREAD）與大小分（TOTAL）執行 `evaluate_hkjc_lag_ev` 雙邊比較，回傳較優一邊."""
    mkt = game.market_snapshot
    cfg = FROZEN_LAYER4_CONFIG

    # 計算開盤至今 Steam（若有開盤線）
    sp_open = mkt.get("market_spread_home_open")
    sp_sharp = mkt.get("market_sharp_spread_home")
    sp_retail = mkt.get("market_retail_spread_home")
    sp_nv_h = mkt.get("market_sharp_spread_home_novig")

    best_sp: HKJCLagDecision | None = None
    if sp_sharp is not None and sp_retail is not None and sp_nv_h is not None:
        sp_s = float(sp_sharp)
        sp_r = float(sp_retail)
        steam_h = max(-6.5, min(6.5, float(sp_open) - sp_s)) if sp_open is not None else 0.0
        p_mod_h = sim_pred.prob_home_covers(sp_r).cond_win_prob

        cand_h = evaluate_hkjc_lag_ev(
            sharp_novig_prob=float(sp_nv_h),
            model_prob=p_mod_h,
            w_model=cfg.model_weight_spread,
            hkjc_line=sp_r,
            sharp_line=sp_s,
            hkjc_odds=float(mkt.get("market_hkjc_spread_home_odds", 1.88)),
            pool="SPREAD",
            side="HOME",
            sigma=sim_pred.sigma_margin,
            steam_for_side_pts=steam_h,
            steam_logit_per_pt=cfg.steam_logit_per_pt_spread,
            has_confirmed_top8_absence=bool(sim_pred.has_confirmed_top8_absence),
            min_ev_threshold=cfg.min_ev_threshold,
            drift_against_veto_pts=cfg.drift_against_veto_pts,
            cfg=cfg,
        )
        cand_a = evaluate_hkjc_lag_ev(
            sharp_novig_prob=1.0 - float(sp_nv_h),
            model_prob=1.0 - p_mod_h,
            w_model=cfg.model_weight_spread,
            hkjc_line=sp_r,
            sharp_line=sp_s,
            hkjc_odds=float(mkt.get("market_hkjc_spread_away_odds", 1.88)),
            pool="SPREAD",
            side="AWAY",
            sigma=sim_pred.sigma_margin,
            steam_for_side_pts=-steam_h,
            steam_logit_per_pt=cfg.steam_logit_per_pt_spread,
            has_confirmed_top8_absence=bool(sim_pred.has_confirmed_top8_absence),
            min_ev_threshold=cfg.min_ev_threshold,
            drift_against_veto_pts=cfg.drift_against_veto_pts,
            cfg=cfg,
        )
        best_sp = cand_h if cand_h.ev_hkjc >= cand_a.ev_hkjc else cand_a

    tot_open = mkt.get("market_total_open")
    tot_sharp = mkt.get("market_sharp_total")
    tot_retail = mkt.get("market_retail_total")
    ov_nv = mkt.get("market_sharp_over_novig")

    best_tot: HKJCLagDecision | None = None
    if tot_sharp is not None and tot_retail is not None and ov_nv is not None:
        t_s = float(tot_sharp)
        t_r = float(tot_retail)
        steam_ov = max(-8.0, min(8.0, t_s - float(tot_open))) if tot_open is not None else 0.0
        p_mod_ov = sim_pred.prob_total_over(t_r).cond_win_prob

        cand_ov = evaluate_hkjc_lag_ev(
            sharp_novig_prob=float(ov_nv),
            model_prob=p_mod_ov,
            w_model=cfg.model_weight_total,
            hkjc_line=t_r,
            sharp_line=t_s,
            hkjc_odds=float(mkt.get("market_hkjc_over_odds", 1.88)),
            pool="TOTAL",
            side="OVER",
            sigma=sim_pred.sigma_total_effective,
            steam_for_side_pts=steam_ov,
            steam_logit_per_pt=cfg.steam_logit_per_pt_total,
            has_confirmed_top8_absence=bool(sim_pred.has_confirmed_top8_absence),
            min_ev_threshold=cfg.min_ev_threshold,
            drift_against_veto_pts=cfg.drift_against_veto_pts,
            cfg=cfg,
        )
        cand_un = evaluate_hkjc_lag_ev(
            sharp_novig_prob=1.0 - float(ov_nv),
            model_prob=1.0 - p_mod_ov,
            w_model=cfg.model_weight_total,
            hkjc_line=t_r,
            sharp_line=t_s,
            hkjc_odds=float(mkt.get("market_hkjc_under_odds", 1.88)),
            pool="TOTAL",
            side="UNDER",
            sigma=sim_pred.sigma_total_effective,
            steam_for_side_pts=-steam_ov,
            steam_logit_per_pt=cfg.steam_logit_per_pt_total,
            has_confirmed_top8_absence=bool(sim_pred.has_confirmed_top8_absence),
            min_ev_threshold=cfg.min_ev_threshold,
            drift_against_veto_pts=cfg.drift_against_veto_pts,
            cfg=cfg,
        )
        best_tot = cand_ov if cand_ov.ev_hkjc >= cand_un.ev_hkjc else cand_un

    return best_sp, best_tot


def settle_pending_ledger_entries(
    rows: list[dict[str, Any]],
    now_utc: datetime,
) -> tuple[list[dict[str, Any]], int]:
    """對帳本中已超過開賽 2.5 小時仍待核銷之紙上模擬注項，拉取 ESPN 完場比分與收盤線核銷."""
    newly_settled = 0
    for r in rows:
        if r.get("status") == "SETTLED":
            continue
        tip_iso = str(r.get("game_utc", ""))
        if not tip_iso:
            continue
        try:
            tip_dt = datetime.fromisoformat(tip_iso.replace("Z", "+00:00"))
        except Exception:
            continue
        if (now_utc - tip_dt).total_seconds() < 2.5 * 3600:
            continue

        gid = str(r["game_id"])
        season_yr = int(r.get("season", now_utc.year))
        rec = fetch_and_parse_game(gid, season_yr)
        if rec is None:
            continue

        h_score = int(rec["home_score"])
        a_score = int(rec["away_score"])
        act_margin = float(h_score - a_score)
        act_total = float(h_score + a_score)

        pool = str(r["pool"])
        side = str(r["side"])
        taken_line = float(r["taken_line"])
        hkjc_odds = float(r.get("hkjc_odds", 1.88))

        if pool == "SPREAD":
            diff = act_margin + taken_line
            if abs(diff) < 1e-9:
                grade = "PUSH"
            elif side == "HOME":
                grade = "WIN" if diff > 0 else "LOSS"
            else:
                grade = "WIN" if diff < 0 else "LOSS"
            close_line = rec.get("market_spread_home_close")
            if close_line is not None:
                clv_pts = (taken_line - float(close_line)) if side == "HOME" else (float(close_line) - taken_line)
                clv_pct = (norm_cdf(clv_pts / 14.09) - 0.5) * 100.0
            else:
                clv_pts = None
                clv_pct = None
        else:
            diff = act_total - taken_line
            if abs(diff) < 1e-9:
                grade = "PUSH"
            elif side == "OVER":
                grade = "WIN" if diff > 0 else "LOSS"
            else:
                grade = "WIN" if diff < 0 else "LOSS"
            close_line = rec.get("market_total_close")
            if close_line is not None:
                clv_pts = (float(close_line) - taken_line) if side == "OVER" else (taken_line - float(close_line))
                clv_pct = (norm_cdf(clv_pts / 18.0) - 0.5) * 100.0
            else:
                clv_pts = None
                clv_pct = None

        if grade == "WIN":
            pnl_hkjc = round(hkjc_odds - 1.0, 4)
            pnl_us = round(FROZEN_LAYER4_CONFIG.us_benchmark_odds - 1.0, 4)
        elif grade == "LOSS":
            pnl_hkjc = -1.0
            pnl_us = -1.0
        else:
            pnl_hkjc = 0.0
            pnl_us = 0.0

        r["status"] = "SETTLED"
        r["result"] = grade
        r["final_home_score"] = h_score
        r["final_away_score"] = a_score
        r["pnl_hkjc_u"] = pnl_hkjc
        r["pnl_us_u"] = pnl_us
        r["closing_line_official"] = close_line
        r["clv_pts"] = round(clv_pts, 3) if clv_pts is not None else None
        r["clv_pct"] = round(clv_pct, 2) if clv_pct is not None else None
        r["settled_brisbane"] = format_brisbane(now_utc, "%Y-%m-%d %H:%M AEST")
        newly_settled += 1

    return rows, newly_settled


def _format_decision_cell(dec: HKJCLagDecision | None, home: str, away: str) -> str:
    if dec is None:
        return "無報價"
    if dec.pool == "SPREAD":
        pick_lbl = f"{home} {dec.hkjc_line:+.1f}" if dec.side == "HOME" else f"{away} {-dec.hkjc_line:+.1f}"
    else:
        pick_lbl = f"{'大' if dec.side == 'OVER' else '細'} {dec.hkjc_line:.1f}"
    badge = "🟢 模擬候選" if dec.action == "BET_SIMULATED" else f"⚪ PASS (`{dec.veto_shield}`)"
    return (
        f"{badge} **{pick_lbl}** ｜ 尖端 `{dec.sharp_line:+.1f}`"
        if dec.pool == "SPREAD"
        else f"{badge} **{pick_lbl}** ｜ 尖端 `{dec.sharp_line:.1f}`"
    ) + f" (滯後 `{dec.line_lag_pts:+.1f}`分) ｜ 後驗 `{dec.posterior_cond_prob*100:.1f}%` ｜ EV `{dec.ev_hkjc*100:+.2f}%`"


def render_autopilot_dashboard(
    evaluated_games: list[dict[str, Any]],
    feed_meta: dict[str, Any],
    ledger_rows: list[dict[str, Any]],
    now_utc: datetime,
    out_path: Path,
) -> str:
    """渲染 Brisbane AEST 主看板 `docs/autopilot_latest.md`."""
    now_str = format_brisbane(now_utc, "%Y-%m-%d %H:%M AEST")
    stats = compute_paper_stats(ledger_rows)

    lines: list[str] = [
        f"# {format_protected_header('Argon NBA v1.5 — Phase 2 實時三段巡邏主看板（Brisbane AEST）')}",
        "",
        f"> **最後巡邏時間**：`{now_str}`（時區：`{BRISBANE_TZ_LABEL}`）",
        f"> **本金保護硬閘口**：`{SIMULATION_BANNER}`（`PHASE2_LIVE_UNLOCKED = False` ｜ 純紙上記帳驗證）",
        f"> **數據源狀態**：Pinnacle 尖端即時 `{feed_meta.get('pinnacle_live_count', 0)}` 場 ｜ 未來 44h NBA 賽事 `{len(evaluated_games)}` 場 ｜ "
        f"馬會籃球狀態：`{'已接入實盤覆寫' if feed_meta.get('hkjc_basketball_status') == 'LIVE_OVERRIDE_ACTIVE' else '特區政府自 2026/04 煞停馬會籃球，現以 Pinnacle 尖端 vs DraftKings 零售 @ 模擬馬會 1.88 測算滯後價差'}`",
        f"> **紙上戰績快覽**：已核銷 `{stats['wins']}-{stats['losses']}-{stats['pushes']}`（勝率 `{stats['win_rate_pct']:.1f}%` ｜ 模擬馬會 1.88 `{stats['net_u_hkjc']:+.2f} u` ｜ ROI `{stats['roi_hkjc_pct']:+.1f}%`） ｜ 待完場 `{stats['pending_count']}` 注",
        "",
        "---",
        "",
        "## 一、未來 44 小時 NBA 全賽程監控（嚴格單場 Spread 與 Total）",
        "",
        "| 開賽 (Brisbane AEST) | 階段 | 對陣 (客 @ 主) | 純模型預測 (分差 / 總分) | 讓分盤 (SPREAD @ 1.88) | 大小分 (TOTAL @ 1.88) |",
        "| :--- | :---: | :--- | :---: | :--- | :--- |",
    ]

    if not evaluated_games:
        lines.append("| — | — | 未來 44 小時內暫無待開賽 NBA 賽程 | — | — | — |")
    else:
        for item in evaluated_games:
            g: LiveUpcomingGame = item["game"]
            sim = item["sim"]
            stage = item["stage"]
            sp_dec: HKJCLagDecision | None = item["spread_decision"]
            tot_dec: HKJCLagDecision | None = item["total_decision"]
            match_lbl = f"{g.away_team} {NBA_ABBR_TO_ZH.get(g.away_team, '')} @ {g.home_team} {NBA_ABBR_TO_ZH.get(g.home_team, '')}"
            mod_str = f"主 `{sim.mu_margin_final:+.1f}` / 總 `{sim.median_total_final:.1f}`"
            lines.append(
                f"| `{g.tipoff_brisbane_str}` | `{stage}` | {match_lbl} | {mod_str} | "
                f"{_format_decision_cell(sp_dec, g.home_team, g.away_team)} | "
                f"{_format_decision_cell(tot_dec, g.home_team, g.away_team)} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 二、快速導覽",
        "- 📋 [雙盲純客觀原始資料包（給 Gemini 獨立審核，零預測錨定）](./daily_raw_packet.md)",
        "- 📊 [Phase 2 紙上模擬戰績與 CLV 向量圖表](./results.md)",
        "- 🔬 [Phase 1.5 2,643 場嚴格時序 Walk-Forward 樣本外盲測報告](../reports/walkforward_report.md)",
        "",
    ])

    md = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return md


def build_alert_message(
    now_utc: datetime,
    evaluated_games: list[dict[str, Any]],
    new_paper_picks: list[dict[str, Any]],
    newly_settled_count: int,
    stats: dict[str, Any],
    is_morning_digest: bool,
    force_notify: bool,
) -> tuple[str, str]:
    """組裝帶 `[🧪 模擬進化驗證中・勿落真錢]` 水印之 Telegram HTML / Muse 電郵內容."""
    now_str = format_brisbane(now_utc, "%Y-%m-%d %H:%M AEST")
    tag = "晨間賽程快報" if is_morning_digest else ("即時測試快報" if force_notify else "臨場紙上訊號")
    subject = format_protected_header(f"Argon NBA {tag}（{now_str}）")

    body_lines = [
        f"<b>{SIMULATION_BANNER}</b>",
        f"🏀 <b>Argon NBA v1.5 — {tag}</b>",
        f"🕒 布里斯本時間：<code>{now_str}</code>（UTC+10 AEST）",
        f"📊 紙上戰績：<code>{stats['wins']}-{stats['losses']}-{stats['pushes']}</code>（勝率 {stats['win_rate_pct']:.1f}% ｜ 模擬馬會 1.88 <code>{stats['net_u_hkjc']:+.2f}u</code> ｜ 待完場 {stats['pending_count']} 注）",
    ]
    if newly_settled_count > 0:
        body_lines.append(f"✅ 本輪自動核銷完場紙上單：<b>{newly_settled_count}</b> 注")

    if new_paper_picks:
        body_lines.append("")
        body_lines.append("🟢 <b>本輪觸發紙上模擬候選（僅供記錄觀察，勿落真錢）：</b>")
        for p in new_paper_picks:
            body_lines.append(
                f"• [{p['stage']}] <b>{p['matchup']}</b> ({p['tipoff_brisbane']}) → "
                f"<b>{p['pool']} {p['side']}</b> @ <code>{p['taken_line']}</code> "
                f"(尖端 <code>{p['sharp_line']}</code> / 滯後 <code>{p['line_lag_pts']:+.1f}</code>分) ｜ "
                f"後驗 <code>{p['posterior_prob_pct']:.1f}%</code> ｜ 模擬 1.88 EV <code>{p['ev_hkjc_pct']:+.2f}%</code>"
            )
    else:
        body_lines.append("")
        body_lines.append(f"🔎 今日掃描未來 44h 共 <b>{len(evaluated_games)}</b> 場 NBA，暫無通過全部護盾及 EV 門檻（>= +2.0% @ 1.88）之單場候選。")

    if evaluated_games:
        body_lines.append("")
        body_lines.append("📅 <b>未來重點場次快覽（Brisbane AEST）：</b>")
        for item in evaluated_games[:6]:
            g: LiveUpcomingGame = item["game"]
            sim = item["sim"]
            sp = item["spread_decision"]
            tot = item["total_decision"]
            sp_txt = f"Spread {sp.side} EV {sp.ev_hkjc*100:+.1f}% (Lag {sp.line_lag_pts:+.1f})" if sp else "Spread N/A"
            tot_txt = f"Total {tot.side} EV {tot.ev_hkjc*100:+.1f}% (Lag {tot.line_lag_pts:+.1f})" if tot else "Total N/A"
            body_lines.append(
                f"• <code>{g.tipoff_brisbane_str}</code> [{item['stage']}] {g.away_team}@{g.home_team} "
                f"(模型主{sim.mu_margin_final:+.1f}/總{sim.median_total_final:.1f}) ｜ {sp_txt} ｜ {tot_txt}"
            )

    return subject, "\n".join(body_lines)


def run_autopilot(
    mode: str = "auto",
    force_notify: bool = False,
    dry_run_notify: bool = False,
    skip_backfill: bool = False,
) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    now_bris = now_utc.astimezone(BRISBANE_TZ)
    state = _load_json(STATE_PATH, {"last_backfill_date_brisbane": "", "last_morning_digest_date_brisbane": "", "alerted_keys": []})

    # 1. 增量補抓近 3 日新完場 NBA 賽事（每日或 settle 模式執行）
    backfill_summary: dict[str, Any] | None = None
    today_bris_str = now_bris.strftime("%Y-%m-%d")
    if (not skip_backfill) and (mode in ("auto", "settle") and state.get("last_backfill_date_brisbane") != today_bris_str or mode == "settle"):
        try:
            s_dt = now_utc.date() - timedelta(days=3)
            e_dt = now_utc.date() + timedelta(days=1)
            recent_evs = list_completed_events_in_date_range(s_dt, e_dt, workers=12)
            season_yr = now_utc.year if now_utc.month <= 8 else now_utc.year + 1
            backfill_summary = backfill_events_into_season(
                season_year=season_yr,
                events=recent_evs,
                out_dir=HIST_DIR,
                workers=16,
                incremental=True,
            )
            state["last_backfill_date_brisbane"] = today_bris_str
        except Exception as err:
            backfill_summary = {"error": str(err)}

    # 2. 自動核銷已完場紙上單
    ledger_rows = load_paper_ledger(LEDGER_PATH)
    ledger_rows, newly_settled = settle_pending_ledger_entries(ledger_rows, now_utc)

    # 3. 載入全庫純籃球歷史並建立今日即時 Layer 1 快照（嚴格 100% 零賠率）
    pure_history = load_all_pure_history(HIST_DIR)
    l1_engine = Layer1EfficiencyEngine(
        half_life_days=FROZEN_L1_HALF_LIFE_DAYS,
        baseline_half_life_days=FROZEN_L1_BASELINE_HALF_LIFE_DAYS,
        ridge_eff=FROZEN_L1_RIDGE_EFF,
        ridge_pace=FROZEN_L1_RIDGE_PACE,
    )
    l2_engine = Layer2SituationalEngine(player_half_life_days=FROZEN_L2_PLAYER_HALF_LIFE_DAYS)
    l3_sim = Layer3GaussianSimulator(FROZEN_SIMULATOR_CALIBRATION)

    current_season = now_utc.year if now_utc.month <= 8 else now_utc.year + 1
    l1_snap = l1_engine.build_snapshot(
        pure_history,
        now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        current_season,
    )

    # 4. 拉取未來 44 小時待開賽 NBA ＋ Pinnacle 尖端盤 ＋ ESPN 傷停／臨場正選
    upcoming_games, feed_meta = fetch_upcoming_nba_slate(
        now_utc=now_utc,
        horizon_hours=44.0,
        hkjc_override_path=HKJC_OVERRIDE_PATH,
    )

    # 5. 逐場依距開賽階段以嚴格隔離模式評估
    evaluated: list[dict[str, Any]] = []
    existing_ledger_keys = {
        (str(r.get("game_id")), str(r.get("pool")), str(r.get("stage")))
        for r in ledger_rows
    }
    new_paper_picks: list[dict[str, Any]] = []

    for g in upcoming_games:
        stage = classify_stage(g.minutes_to_tipoff)
        lineup_mode = LINEUP_MODE_OPEN_T6H if stage in ("EARLY", "T6H") else LINEUP_MODE_CLOSE_T30M
        ctx = live_game_to_pregame_context(g, mode=lineup_mode)

        pair_hist = [
            x for x in pure_history
            if (x["home_team"] in (g.home_team, g.away_team) or x["away_team"] in (g.home_team, g.away_team))
            and str(x["game_utc"]) < g.game_utc
        ][-130:]

        l2_adj = l2_engine.evaluate(ctx, pair_hist, mode=lineup_mode)
        sim_pred = l3_sim.simulate(ctx, l1_snap, l2_adj)
        sp_dec, tot_dec = _evaluate_game_pools_lag(g, sim_pred, stage)

        evaluated.append({
            "game": g,
            "stage": stage,
            "lineup_mode": lineup_mode,
            "sim": sim_pred,
            "l2": l2_adj,
            "spread_decision": sp_dec,
            "total_decision": tot_dec,
        })

        # 僅於 T-6h / T-90m / T-30m 正式階段記錄通過所有護盾與 EV 門檻之紙上模擬注項
        if stage in ("T6H", "T90M", "T30M"):
            for dec in (sp_dec, tot_dec):
                if dec is None or dec.action != "BET_SIMULATED":
                    continue
                lkey = (g.game_id, dec.pool, stage)
                if lkey in existing_ledger_keys:
                    continue
                existing_ledger_keys.add(lkey)
                entry = {
                    "banner": SIMULATION_BANNER,
                    "logged_brisbane": format_brisbane(now_utc, "%Y-%m-%d %H:%M AEST"),
                    "game_id": g.game_id,
                    "season": g.season,
                    "game_utc": g.game_utc,
                    "tipoff_brisbane": g.tipoff_brisbane_str,
                    "matchup": f"{g.away_team} @ {g.home_team}",
                    "stage": stage,
                    "lineup_mode": lineup_mode,
                    "pool": dec.pool,
                    "side": dec.side,
                    "taken_line": dec.hkjc_line,
                    "sharp_line": dec.sharp_line,
                    "line_lag_pts": dec.line_lag_pts,
                    "hkjc_odds": dec.hkjc_odds,
                    "posterior_prob_pct": round(dec.posterior_cond_prob * 100.0, 2),
                    "ev_hkjc_pct": round(dec.ev_hkjc * 100.0, 2),
                    "retail_source": g.market_snapshot.get("market_retail_source"),
                    "status": "PENDING",
                }
                ledger_rows.append(entry)
                new_paper_picks.append(entry)

    # 6. 落盤帳本、雙盲資料包、主看板及 SVG 戰績圖表
    _write_ledger(LEDGER_PATH, ledger_rows)
    generate_daily_raw_packet(
        upcoming_games=upcoming_games,
        l1_snap=l1_snap,
        l2_engine=l2_engine,
        pure_history=pure_history,
        feed_meta=feed_meta,
        now_utc=now_utc,
        out_path=RAW_PACKET_PATH,
    )
    render_autopilot_dashboard(
        evaluated_games=evaluated,
        feed_meta=feed_meta,
        ledger_rows=ledger_rows,
        now_utc=now_utc,
        out_path=DASHBOARD_PATH,
    )
    render_results_svg(ledger_rows, now_utc, RESULTS_SVG_PATH)
    render_results_markdown(ledger_rows, now_utc, RESULTS_MD_PATH)

    # 7. 布里斯本朝早 07:00–07:45 AEST 晨間總覽 或 新紙上訊號 / 強制測試 -> 推送 Telegram + Muse
    is_morning_window = (now_bris.hour == 7 and 0 <= now_bris.minute <= 45)
    should_morning_digest = (
        is_morning_window
        and state.get("last_morning_digest_date_brisbane") != today_bris_str
        and len(upcoming_games) > 0
    )
    should_notify = force_notify or should_morning_digest or bool(new_paper_picks) or (newly_settled > 0)

    stats = compute_paper_stats(ledger_rows)
    tg_res: dict[str, Any] = {"sent": False, "reason": "no_trigger"}
    muse_res: dict[str, Any] = {"sent": False, "reason": "no_trigger"}

    if should_notify:
        subject, html_body = build_alert_message(
            now_utc=now_utc,
            evaluated_games=evaluated,
            new_paper_picks=new_paper_picks,
            newly_settled_count=newly_settled,
            stats=stats,
            is_morning_digest=should_morning_digest,
            force_notify=force_notify,
        )
        tg_res = send_telegram_message(html_body, dry_run=dry_run_notify)
        muse_res = send_muse_email(subject, html_body, dry_run=dry_run_notify)
        if should_morning_digest:
            state["last_morning_digest_date_brisbane"] = today_bris_str

    state["last_run_brisbane"] = format_brisbane(now_utc, "%Y-%m-%d %H:%M AEST")
    state["last_run_upcoming_count"] = len(upcoming_games)
    state["last_run_pinnacle_count"] = feed_meta.get("pinnacle_live_count", 0)
    _save_json(STATE_PATH, state)

    summary = {
        "banner": SIMULATION_BANNER,
        "time_brisbane": format_brisbane(now_utc, "%Y-%m-%d %H:%M AEST"),
        "upcoming_games": len(upcoming_games),
        "pinnacle_live": feed_meta.get("pinnacle_live_count", 0),
        "new_paper_picks": len(new_paper_picks),
        "newly_settled": newly_settled,
        "telegram": tg_res,
        "muse": muse_res,
        "backfill": backfill_summary,
    }
    print(format_protected_header(json.dumps(summary, ensure_ascii=False)), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Argon NBA v1.5 — Phase 2 Brisbane AEST 24/7 紙上巡邏")
    parser.add_argument("--mode", choices=("auto", "scan", "settle"), default="auto")
    parser.add_argument("--force-notify", action="store_true")
    parser.add_argument("--dry-run-notify", action="store_true")
    parser.add_argument("--skip-backfill", action="store_true")
    args = parser.parse_args()

    run_autopilot(
        mode=args.mode,
        force_notify=args.force_notify,
        dry_run_notify=args.dry_run_notify,
        skip_backfill=args.skip_backfill,
    )


if __name__ == "__main__":
    main()
