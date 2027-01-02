"""Argon NBA v1.5 — 雙盲純客觀 NBA 原始資料包生成器（`docs/daily_raw_packet.md`）.

嚴格雙盲紀律（Double-Blind Whole Picture，供 Gemini 獨立交叉審核）：
- **100% 隱藏** Argon 模型預測分差、預測總分、勝率、EV、護盾裁決或推介方向（零錨定偏見）。
- 全部時間統一以 **澳洲布里斯本時間（Brisbane AEST, UTC+10）** 顯示。
- 為每場未來 44 小時內 NBA 賽事列出 5 組純客觀事實數據：
  1. 市場即時盤口事實：Pinnacle 尖端讓分／大小去水線 vs 零售／馬會（DraftKings 或馬會即時盤）及開盤至今跳線幅度
  2. 球隊對手修正效率與 Four Factors 運氣背離（純歷史事實：`ORtg`、`DRtg`、`NetRtg`、`Pace`、`eFG%` vs `x-eFG%`、三分運氣分差、`TOV%`、`ORB%`、`FTr`）
  3. 近 5 場實戰賽果與淨勝分
  4. 賽程體能與高原事實（休戰天數、主客 `B2B`、`3-in-4`、`4-in-6`、連續作客及 Denver/Utah 高原場館）
  5. ESPN 官方傷停名單（`Out / Doubtful / Day-To-Day`）、Top-8 歷史核心輪換場均分鐘與臨場 T-30m 已公佈正選 5 人
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from argon_nba.layer1_ratings import Layer1Snapshot
from argon_nba.layer2_situational import Layer2SituationalEngine
from argon_nba.live_feeds import NBA_ABBR_TO_ZH, LiveUpcomingGame
from argon_nba.safety_gate import BRISBANE_TZ_LABEL, SIMULATION_BANNER, format_brisbane, format_protected_header
from argon_nba.schema import ALTITUDE_HOME_TEAMS


def _team_label(abbr: str) -> str:
    zh = NBA_ABBR_TO_ZH.get(abbr, "")
    return f"{abbr} {zh}".strip()


def _recent_5_games_str(team: str, pure_history: list[dict[str, Any]]) -> str:
    tgames = [g for g in pure_history if g["home_team"] == team or g["away_team"] == team]
    last5 = tgames[-5:]
    if not last5:
        return "暫無紀錄"
    parts: list[str] = []
    for g in last5:
        is_h = g["home_team"] == team
        opp = g["away_team"] if is_h else g["home_team"]
        my_s = int(g["home_score"]) if is_h else int(g["away_score"])
        op_s = int(g["away_score"]) if is_h else int(g["home_score"])
        wl = "W" if my_s > op_s else "L"
        loc = "vs" if is_h else "@"
        parts.append(f"{wl} {loc}{opp} {my_s}-{op_s}")
    return " ｜ ".join(parts)


def _fatigue_tags(fat: Any) -> str:
    tags: list[str] = [f"休 {fat.days_rest} 日"]
    if fat.is_away_b2b:
        tags.append("作客 B2B")
    elif fat.is_home_b2b:
        tags.append("主場 B2B")
    if fat.is_3_in_4:
        tags.append("3-in-4")
    if fat.is_4_in_6:
        tags.append("4-in-6")
    if fat.road_streak >= 3:
        tags.append(f"客場連打第 {fat.road_streak} 戰")
    return " / ".join(tags)


def _format_injuries(injs: tuple[dict[str, str], ...]) -> str:
    if not injs:
        return "無官方傷停報告"
    items = []
    for x in injs[:8]:
        st = x.get("status", "")
        nm = x.get("name", "")
        items.append(f"{nm} ({st})")
    return "、".join(items)


def _fmt_line(val: Any, signed: bool = True) -> str:
    if val is None:
        return "N/A"
    v = float(val)
    return f"{v:+.1f}" if signed else f"{v:.1f}"


def generate_daily_raw_packet(
    upcoming_games: list[LiveUpcomingGame],
    l1_snap: Layer1Snapshot,
    l2_engine: Layer2SituationalEngine,
    pure_history: list[dict[str, Any]],
    feed_meta: dict[str, Any],
    now_utc: datetime,
    out_path: Path,
) -> str:
    """生成純客觀、零模型預測錨定之 `docs/daily_raw_packet.md` 供 Gemini 雙盲分析."""
    now_brisbane_str = format_brisbane(now_utc, "%Y-%m-%d %H:%M AEST")
    lines: list[str] = []
    lines.append(f"# {format_protected_header('Argon NBA 雙盲純客觀原始資料包（Daily Raw Packet）')}")
    lines.append("")
    lines.append(f"> **更新時間**：`{now_brisbane_str}`（時區：`{BRISBANE_TZ_LABEL}`）")
    lines.append("> **嚴格雙盲設計**：本檔案 **100% 隱藏** Argon 模型預測分差、預測總分、過盤勝率、EV 及買入／棄注結論，僅提供純客觀賽果、對手修正效率、Four Factors 運氣背離、賽程疲勞、傷停名單及市場盤口事實，供 Gemini 獨立評估避免錨定偏差。")
    lines.append(
        f"> **即時盤口狀態**：Pinnacle 尖端報價 `{feed_meta.get('pinnacle_live_count', 0)}` 場 ｜ "
        f"未來 44h 待開賽 NBA `{len(upcoming_games)}` 場 ｜ 聯盟近 11 日節奏基準 `{l1_snap.league_pace:.1f}` / 每百回合得分基準 `{l1_snap.league_ortg:.1f}`"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    if not upcoming_games:
        lines.append("未來 44 小時內暫無待開賽 NBA 正式賽程。")
        md = "\n".join(lines) + "\n"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        return md

    for idx, g in enumerate(upcoming_games, start=1):
        h_abbr = g.home_team
        a_abbr = g.away_team
        mkt = g.market_snapshot

        h_r = l1_snap.get_team(h_abbr)
        a_r = l1_snap.get_team(a_abbr)
        h_ff = h_r.four_factors
        a_ff = a_r.four_factors

        h_hist = [x for x in pure_history if (x["home_team"] == h_abbr or x["away_team"] == h_abbr) and x["game_utc"] < g.game_utc][-62:]
        a_hist = [x for x in pure_history if (x["home_team"] == a_abbr or x["away_team"] == a_abbr) and x["game_utc"] < g.game_utc][-62:]

        h_fat = l2_engine.compute_team_fatigue(h_abbr, True, g.game_date_et, h_hist)
        a_fat = l2_engine.compute_team_fatigue(a_abbr, False, g.game_date_et, a_hist)

        _, h_top8, _, _ = l2_engine._build_team_player_profiles(h_abbr, h_hist, g.game_utc)
        _, a_top8, _, _ = l2_engine._build_team_player_profiles(a_abbr, a_hist, g.game_utc)

        alt_note = ""
        if (not g.neutral_site) and (h_abbr in ALTITUDE_HOME_TEAMS):
            alt_note = f" ｜ 高原主場（{g.venue_city}）"

        countdown = (
            f"距開賽 {int(g.minutes_to_tipoff // 60)}h {int(g.minutes_to_tipoff % 60)}m"
            if g.minutes_to_tipoff >= 0
            else "即將跳球"
        )
        lines.append(
            f"## {idx}. {_team_label(a_abbr)} @ {_team_label(h_abbr)} ｜ `{g.tipoff_brisbane_str}`（{countdown}{alt_note}）"
        )
        lines.append("")

        # 1. 盤口事實
        sp_open = mkt.get("market_spread_home_open")
        sp_sharp = mkt.get("market_sharp_spread_home")
        sp_retail = mkt.get("market_retail_spread_home")
        tot_open = mkt.get("market_total_open")
        tot_sharp = mkt.get("market_sharp_total")
        tot_retail = mkt.get("market_retail_total")
        sp_nv = mkt.get("market_sharp_spread_home_novig")
        ov_nv = mkt.get("market_sharp_over_novig")

        lines.append("### (1) 市場盤口與跳線事實")
        lines.append(
            f"- **讓分線（主隊 {h_abbr}）**：開盤 `{_fmt_line(sp_open)}` → 尖端 `{mkt.get('market_sharp_provider')}` 現盤 **`{_fmt_line(sp_sharp)}`**"
            f"（主隊去水隱含 `{sp_nv * 100:.1f}%`） vs 零售/馬會 `{mkt.get('market_retail_source')}` **`{_fmt_line(sp_retail)}`**"
            if sp_nv is not None
            else f"- **讓分線（主隊 {h_abbr}）**：開盤 `{_fmt_line(sp_open)}` → 現盤 `{_fmt_line(sp_sharp)}` vs 零售 `{_fmt_line(sp_retail)}`"
        )
        lines.append(
            f"- **大小分總分線**：開盤 `{_fmt_line(tot_open, False)}` → 尖端 `{mkt.get('market_sharp_provider')}` 現盤 **`{_fmt_line(tot_sharp, False)}`**"
            f"（大盤去水隱含 `{ov_nv * 100:.1f}%`） vs 零售/馬會 `{mkt.get('market_retail_source')}` **`{_fmt_line(tot_retail, False)}`**"
            if ov_nv is not None
            else f"- **大小分總分線**：開盤 `{_fmt_line(tot_open, False)}` → 現盤 `{_fmt_line(tot_sharp, False)}` vs 零售 `{_fmt_line(tot_retail, False)}`"
        )
        lines.append("")

        # 2. 對手修正效率與 Four Factors 運氣背離（純歷史事實）
        lines.append("### (2) 對手修正效率與 Four Factors 歷史指標（半衰期 40 日，100% 零賠率）")
        lines.append("")
        lines.append("| 球隊 | 修正 ORtg | 修正 DRtg | 淨效率 NetRtg | 48m 節奏 Pace | 實際 eFG% / 回歸 x-eFG% | 近期三分運氣/百回合 | TOV% | ORB% | FTr |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for role, abbr, r, ff in (("客隊", a_abbr, a_r, a_ff), ("主隊", h_abbr, h_r, h_ff)):
            lines.append(
                f"| {role} {abbr} | {r.ortg_adj:.1f} | {r.drtg_adj:.1f} | {r.net_rtg_adj:+.1f} | {r.pace_adj:.1f} | "
                f"{ff.efg_pct*100:.1f}% / {ff.x_efg_pct*100:.1f}% | {ff.three_pt_luck_per100:+.2f} | "
                f"{ff.tov_pct*100:.1f}% | {ff.orb_pct*100:.1f}% | {ff.ftr*100:.1f}% |"
            )
        lines.append("")

        # 3. 近期實戰與賽程疲勞
        lines.append("### (3) 近期賽果與賽程體能事實")
        lines.append(f"- **客隊 {a_abbr}**：{_fatigue_tags(a_fat)} ｜ 近 5 戰：{_recent_5_games_str(a_abbr, a_hist)}")
        lines.append(f"- **主隊 {h_abbr}**：{_fatigue_tags(h_fat)} ｜ 近 5 戰：{_recent_5_games_str(h_abbr, h_hist)}")
        lines.append("")

        # 4. 傷停名單與 Top-8 核心輪換
        lines.append("### (4) 官方傷停報告與 Top-8 輪換狀態")
        lines.append(f"- **客隊 {a_abbr} 傷停**：{_format_injuries(g.away_injuries)}")
        lines.append(f"- **主隊 {h_abbr} 傷停**：{_format_injuries(g.home_injuries)}")
        if a_top8:
            lines.append(
                f"- **客隊 {a_abbr} Top-8 常規輪換**："
                + "、".join(f"{p.name}({p.avg_minutes_when_active:.0f}m)" for p in a_top8[:8])
            )
        if h_top8:
            lines.append(
                f"- **主隊 {h_abbr} Top-8 常規輪換**："
                + "、".join(f"{p.name}({p.avg_minutes_when_active:.0f}m)" for p in h_top8[:8])
            )
        lines.append(
            f"- **T-30m 官方正選 5 人狀態**：{'已公佈（雙方正選齊備）' if g.starters_confirmed else '尚未公佈（待賽前約 30 分鐘確認）'}"
        )
        lines.append("")
        lines.append("---")
        lines.append("")

    md = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    return md
