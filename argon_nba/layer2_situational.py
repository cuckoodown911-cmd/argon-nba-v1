"""Layer 2：NBA 核心勝負手 — 賽程疲勞矩陣 ＋ 球員層輪換缺陣影響引擎.

嚴格規範：
- 100% 零莊家資訊、100% 嚴格時序 `< target_game_utc`。
- 賽程疲勞矩陣：區分主場背靠背（Home B2B）vs 作客背靠背（Away B2B）、4 日 3 賽（3-in-4）、
  6 日 4 賽（4-in-6）、休戰優勢差、以及高原主場（Denver 5280ft / Utah 4226ft，對疲勞客軍具加成壓制）。
- 球員層影響力（Player Impact）：
  僅由 `< target_game_utc` 歷史 Boxscore 推導每名球員之輪換預期分鐘與每 36 分鐘攻守貢獻（含經驗貝葉斯收縮），
  並計算球隊近期歷史出陣基準值（Baseline Lineup Value，避免與 Layer 1 長期傷停重複扣分），
  對比今場實際可出戰／缺陣名單（同時支援賽前傷停 `Out / Doubtful` 模式與臨場 T-30m 正選 5 人重算模式）。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import math
from typing import Any

from argon_nba.schema import (
    ALTITUDE_HOME_TEAMS,
    PregameContext,
    PregameLineupInfo,
    assert_no_market_fields,
)


@dataclass(frozen=True)
class TeamFatigueProfile:
    """單支球隊賽前賽程與高原體能狀態."""

    days_rest: int            # 0 = 背靠背 B2B, 1 = 休 1 日, 2 = 休 2 日, >=3 = 充裕休息
    is_b2b: bool
    is_away_b2b: bool
    is_home_b2b: bool
    is_3_in_4: bool           # 連同今場在內 4 個美東日曆日內第 3 戰
    is_4_in_6: bool           # 連同今場在內 6 個美東日曆日內第 4 戰
    road_streak: int          # 連續作客場數
    margin_impact: float      # 該隊自身因疲勞／充裕休息對淨勝分之修正（負值代表戰力折損）
    pace_impact: float        # 對比賽節奏之修正


@dataclass(frozen=True)
class PlayerImpactProfile:
    """單名球員於 `< target_game_utc` 累積之輪換權重與攻守影響力."""

    player_id: str
    name: str
    team: str
    decayed_minutes: float
    avg_minutes_when_active: float
    starter_prob: float
    off_impact_per36: float   # 相對聯盟替補基準之進攻貢獻（分 / 36 分鐘）
    def_impact_per36: float   # 相對聯盟替補基準之防守貢獻（分 / 36 分鐘，正值代表壓低失分）
    net_impact_per36: float   # off_impact_per36 + def_impact_per36


@dataclass(frozen=True)
class TeamLineupAdjustment:
    """球隊今場出陣陣容相對近期 Layer 1 歷史基準之戰力增減."""

    baseline_net_value: float
    tonight_net_value: float
    delta_margin: float       # 正值代表今場陣容較近期完整（如球星復出），負值代表核心缺陣
    delta_total: float        # 進攻核心缺陣壓低總分、防守中樞缺陣推高失分
    missing_key_players: tuple[str, ...]
    mode_used: str            # "T30M_CONFIRMED_LINEUP" 或 "PREGAME_INJURY_REPORT"


@dataclass(frozen=True)
class Layer2Adjustment:
    """Layer 2 對主客預期分差、預期總分與節奏之完整修正結果."""

    home_fatigue: TeamFatigueProfile
    away_fatigue: TeamFatigueProfile
    altitude_home_bonus: float
    home_lineup_adj: TeamLineupAdjustment
    away_lineup_adj: TeamLineupAdjustment
    net_margin_delta_home: float   # 對 μ_margin (Home - Away) 之總修正
    net_total_delta: float         # 對 μ_total (Home + Away) 之總修正
    net_pace_delta: float          # 對 48 分鐘節奏之修正


def _parse_iso_date(date_str: str) -> date:
    return date.fromisoformat(date_str.strip()[:10])


def _parse_utc_days(iso_utc: str) -> float:
    s = iso_utc.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s).timestamp() / 86400.0


def _player_single_game_box_rates(
    p: dict[str, Any],
    team_margin: float,
    game_minutes: float,
) -> tuple[float, float]:
    """由單場球員 Boxscore 推導每 36 分鐘進攻與防守效率代理指標（中心化於聯盟平均約 0.0）."""
    mins = float(p.get("minutes", 0.0) or 0.0)
    if mins < 1.0:
        return 0.0, 0.0

    pts = float(p.get("pts", 0))
    fga = float(p.get("fga", 0))
    fgm = float(p.get("fgm", 0))
    tpm = float(p.get("tpm", 0))
    fta = float(p.get("fta", 0))
    ftm = float(p.get("ftm", 0))
    oreb = float(p.get("oreb", 0))
    dreb = float(p.get("dreb", 0))
    ast = float(p.get("ast", 0))
    stl = float(p.get("stl", 0))
    blk = float(p.get("blk", 0))
    tov = float(p.get("tov", 0))
    pf = float(p.get("pf", 0))
    pm = float(p.get("plus_minus", 0))

    scale36 = 36.0 / mins

    # 進攻產出效率：真實命中增益 + 組織助攻 + 二次進攻籃板 - 失誤消耗
    # 聯盟平均每投約 1.14 分（即 0.57 eFG / TS 基準）
    ts_attempts = fga + 0.44 * fta
    scoring_above_avg = pts - 1.13 * ts_attempts
    playmaking_val = 0.62 * ast + 0.72 * oreb - 1.05 * tov + 0.12 * tpm + 0.05 * (fgm + 0.5 * ftm)
    # 聯盟平均每 36 分鐘 playmaking_val 約 +2.1，扣除基準令聯盟平均球員約為 0.0
    raw_off_36 = scale36 * (scoring_above_avg + playmaking_val) - 2.15

    # 防守產出代理：抄截、封阻、保護後場籃板、犯規控制
    def_events_36 = scale36 * (1.15 * stl + 0.80 * blk + 0.24 * dreb - 0.30 * pf) - 2.35

    # 在場正負值相對球隊全場表現之差（捕捉無球掩護與單防影響，但單場噪音大故僅佔 28% 權重並截尾）
    expected_pm_on_court = team_margin * (mins / max(48.0, game_minutes))
    rel_pm_36 = max(-18.0, min(18.0, (pm - expected_pm_on_court) * scale36))

    off_36 = 0.76 * raw_off_36 + 0.14 * rel_pm_36
    def_36 = 0.72 * def_events_36 + 0.14 * rel_pm_36
    return off_36, def_36


class Layer2SituationalEngine:
    """Layer 2 賽程體能矩陣與球員輪換缺陣量化引擎."""

    def __init__(
        self,
        player_half_life_days: float = 38.0,
        shrinkage_minutes: float = 320.0,
        replacement_off_36: float = -1.35,
        replacement_def_36: float = -0.85,
        lineup_margin_scale: float = 0.58,
    ) -> None:
        self.player_half_life_days = player_half_life_days
        self.shrinkage_minutes = shrinkage_minutes
        self.replacement_off_36 = replacement_off_36
        self.replacement_def_36 = replacement_def_36
        self.lineup_margin_scale = lineup_margin_scale

    def compute_team_fatigue(
        self,
        team: str,
        is_home: bool,
        target_date_et: str,
        history_games: list[dict[str, Any]],
    ) -> TeamFatigueProfile:
        """由 `< target_date_et` 賽程紀錄嚴格推導球隊休戰日、主客 B2B、3-in-4 與 4-in-6 疲勞."""
        tgt_dt = _parse_iso_date(target_date_et)
        team_past_dates: list[tuple[date, bool]] = []

        for g in history_games:
            assert_no_market_fields(g)
            g_dt_str = str(g["game_date_et"])
            if g_dt_str >= target_date_et:
                continue
            if g["home_team"] == team:
                team_past_dates.append((_parse_iso_date(g_dt_str), True))
            elif g["away_team"] == team:
                team_past_dates.append((_parse_iso_date(g_dt_str), False))

        if not team_past_dates:
            return TeamFatigueProfile(
                days_rest=4,
                is_b2b=False,
                is_away_b2b=False,
                is_home_b2b=False,
                is_3_in_4=False,
                is_4_in_6=False,
                road_streak=0 if is_home else 1,
                margin_impact=0.0,
                pace_impact=0.0,
            )

        team_past_dates.sort(key=lambda x: x[0])
        last_dt, _ = team_past_dates[-1]
        gap_days = (tgt_dt - last_dt).days
        # 休戰天數 = 日期差 - 1（昨夜出戰 gap=1 -> days_rest=0 即 B2B）
        days_rest = max(0, gap_days - 1)

        is_b2b = days_rest == 0
        is_home_b2b = is_b2b and is_home
        is_away_b2b = is_b2b and (not is_home)

        # 4 日 3 賽（過去 3 個日曆日內已打至少 2 場）
        games_prev_3d = sum(1 for d, _ in team_past_dates if 1 <= (tgt_dt - d).days <= 3)
        is_3_in_4 = games_prev_3d >= 2

        # 6 日 4 賽（過去 5 個日曆日內已打至少 3 場）
        games_prev_5d = sum(1 for d, _ in team_past_dates if 1 <= (tgt_dt - d).days <= 5)
        is_4_in_6 = games_prev_5d >= 3

        road_streak = 0
        if not is_home:
            road_streak = 1
            for _, was_home in reversed(team_past_dates[-6:]):
                if not was_home:
                    road_streak += 1
                else:
                    break

        margin_impact = 0.0
        pace_impact = 0.0

        if is_away_b2b:
            margin_impact -= 2.15
            pace_impact -= 0.45
        elif is_home_b2b:
            margin_impact -= 1.35
            pace_impact -= 0.25
        elif days_rest == 2:
            margin_impact += 0.35
        elif days_rest >= 3:
            margin_impact += 0.50
            pace_impact += 0.20

        if is_3_in_4:
            margin_impact -= 0.70
            pace_impact -= 0.25
        if is_4_in_6:
            margin_impact -= 0.55
            pace_impact -= 0.20
        if road_streak >= 4:
            margin_impact -= 0.35

        return TeamFatigueProfile(
            days_rest=min(days_rest, 7),
            is_b2b=is_b2b,
            is_away_b2b=is_away_b2b,
            is_home_b2b=is_home_b2b,
            is_3_in_4=is_3_in_4,
            is_4_in_6=is_4_in_6,
            road_streak=road_streak,
            margin_impact=round(margin_impact, 4),
            pace_impact=round(pace_impact, 4),
        )

    def _build_team_player_profiles(
        self,
        team: str,
        history_games: list[dict[str, Any]],
        target_game_utc: str,
    ) -> tuple[dict[str, PlayerImpactProfile], float, float]:
        """僅由 `< target_game_utc` 建立該隊球員影響力檔案，並同步計算近期歷史基準陣容強度."""
        target_day = _parse_utc_days(target_game_utc)
        ln2_hl = math.log(2.0) / self.player_half_life_days

        team_games: list[tuple[float, dict[str, Any], bool]] = []
        for g in history_games:
            if str(g["game_utc"]) >= target_game_utc:
                continue
            if g["home_team"] == team:
                team_games.append((_parse_utc_days(str(g["game_utc"])), g, True))
            elif g["away_team"] == team:
                team_games.append((_parse_utc_days(str(g["game_utc"])), g, False))

        if not team_games:
            return {}, 0.0, 0.0

        # 只取最近 60 場該隊歷史賽事已足夠覆蓋完整賽季輪換並極速運算
        team_games.sort(key=lambda x: x[0])
        recent_games = team_games[-60:]

        p_name: dict[str, str] = {}
        p_w_min: dict[str, float] = {}
        p_w_active_games: dict[str, float] = {}
        p_w_starts: dict[str, float] = {}
        p_w_off_min: dict[str, float] = {}
        p_w_def_min: dict[str, float] = {}
        p_last_day: dict[str, float] = {}

        game_records_for_baseline: list[tuple[float, list[tuple[str, float]]]] = []

        for g_day, g, is_home in recent_games:
            dt_days = max(0.0, target_day - g_day)
            w = math.exp(-ln2_hl * dt_days)
            if w < 1e-4:
                continue

            plist = g["home_players"] if is_home else g["away_players"]
            t_margin = float(g["home_score"] - g["away_score"]) * (1.0 if is_home else -1.0)
            ot_p = int(g.get("ot_periods", 0) or 0)
            g_mins = 48.0 + 5.0 * ot_p
            norm_factor = 48.0 / g_mins

            active_this_game: list[tuple[str, float]] = []
            for p in plist:
                pid = str(p.get("player_id", "")).strip()
                if not pid:
                    continue
                mins = float(p.get("minutes", 0.0) or 0.0)
                if bool(p.get("did_not_play", False)) or mins <= 0.5:
                    continue
                off36, def36 = _player_single_game_box_rates(p, t_margin, g_mins)
                p_name[pid] = str(p.get("name", pid))
                p_w_min[pid] = p_w_min.get(pid, 0.0) + w * mins
                p_w_active_games[pid] = p_w_active_games.get(pid, 0.0) + w
                if bool(p.get("starter", False)):
                    p_w_starts[pid] = p_w_starts.get(pid, 0.0) + w
                p_w_off_min[pid] = p_w_off_min.get(pid, 0.0) + w * mins * off36
                p_w_def_min[pid] = p_w_def_min.get(pid, 0.0) + w * mins * def36
                p_last_day[pid] = max(p_last_day.get(pid, g_day), g_day)
                active_this_game.append((pid, mins * norm_factor))

            if active_this_game:
                game_records_for_baseline.append((w, active_this_game))

        profiles: dict[str, PlayerImpactProfile] = {}
        for pid, w_min in p_w_min.items():
            # 超過 75 日未曾為該隊上陣者（如已被交易離隊），降低常規輪換分鐘權重
            days_since_seen = max(0.0, target_day - p_last_day.get(pid, target_day))
            roster_freshness = 1.0 if days_since_seen <= 45.0 else math.exp(-(days_since_seen - 45.0) / 25.0)

            w_act = max(1e-6, p_w_active_games[pid])
            avg_min = min(38.5, (w_min / w_act) * roster_freshness)
            starter_prob = min(1.0, p_w_starts.get(pid, 0.0) / w_act)

            # 經驗貝葉斯收縮至替補水準（避免垃圾時間少數分鐘暴走）
            off_shrunk = (p_w_off_min[pid] + self.shrinkage_minutes * self.replacement_off_36) / (
                w_min + self.shrinkage_minutes
            )
            def_shrunk = (p_w_def_min[pid] + self.shrinkage_minutes * self.replacement_def_36) / (
                w_min + self.shrinkage_minutes
            )
            profiles[pid] = PlayerImpactProfile(
                player_id=pid,
                name=p_name[pid],
                team=team,
                decayed_minutes=w_min,
                avg_minutes_when_active=avg_min,
                starter_prob=starter_prob,
                off_impact_per36=off_shrunk,
                def_impact_per36=def_shrunk,
                net_impact_per36=off_shrunk + def_shrunk,
            )

        # 計算該隊近期比賽（構成 Layer 1 評分之相同樣本）的歷史平均陣容強度（240 球員分鐘基準）
        base_net_num = 0.0
        base_off_minus_def_num = 0.0
        base_w_den = 0.0
        for w, act_list in game_records_for_baseline:
            tot_m = sum(m for _, m in act_list)
            if tot_m <= 1e-3:
                continue
            scale_240 = 240.0 / tot_m
            g_net = 0.0
            g_tot = 0.0
            for pid, m in act_list:
                prof = profiles.get(pid)
                if prof is None:
                    continue
                m_norm = m * scale_240
                g_net += (m_norm / 36.0) * prof.net_impact_per36
                g_tot += (m_norm / 36.0) * (0.75 * prof.off_impact_per36 - 0.55 * prof.def_impact_per36)
            base_net_num += w * g_net
            base_off_minus_def_num += w * g_tot
            base_w_den += w

        baseline_net = base_net_num / max(1e-6, base_w_den)
        baseline_tot = base_off_minus_def_num / max(1e-6, base_w_den)
        return profiles, baseline_net, baseline_tot

    def evaluate_team_lineup(
        self,
        team: str,
        lineup_info: PregameLineupInfo,
        history_games: list[dict[str, Any]],
        target_game_utc: str,
    ) -> TeamLineupAdjustment:
        """比較今場可用陣容（T-30m 正選／出賽名單 或 賽前傷停名單）與近期基準輪換之差值."""
        profiles, baseline_net, baseline_tot = self._build_team_player_profiles(
            team=team,
            history_games=history_games,
            target_game_utc=target_game_utc,
        )
        if not profiles:
            return TeamLineupAdjustment(
                baseline_net_value=0.0,
                tonight_net_value=0.0,
                delta_margin=0.0,
                delta_total=0.0,
                missing_key_players=(),
                mode_used="NO_PRIOR_ROSTER",
            )

        # 常規主力輪換（活躍時平均 >= 14 分鐘且近期有出賽紀錄）
        regular_rotation = sorted(
            [p for p in profiles.values() if p.avg_minutes_when_active >= 14.0 and p.decayed_minutes >= 35.0],
            key=lambda x: x.avg_minutes_when_active,
            reverse=True,
        )[:10]

        active_set = set(lineup_info.active_player_ids)
        starter_set = set(lineup_info.starter_player_ids)
        out_set = set(lineup_info.out_player_ids)
        doubtful_set = set(lineup_info.doubtful_player_ids)

        projected_mins: dict[str, float] = {}
        missing_keys: list[str] = []

        if active_set:
            mode_used = "T30M_CONFIRMED_LINEUP"
            for reg in regular_rotation:
                if reg.player_id not in active_set and reg.avg_minutes_when_active >= 20.0:
                    missing_keys.append(f"{reg.name} ({reg.net_impact_per36:+.1f}/36m)")

            for pid in active_set:
                prof = profiles.get(pid)
                if prof is not None:
                    base_m = max(6.0, prof.avg_minutes_when_active)
                    if pid in starter_set:
                        # 臨場獲排入正選 5 人（例如頂替傷兵正選），預期出場時間上調
                        base_m = max(base_m, 26.0 + 0.25 * base_m)
                    projected_mins[pid] = min(40.0, base_m)
                else:
                    # 新秀或雙向合約替補首次上陣：給予替補預設分鐘
                    projected_mins[pid] = 20.0 if pid in starter_set else 8.0
        else:
            mode_used = "PREGAME_INJURY_REPORT"
            for reg in regular_rotation:
                if reg.player_id in out_set:
                    if reg.avg_minutes_when_active >= 20.0:
                        missing_keys.append(f"{reg.name} [OUT]")
                    continue
                avail_weight = 0.25 if reg.player_id in doubtful_set else 1.0
                if reg.player_id in doubtful_set and reg.avg_minutes_when_active >= 20.0:
                    missing_keys.append(f"{reg.name} [DOUBTFUL]")
                projected_mins[reg.player_id] = reg.avg_minutes_when_active * avail_weight

        sum_proj = sum(projected_mins.values())
        repl_net_36 = self.replacement_off_36 + self.replacement_def_36
        repl_tot_36 = 0.75 * self.replacement_off_36 - 0.55 * self.replacement_def_36

        if sum_proj <= 1e-3:
            tonight_net = baseline_net
            tonight_tot = baseline_tot
        elif sum_proj >= 240.0:
            scale = 240.0 / sum_proj
            tonight_net = 0.0
            tonight_tot = 0.0
            for pid, m in projected_mins.items():
                m_adj = m * scale
                prof = profiles.get(pid)
                net36 = prof.net_impact_per36 if prof is not None else repl_net_36
                tot36 = (
                    (0.75 * prof.off_impact_per36 - 0.55 * prof.def_impact_per36)
                    if prof is not None
                    else repl_tot_36
                )
                tonight_net += (m_adj / 36.0) * net36
                tonight_tot += (m_adj / 36.0) * tot36
        else:
            # 主力缺陣騰出之空缺分鐘：約 45% 由場上其餘主力吸收，55% 由邊緣替補（Replacement Level）頂上
            deficit = 240.0 - sum_proj
            absorb_scale = (sum_proj + 0.45 * deficit) / sum_proj
            repl_mins = 0.55 * deficit
            tonight_net = (repl_mins / 36.0) * repl_net_36
            tonight_tot = (repl_mins / 36.0) * repl_tot_36
            for pid, m in projected_mins.items():
                m_adj = min(41.0, m * absorb_scale)
                prof = profiles.get(pid)
                net36 = prof.net_impact_per36 if prof is not None else repl_net_36
                tot36 = (
                    (0.75 * prof.off_impact_per36 - 0.55 * prof.def_impact_per36)
                    if prof is not None
                    else repl_tot_36
                )
                tonight_net += (m_adj / 36.0) * net36
                tonight_tot += (m_adj / 36.0) * tot36

        # 截尾保護避免單場極端名單異常造成過度擺動（NBA 單隊全主力輪休上限約 ±7.5 分）
        raw_delta_margin = self.lineup_margin_scale * (tonight_net - baseline_net)
        delta_margin = max(-7.5, min(7.5, raw_delta_margin))
        raw_delta_total = 0.52 * (tonight_tot - baseline_tot)
        delta_total = max(-6.0, min(6.0, raw_delta_total))

        return TeamLineupAdjustment(
            baseline_net_value=round(baseline_net, 4),
            tonight_net_value=round(tonight_net, 4),
            delta_margin=round(delta_margin, 4),
            delta_total=round(delta_total, 4),
            missing_key_players=tuple(missing_keys[:5]),
            mode_used=mode_used,
        )

    def evaluate(
        self,
        ctx: PregameContext,
        history_games: list[dict[str, Any]],
    ) -> Layer2Adjustment:
        """綜合賽程體能、高原主場與主客球員缺陣，輸出 Layer 2 分差、總分與節奏修正."""
        home_fat = self.compute_team_fatigue(
            team=ctx.home_team,
            is_home=True,
            target_date_et=ctx.game_date_et,
            history_games=history_games,
        )
        away_fat = self.compute_team_fatigue(
            team=ctx.away_team,
            is_home=False,
            target_date_et=ctx.game_date_et,
            history_games=history_games,
        )

        # 高原主場加成（Denver / Utah 非中立場；若客隊本身並非高原球隊且處於 B2B/3-in-4 則懲罰加劇）
        alt_factor = 0.0 if ctx.neutral_site else ALTITUDE_HOME_TEAMS.get(ctx.home_team, 0.0)
        if ctx.away_team in ALTITUDE_HOME_TEAMS:
            alt_factor *= 0.35
        altitude_bonus = 1.45 * alt_factor
        if alt_factor > 0.0 and (away_fat.is_b2b or away_fat.is_3_in_4):
            altitude_bonus += 0.65 * alt_factor

        home_lineup_adj = self.evaluate_team_lineup(
            team=ctx.home_team,
            lineup_info=ctx.home_lineup,
            history_games=history_games,
            target_game_utc=ctx.game_utc,
        )
        away_lineup_adj = self.evaluate_team_lineup(
            team=ctx.away_team,
            lineup_info=ctx.away_lineup,
            history_games=history_games,
            target_game_utc=ctx.game_utc,
        )

        fatigue_margin_home = home_fat.margin_impact - away_fat.margin_impact + altitude_bonus
        lineup_margin_home = home_lineup_adj.delta_margin - away_lineup_adj.delta_margin
        net_margin_delta = fatigue_margin_home + lineup_margin_home

        net_pace_delta = home_fat.pace_impact + away_fat.pace_impact
        # 節奏變化乘以約 2.28 分/回合，再加上雙邊疲勞進攻效率下滑與球員攻守總分修正
        fatigue_total_shift = 2.25 * net_pace_delta + 0.30 * (home_fat.margin_impact + away_fat.margin_impact)
        net_total_delta = fatigue_total_shift + home_lineup_adj.delta_total + away_lineup_adj.delta_total

        return Layer2Adjustment(
            home_fatigue=home_fat,
            away_fatigue=away_fat,
            altitude_home_bonus=round(altitude_bonus, 4),
            home_lineup_adj=home_lineup_adj,
            away_lineup_adj=away_lineup_adj,
            net_margin_delta_home=round(net_margin_delta, 4),
            net_total_delta=round(net_total_delta, 4),
            net_pace_delta=round(net_pace_delta, 4),
        )
