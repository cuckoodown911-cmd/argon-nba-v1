"""Layer 2：NBA 核心勝負手 — 賽程疲勞矩陣 ＋ 嚴格時間軸隔離陣容缺陣影響引擎.

Phase 1.5 升級規範：
- 100% 零莊家資訊、100% 嚴格時序 `< target_game_utc`。
- 徹底清除陣容前視與垃圾時間板凳人數洩漏：
  1. `mode="open_t6h"`（用於 Benchmark B 早盤開盤線評估）：
     完全不讀取目標賽事任何球員／傷停欄位，僅由 `< target_game_utc` 最近 5 場滾動輪換對比 38 日歷史基準輪換，
     保證目標場 `minutes / starter / active_player_ids` 任意突變對輸出影響為 `0.000000`。
  2. `mode="close_t30m"`（用於 Benchmark A 與實戰 T-30m）：
     只允許使用「官方正選 5 人（`starter_player_ids`）」及「歷史 Top-8 核心輪換中明確缺陣者」，
     徹底剔除第 9–15 名板凳末端球員，防止大比數垃圾時間上陣人數稀釋主力預期分鐘。
- 新增球員缺陣對球隊節奏（Pace）之邊際影響量化（`pace_impact_per36` -> `delta_pace`），
  並顯式標記 `is_playoff` 及 `has_confirmed_top8_absence` 供下游模擬器與條件式護盾使用。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import math
from typing import Any

from argon_nba.layer1_ratings import estimate_possessions
from argon_nba.schema import (
    ALTITUDE_HOME_TEAMS,
    LINEUP_MODE_CLOSE_T30M,
    LINEUP_MODE_OPEN_T6H,
    VALID_LINEUP_MODES,
    PregameContext,
    PregameLineupInfo,
    assert_no_market_fields,
)


@dataclass(frozen=True)
class TeamFatigueProfile:
    """單支球隊賽前賽程與高原體能狀態."""

    days_rest: int
    is_b2b: bool
    is_away_b2b: bool
    is_home_b2b: bool
    is_3_in_4: bool
    is_4_in_6: bool
    road_streak: int
    margin_impact: float
    pace_impact: float


@dataclass(frozen=True)
class PlayerImpactProfile:
    """單名球員於 `< target_game_utc` 累積之輪換權重、攻守與節奏影響力."""

    player_id: str
    name: str
    team: str
    decayed_minutes: float
    avg_minutes_when_active: float
    starter_prob: float
    off_impact_per36: float
    def_impact_per36: float
    net_impact_per36: float
    pace_impact_per36: float


@dataclass(frozen=True)
class TeamLineupAdjustment:
    """球隊今場出陣陣容相對近期 Layer 1 歷史基準之戰力與節奏增減."""

    baseline_net_value: float
    tonight_net_value: float
    delta_margin: float
    delta_total: float
    delta_pace: float
    missing_key_players: tuple[str, ...]
    has_confirmed_top8_absence: bool
    mode_used: str


@dataclass(frozen=True)
class Layer2Adjustment:
    """Layer 2 對主客預期分差、預期總分與節奏之完整修正結果."""

    home_fatigue: TeamFatigueProfile
    away_fatigue: TeamFatigueProfile
    altitude_home_bonus: float
    home_lineup_adj: TeamLineupAdjustment
    away_lineup_adj: TeamLineupAdjustment
    net_margin_delta_home: float
    net_total_delta: float
    net_pace_delta: float
    is_playoff: bool = False
    has_confirmed_top8_absence: bool = False


from functools import lru_cache


@lru_cache(maxsize=16384)
def _parse_iso_date(date_str: str) -> date:
    return date.fromisoformat(date_str.strip()[:10])


@lru_cache(maxsize=16384)
def _parse_utc_days(iso_utc: str) -> float:
    s = iso_utc.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s).timestamp() / 86400.0


def _player_single_game_box_rates(
    p: dict[str, Any],
    team_margin: float,
    game_minutes: float,
    game_pace_residual: float,
) -> tuple[float, float, float]:
    """由單場球員 Boxscore 推導每 36 分鐘進攻、防守與節奏代理指標."""
    mins = float(p.get("minutes", 0.0) or 0.0)
    if mins < 1.0:
        return 0.0, 0.0, 0.0

    pts = float(p.get("pts", 0))
    fga = float(p.get("fga", 0))
    fgm = float(p.get("fgm", 0))
    tpm = float(p.get("tpm", 0))
    tpa = float(p.get("tpa", 0))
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

    ts_attempts = fga + 0.44 * fta
    scoring_above_avg = pts - 1.13 * ts_attempts
    playmaking_val = 0.62 * ast + 0.72 * oreb - 1.05 * tov + 0.12 * tpm + 0.05 * (fgm + 0.5 * ftm)
    raw_off_36 = scale36 * (scoring_above_avg + playmaking_val) - 2.15

    def_events_36 = scale36 * (1.15 * stl + 0.80 * blk + 0.24 * dreb - 0.30 * pf) - 2.35

    expected_pm_on_court = team_margin * (mins / max(48.0, game_minutes))
    rel_pm_36 = max(-18.0, min(18.0, (pm - expected_pm_on_court) * scale36))

    off_36 = 0.76 * raw_off_36 + 0.14 * rel_pm_36
    def_36 = 0.72 * def_events_36 + 0.14 * rel_pm_36

    # 節奏邊際影響：高持球推進組織者（高助攻／抄截／快節奏三分出手）加快回合，傳統慢中鋒壓慢回合
    tempo_box_36 = 0.10 * (scale36 * ast - 4.2) + 0.22 * (scale36 * stl - 1.3) + 0.04 * (scale36 * tpa - 4.8) - 0.05 * (scale36 * dreb - 5.2)
    tempo_36 = max(-2.5, min(2.5, 0.55 * tempo_box_36 + 0.20 * game_pace_residual))
    return off_36, def_36, tempo_36


class Layer2SituationalEngine:
    """Layer 2 賽程體能矩陣與嚴格防洩漏球員輪換缺陣量化引擎."""

    CORE_ROTATION_LIMIT = 8
    CORE_TARGET_MINUTES = 216.0  # Top-8 核心輪換常規佔約 216/240 分鐘，剩餘 24 分鐘固定為第 9 人基準

    def __init__(
        self,
        player_half_life_days: float = 38.0,
        shrinkage_minutes: float = 300.0,
        replacement_off_36: float = -1.35,
        replacement_def_36: float = -0.85,
        replacement_pace_36: float = -0.25,
        lineup_margin_scale: float = 0.62,
    ) -> None:
        self.player_half_life_days = player_half_life_days
        self.shrinkage_minutes = shrinkage_minutes
        self.replacement_off_36 = replacement_off_36
        self.replacement_def_36 = replacement_def_36
        self.replacement_pace_36 = replacement_pace_36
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
        days_rest = max(0, gap_days - 1)

        is_b2b = days_rest == 0
        is_home_b2b = is_b2b and is_home
        is_away_b2b = is_b2b and (not is_home)

        games_prev_3d = sum(1 for d, _ in team_past_dates if 1 <= (tgt_dt - d).days <= 3)
        is_3_in_4 = games_prev_3d >= 2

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

    def _score_core_allocation(
        self,
        core_minutes_map: dict[str, float],
        profiles: dict[str, PlayerImpactProfile],
    ) -> tuple[float, float, float]:
        """在固定 240 分鐘（Top-8 核心目標 216 分鐘 + 固定 24 分鐘替補基準）框架下評估陣容淨值、總分與節奏值.

        完全不受第 9–15 名板凳末端球員是否於垃圾時間上陣影響。
        """
        repl_net_36 = self.replacement_off_36 + self.replacement_def_36
        repl_tot_36 = 0.75 * self.replacement_off_36 - 0.55 * self.replacement_def_36
        repl_pace_36 = self.replacement_pace_36

        bench_fixed_mins = 240.0 - self.CORE_TARGET_MINUTES
        net_val = (bench_fixed_mins / 36.0) * repl_net_36
        tot_val = (bench_fixed_mins / 36.0) * repl_tot_36
        pace_val = (bench_fixed_mins / 36.0) * repl_pace_36

        sum_m = sum(core_minutes_map.values())
        if sum_m <= 1e-3:
            net_val += (self.CORE_TARGET_MINUTES / 36.0) * repl_net_36
            tot_val += (self.CORE_TARGET_MINUTES / 36.0) * repl_tot_36
            pace_val += (self.CORE_TARGET_MINUTES / 36.0) * repl_pace_36
            return net_val, tot_val, pace_val

        if sum_m >= self.CORE_TARGET_MINUTES:
            scale = self.CORE_TARGET_MINUTES / sum_m
            for pid, m in core_minutes_map.items():
                m_adj = m * scale
                prof = profiles.get(pid)
                net36 = prof.net_impact_per36 if prof is not None else repl_net_36
                tot36 = (
                    (0.75 * prof.off_impact_per36 - 0.55 * prof.def_impact_per36)
                    if prof is not None
                    else repl_tot_36
                )
                pace36 = prof.pace_impact_per36 if prof is not None else repl_pace_36
                net_val += (m_adj / 36.0) * net36
                tot_val += (m_adj / 36.0) * tot36
                pace_val += (m_adj / 36.0) * pace36
        else:
            # Top-8 主力缺陣空缺：45% 由在場其餘 Top-8 主力吸收球權／時間，55% 由邊緣替補頂上
            deficit = self.CORE_TARGET_MINUTES - sum_m
            absorb_scale = (sum_m + 0.45 * deficit) / sum_m
            used_core = 0.0
            for pid, m in core_minutes_map.items():
                m_adj = min(40.5, m * absorb_scale)
                used_core += m_adj
                prof = profiles.get(pid)
                net36 = prof.net_impact_per36 if prof is not None else repl_net_36
                tot36 = (
                    (0.75 * prof.off_impact_per36 - 0.55 * prof.def_impact_per36)
                    if prof is not None
                    else repl_tot_36
                )
                pace36 = prof.pace_impact_per36 if prof is not None else repl_pace_36
                net_val += (m_adj / 36.0) * net36
                tot_val += (m_adj / 36.0) * tot36
                pace_val += (m_adj / 36.0) * pace36

            repl_fill = max(0.0, self.CORE_TARGET_MINUTES - used_core)
            net_val += (repl_fill / 36.0) * repl_net_36
            tot_val += (repl_fill / 36.0) * repl_tot_36
            pace_val += (repl_fill / 36.0) * repl_pace_36

        return net_val, tot_val, pace_val

    def _build_team_player_profiles(
        self,
        team: str,
        history_games: list[dict[str, Any]],
        target_game_utc: str,
    ) -> tuple[
        dict[str, PlayerImpactProfile],
        list[PlayerImpactProfile],
        tuple[float, float, float],
        tuple[float, float, float],
    ]:
        """僅由 `< target_game_utc` 建立球員檔案、歷史 Top-8 核心輪換、38 日基準值及最近 5 場滾動輪換值."""
        target_day = _parse_utc_days(target_game_utc)
        ln2_hl = math.log(2.0) / self.player_half_life_days

        team_games: list[tuple[float, dict[str, Any], bool, float]] = []
        for g in history_games:
            assert_no_market_fields(g)
            if str(g["game_utc"]) >= target_game_utc:
                continue
            is_h = g["home_team"] == team
            is_a = g["away_team"] == team
            if not (is_h or is_a):
                continue
            hbox = g.get("home_box") or {}
            abox = g.get("away_box") or {}
            if hbox.get("fga", 0) > 0 and abox.get("fga", 0) > 0:
                poss = estimate_possessions(hbox, abox)
                ot_p = int(g.get("ot_periods", 0) or 0)
                pace_48 = poss * (48.0 / (48.0 + 5.0 * ot_p))
            else:
                pace_48 = 99.5
            team_games.append((_parse_utc_days(str(g["game_utc"])), g, is_h, pace_48))

        if not team_games:
            return {}, [], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

        team_games.sort(key=lambda x: x[0])
        recent_games = team_games[-60:]
        avg_team_pace = sum(x[3] for x in recent_games) / len(recent_games)

        p_name: dict[str, str] = {}
        p_w_min: dict[str, float] = {}
        p_w_active_games: dict[str, float] = {}
        p_w_starts: dict[str, float] = {}
        p_w_off_min: dict[str, float] = {}
        p_w_def_min: dict[str, float] = {}
        p_w_pace_min: dict[str, float] = {}
        p_last_day: dict[str, float] = {}

        # 記錄每場歷史比賽之「正選 + 上陣 ID」以便用同一 Top-8 框架計算無偏基準與最近 5 場滾動輪換
        past_game_rosters: list[tuple[float, set[str], set[str]]] = []

        for g_day, g, is_home, pace_48 in recent_games:
            dt_days = max(0.0, target_day - g_day)
            w = math.exp(-ln2_hl * dt_days)
            if w < 1e-4:
                continue

            plist = g["home_players"] if is_home else g["away_players"]
            t_margin = float(g["home_score"] - g["away_score"]) * (1.0 if is_home else -1.0)
            ot_p = int(g.get("ot_periods", 0) or 0)
            g_mins = 48.0 + 5.0 * ot_p
            pace_res = pace_48 - avg_team_pace

            g_active_ids: set[str] = set()
            g_starter_ids: set[str] = set()

            for p in plist:
                pid = str(p.get("player_id", "")).strip()
                if not pid:
                    continue
                mins = float(p.get("minutes", 0.0) or 0.0)
                if bool(p.get("did_not_play", False)) or mins <= 0.5:
                    continue
                off36, def36, pace36 = _player_single_game_box_rates(p, t_margin, g_mins, pace_res)
                p_name[pid] = str(p.get("name", pid))
                p_w_min[pid] = p_w_min.get(pid, 0.0) + w * mins
                p_w_active_games[pid] = p_w_active_games.get(pid, 0.0) + w
                if bool(p.get("starter", False)):
                    p_w_starts[pid] = p_w_starts.get(pid, 0.0) + w
                    g_starter_ids.add(pid)
                p_w_off_min[pid] = p_w_off_min.get(pid, 0.0) + w * mins * off36
                p_w_def_min[pid] = p_w_def_min.get(pid, 0.0) + w * mins * def36
                p_w_pace_min[pid] = p_w_pace_min.get(pid, 0.0) + w * mins * pace36
                p_last_day[pid] = max(p_last_day.get(pid, g_day), g_day)
                g_active_ids.add(pid)

            if g_active_ids:
                past_game_rosters.append((w, g_starter_ids, g_active_ids))

        profiles: dict[str, PlayerImpactProfile] = {}
        for pid, w_min in p_w_min.items():
            days_since_seen = max(0.0, target_day - p_last_day.get(pid, target_day))
            roster_freshness = 1.0 if days_since_seen <= 35.0 else math.exp(-(days_since_seen - 35.0) / 20.0)

            w_act = max(1e-6, p_w_active_games[pid])
            avg_min = min(38.5, (w_min / w_act) * roster_freshness)
            starter_prob = min(1.0, p_w_starts.get(pid, 0.0) / w_act)

            off_shrunk = (p_w_off_min[pid] + self.shrinkage_minutes * self.replacement_off_36) / (
                w_min + self.shrinkage_minutes
            )
            def_shrunk = (p_w_def_min[pid] + self.shrinkage_minutes * self.replacement_def_36) / (
                w_min + self.shrinkage_minutes
            )
            pace_shrunk = (p_w_pace_min[pid] + self.shrinkage_minutes * self.replacement_pace_36) / (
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
                pace_impact_per36=pace_shrunk,
            )

        # 嚴格只由 `< target_game_utc` 選出該隊常規 Top-8 核心輪換
        top8_core = sorted(
            [
                p for p in profiles.values()
                if p.avg_minutes_when_active >= 13.0 and p.decayed_minutes >= 25.0
            ],
            key=lambda x: (0.75 * x.avg_minutes_when_active + 8.0 * x.starter_prob),
            reverse=True,
        )[: self.CORE_ROTATION_LIMIT]
        top8_ids = {p.player_id for p in top8_core}

        def _alloc_for_roster(starters: set[str], actives: set[str]) -> tuple[float, float, float]:
            allowed = set(list(starters)[:5]) | (top8_ids & actives)
            cmap: dict[str, float] = {}
            for pid in allowed:
                prof = profiles.get(pid)
                if prof is not None:
                    bm = max(10.0, prof.avg_minutes_when_active)
                    if pid in starters:
                        bm = max(bm, 25.0 + 0.22 * bm)
                    cmap[pid] = min(39.5, bm)
                else:
                    cmap[pid] = 22.0 if pid in starters else 12.0
            return self._score_core_allocation(cmap, profiles)

        base_net_sum = base_tot_sum = base_pace_sum = base_w_sum = 0.0
        for w, st_ids, act_ids in past_game_rosters:
            gn, gt, gp = _alloc_for_roster(st_ids, act_ids)
            base_net_sum += w * gn
            base_tot_sum += w * gt
            base_pace_sum += w * gp
            base_w_sum += w

        if base_w_sum > 1e-6:
            baseline_vals = (
                base_net_sum / base_w_sum,
                base_tot_sum / base_w_sum,
                base_pace_sum / base_w_sum,
            )
        else:
            baseline_vals = (0.0, 0.0, 0.0)

        # 最近 5 場 `< target_game_utc` 滾動輪換均值（供 open_t6h 零目標場欄位模式使用）
        last5 = past_game_rosters[-5:]
        if last5:
            r5_net = r5_tot = r5_pace = r5_w = 0.0
            for idx_r, (_, st_ids, act_ids) in enumerate(last5, start=1):
                # 越近一場權重越高 (1..5)
                rw = float(idx_r)
                gn, gt, gp = _alloc_for_roster(st_ids, act_ids)
                r5_net += rw * gn
                r5_tot += rw * gt
                r5_pace += rw * gp
                r5_w += rw
            rolling5_vals = (r5_net / r5_w, r5_tot / r5_w, r5_pace / r5_w)
        else:
            rolling5_vals = baseline_vals

        return profiles, top8_core, baseline_vals, rolling5_vals

    def _score_lineup_from_profiles(
        self,
        lineup_info: PregameLineupInfo,
        effective_mode: str,
        built: tuple[
            dict[str, PlayerImpactProfile],
            list[PlayerImpactProfile],
            tuple[float, float, float],
            tuple[float, float, float],
        ],
    ) -> TeamLineupAdjustment:
        profiles, top8_core, baseline_vals, rolling5_vals = built
        base_net, base_tot, base_pace = baseline_vals

        if not profiles:
            return TeamLineupAdjustment(
                baseline_net_value=0.0,
                tonight_net_value=0.0,
                delta_margin=0.0,
                delta_total=0.0,
                delta_pace=0.0,
                missing_key_players=(),
                has_confirmed_top8_absence=False,
                mode_used=effective_mode,
            )

        if effective_mode == LINEUP_MODE_OPEN_T6H:
            r5_net, r5_tot, r5_pace = rolling5_vals
            d_margin = max(-4.0, min(4.0, 0.45 * self.lineup_margin_scale * (r5_net - base_net)))
            d_total = max(-3.5, min(3.5, 0.45 * 0.50 * (r5_tot - base_tot)))
            d_pace = max(-1.2, min(1.2, 0.45 * 0.45 * (r5_pace - base_pace)))
            return TeamLineupAdjustment(
                baseline_net_value=round(base_net, 4),
                tonight_net_value=round(r5_net, 4),
                delta_margin=round(d_margin, 4),
                delta_total=round(d_total, 4),
                delta_pace=round(d_pace, 4),
                missing_key_players=(),
                has_confirmed_top8_absence=False,
                mode_used=LINEUP_MODE_OPEN_T6H,
            )

        starter_set = set(lineup_info.starter_player_ids[:5])
        raw_active_set = set(lineup_info.active_player_ids)
        out_set = set(lineup_info.out_player_ids)
        doubtful_set = set(lineup_info.doubtful_player_ids)

        has_t30m_starters_or_roster = bool(starter_set or raw_active_set)

        core_minutes_map: dict[str, float] = {}
        missing_keys: list[str] = []
        has_major_top8_out = False

        for core_p in top8_core:
            pid = core_p.player_id
            if has_t30m_starters_or_roster:
                is_absent = (pid in out_set) or (pid not in raw_active_set and pid not in starter_set)
                avail_mult = 0.0 if is_absent else 1.0
            else:
                is_absent = pid in out_set
                avail_mult = 0.0 if is_absent else (0.25 if pid in doubtful_set else 1.0)

            if is_absent:
                if core_p.avg_minutes_when_active >= 20.0:
                    missing_keys.append(f"{core_p.name} ({core_p.net_impact_per36:+.1f}/36m)")
                if core_p.avg_minutes_when_active >= 22.0:
                    has_major_top8_out = True
                continue

            if (not has_t30m_starters_or_roster) and (pid in doubtful_set) and core_p.avg_minutes_when_active >= 20.0:
                missing_keys.append(f"{core_p.name} [DOUBTFUL]")

            bm = max(10.0, core_p.avg_minutes_when_active) * avail_mult
            if pid in starter_set:
                bm = max(bm, 25.0 + 0.22 * core_p.avg_minutes_when_active)
            core_minutes_map[pid] = min(39.5, bm)

        for s_pid in starter_set:
            if s_pid not in core_minutes_map:
                prof = profiles.get(s_pid)
                if prof is not None:
                    core_minutes_map[s_pid] = min(36.0, max(22.0, 20.0 + 0.35 * prof.avg_minutes_when_active))
                else:
                    core_minutes_map[s_pid] = 22.0

        tonight_net, tonight_tot, tonight_pace = self._score_core_allocation(core_minutes_map, profiles)

        raw_delta_margin = self.lineup_margin_scale * (tonight_net - base_net)
        delta_margin = max(-7.5, min(7.5, raw_delta_margin))
        raw_delta_total = 0.50 * (tonight_tot - base_tot)
        delta_total = max(-5.5, min(5.5, raw_delta_total))
        raw_delta_pace = 0.45 * (tonight_pace - base_pace)
        delta_pace = max(-1.8, min(1.8, raw_delta_pace))

        return TeamLineupAdjustment(
            baseline_net_value=round(base_net, 4),
            tonight_net_value=round(tonight_net, 4),
            delta_margin=round(delta_margin, 4),
            delta_total=round(delta_total, 4),
            delta_pace=round(delta_pace, 4),
            missing_key_players=tuple(missing_keys[:5]),
            has_confirmed_top8_absence=has_major_top8_out,
            mode_used=LINEUP_MODE_CLOSE_T30M,
        )

    def evaluate_team_lineup(
        self,
        team: str,
        lineup_info: PregameLineupInfo,
        history_games: list[dict[str, Any]],
        target_game_utc: str,
        mode: str | None = None,
    ) -> TeamLineupAdjustment:
        """根據嚴格隔離之時間軸模式（`open_t6h` vs `close_t30m`）評估今場陣容戰力與節奏修正."""
        effective_mode = mode if mode is not None else getattr(lineup_info, "mode", LINEUP_MODE_CLOSE_T30M)
        if effective_mode not in VALID_LINEUP_MODES:
            raise ValueError(f"未知陣容模式：{effective_mode!r}")

        built = self._build_team_player_profiles(
            team=team,
            history_games=history_games,
            target_game_utc=target_game_utc,
        )
        return self._score_lineup_from_profiles(lineup_info, effective_mode, built)

    @staticmethod
    def _assemble_adjustment(
        ctx: PregameContext,
        home_fat: TeamFatigueProfile,
        away_fat: TeamFatigueProfile,
        home_lineup_adj: TeamLineupAdjustment,
        away_lineup_adj: TeamLineupAdjustment,
    ) -> Layer2Adjustment:
        alt_factor = 0.0 if ctx.neutral_site else ALTITUDE_HOME_TEAMS.get(ctx.home_team, 0.0)
        if ctx.away_team in ALTITUDE_HOME_TEAMS:
            alt_factor *= 0.35
        altitude_bonus = 1.45 * alt_factor
        if alt_factor > 0.0 and (away_fat.is_b2b or away_fat.is_3_in_4):
            altitude_bonus += 0.65 * alt_factor

        fatigue_margin_home = home_fat.margin_impact - away_fat.margin_impact + altitude_bonus
        lineup_margin_home = home_lineup_adj.delta_margin - away_lineup_adj.delta_margin
        net_margin_delta = fatigue_margin_home + lineup_margin_home

        fatigue_pace_delta = home_fat.pace_impact + away_fat.pace_impact
        lineup_pace_delta = home_lineup_adj.delta_pace + away_lineup_adj.delta_pace
        net_pace_delta = fatigue_pace_delta + lineup_pace_delta

        fatigue_eff_total_shift = 0.28 * (home_fat.margin_impact + away_fat.margin_impact)
        net_total_delta = fatigue_eff_total_shift + home_lineup_adj.delta_total + away_lineup_adj.delta_total

        is_playoff = int(ctx.season_type) in (3, 5)
        has_top8_out = bool(
            home_lineup_adj.has_confirmed_top8_absence or away_lineup_adj.has_confirmed_top8_absence
        )

        return Layer2Adjustment(
            home_fatigue=home_fat,
            away_fatigue=away_fat,
            altitude_home_bonus=round(altitude_bonus, 4),
            home_lineup_adj=home_lineup_adj,
            away_lineup_adj=away_lineup_adj,
            net_margin_delta_home=round(net_margin_delta, 4),
            net_total_delta=round(net_total_delta, 4),
            net_pace_delta=round(net_pace_delta, 4),
            is_playoff=is_playoff,
            has_confirmed_top8_absence=has_top8_out,
        )

    def evaluate(
        self,
        ctx: PregameContext,
        history_games: list[dict[str, Any]],
        mode: str | None = None,
    ) -> Layer2Adjustment:
        """綜合賽程體能、高原主場、季後賽標記與嚴格隔離陣容缺陣，輸出 Layer 2 修正."""
        effective_mode = mode if mode is not None else getattr(ctx, "lineup_mode", LINEUP_MODE_CLOSE_T30M)
        home_fat = self.compute_team_fatigue(ctx.home_team, True, ctx.game_date_et, history_games)
        away_fat = self.compute_team_fatigue(ctx.away_team, False, ctx.game_date_et, history_games)
        home_lineup_adj = self.evaluate_team_lineup(
            ctx.home_team, ctx.home_lineup, history_games, ctx.game_utc, mode=effective_mode
        )
        away_lineup_adj = self.evaluate_team_lineup(
            ctx.away_team, ctx.away_lineup, history_games, ctx.game_utc, mode=effective_mode
        )
        return self._assemble_adjustment(ctx, home_fat, away_fat, home_lineup_adj, away_lineup_adj)

    def evaluate_dual_modes(
        self,
        ctx_open: PregameContext,
        ctx_close: PregameContext,
        home_history_games: list[dict[str, Any]],
        away_history_games: list[dict[str, Any]],
    ) -> tuple[Layer2Adjustment, Layer2Adjustment]:
        """單遍共用歷史輪換檔案同時輸出嚴格隔離之 `(l2_open_t6h, l2_close_t30m)`（數學結果與獨立呼叫 100% 一致）."""
        home_fat = self.compute_team_fatigue(ctx_open.home_team, True, ctx_open.game_date_et, home_history_games)
        away_fat = self.compute_team_fatigue(ctx_open.away_team, False, ctx_open.game_date_et, away_history_games)
        home_built = self._build_team_player_profiles(ctx_open.home_team, home_history_games, ctx_open.game_utc)
        away_built = self._build_team_player_profiles(ctx_open.away_team, away_history_games, ctx_open.game_utc)

        h_open = self._score_lineup_from_profiles(ctx_open.home_lineup, LINEUP_MODE_OPEN_T6H, home_built)
        a_open = self._score_lineup_from_profiles(ctx_open.away_lineup, LINEUP_MODE_OPEN_T6H, away_built)
        h_close = self._score_lineup_from_profiles(ctx_close.home_lineup, LINEUP_MODE_CLOSE_T30M, home_built)
        a_close = self._score_lineup_from_profiles(ctx_close.away_lineup, LINEUP_MODE_CLOSE_T30M, away_built)

        return (
            self._assemble_adjustment(ctx_open, home_fat, away_fat, h_open, a_open),
            self._assemble_adjustment(ctx_close, home_fat, away_fat, h_close, a_close),
        )
