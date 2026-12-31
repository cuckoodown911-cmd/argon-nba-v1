"""Layer 1：純籃球對手修正效率評分、短半衰期聯盟總分基準解耦與 Four Factors 運氣回歸引擎.

Phase 1.5 升級規範：
- 100% 零莊家資訊、100% 嚴格時序 `< target_game_utc`。
- 解耦雙時間尺度：
  1. 球隊相對攻守效率 `ORtg_rel / DRtg_rel / Pace_rel`：採用 40 日半衰期 ＋ 較低 Ridge 收縮（由 `2023-24` 交叉驗證選取，預設 `ridge_eff = 4.0`），消除強弱隊分差過度壓縮。
  2. 聯盟整體得分與節奏基準（League Scoring & Pace Baseline）：採用 `11.0` 日短半衰期（10–14 日規範），快速跟貼季內吹罰尺度突變；並將季後賽／附加賽觀測還原至常規賽基準，避免跨期污染。
- Four Factors 籃球版 xG：`eFG%`（拆出進攻端與防守端三分短期運氣波動）、`TOV%`、`ORB%`、`FTr`。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Any

from argon_nba.schema import assert_no_market_fields


@dataclass(frozen=True)
class TeamFourFactors:
    """球隊每百回合與 Four Factors 衰減統計快照."""

    efg_pct: float
    x_efg_pct: float
    three_pt_luck_per100: float
    tov_pct: float
    orb_pct: float
    drb_pct: float
    ftr: float
    opp_efg_pct: float
    opp_x_efg_pct: float
    opp_tov_pct: float
    opp_ftr: float


@dataclass(frozen=True)
class TeamRatingSnapshot:
    """單支球隊於特定時間點（僅由 `< target_utc` 推導）之對手修正效率評分."""

    team: str
    ortg_adj: float          # 對手修正進攻效率（每 100 回合得分，錨定短半衰期聯盟基準）
    drtg_adj: float          # 對手修正防守效率（每 100 回合失分，愈低愈強）
    net_rtg_adj: float       # ortg_adj - drtg_adj
    pace_adj: float          # 對手修正 48 分鐘節奏
    weighted_games: float    # 有效衰減樣本場數
    four_factors: TeamFourFactors


@dataclass(frozen=True)
class Layer1Snapshot:
    """聯盟與 30 隊於特定預測時點之完整 Layer 1 狀態."""

    league_ortg: float             # 短半衰期（11 日）常規賽等效聯盟每百回合得分基準
    league_pace: float             # 短半衰期（11 日）常規賽等效聯盟 48 分鐘節奏基準
    league_ortg_long: float = 114.0
    league_pace_long: float = 99.5
    hca_per100: float = 2.3
    teams: dict[str, TeamRatingSnapshot] | None = None

    def get_team(self, team: str) -> TeamRatingSnapshot:
        tmap = self.teams or {}
        if team in tmap:
            return tmap[team]
        default_ff = TeamFourFactors(
            efg_pct=0.542,
            x_efg_pct=0.542,
            three_pt_luck_per100=0.0,
            tov_pct=0.135,
            orb_pct=0.245,
            drb_pct=0.755,
            ftr=0.250,
            opp_efg_pct=0.542,
            opp_x_efg_pct=0.542,
            opp_tov_pct=0.135,
            opp_ftr=0.250,
        )
        return TeamRatingSnapshot(
            team=team,
            ortg_adj=self.league_ortg,
            drtg_adj=self.league_ortg,
            net_rtg_adj=0.0,
            pace_adj=self.league_pace,
            weighted_games=0.0,
            four_factors=default_ff,
        )


@dataclass
class _ProcessedGameObs:
    """已完成運氣回歸預處理之單場純籃球觀測值."""

    game_utc: str
    day_ordinal: float
    season: int
    season_type: int
    home_team: str
    away_team: str
    neutral_site: bool
    poss: float
    pace_48: float
    home_ortg_raw: float
    away_ortg_raw: float
    home_ortg_xoff: float
    away_ortg_xoff: float
    home_ortg_xdef: float
    away_ortg_xdef: float
    home_ff_raw: tuple[float, float, float, float, float, float]
    away_ff_raw: tuple[float, float, float, float, float, float]


from functools import lru_cache


@lru_cache(maxsize=16384)
def _parse_utc_days(iso_utc: str) -> float:
    s = iso_utc.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    return dt.timestamp() / 86400.0


def estimate_possessions(box: dict[str, Any], opp_box: dict[str, Any]) -> float:
    """標準 NBA 回合數估算公式（平均攻守兩端回合）."""
    fga = float(box.get("fga", 0))
    oreb = float(box.get("oreb", 0))
    tov = float(box.get("tov", 0))
    fta = float(box.get("fta", 0))

    opp_fga = float(opp_box.get("fga", 0))
    opp_oreb = float(opp_box.get("oreb", 0))
    opp_tov = float(opp_box.get("tov", 0))
    opp_fta = float(opp_box.get("fta", 0))

    poss_a = fga - oreb + tov + 0.44 * fta
    poss_b = opp_fga - opp_oreb + opp_tov + 0.44 * opp_fta
    return max(65.0, 0.5 * (poss_a + poss_b))


def solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """純 Python 高斯消去法（含部分主元選取 Partial Pivoting），解對稱正定 Ridge 方程組."""
    n = len(rhs)
    if n == 0:
        return []
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot_row = col
        max_val = abs(a[col][col])
        for r in range(col + 1, n):
            val = abs(a[r][col])
            if val > max_val:
                max_val = val
                pivot_row = r
        if max_val < 1e-12:
            continue
        if pivot_row != col:
            a[col], a[pivot_row] = a[pivot_row], a[col]

        piv = a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] / piv
            if abs(factor) < 1e-15:
                continue
            row_col = a[col]
            row_r = a[r]
            for c in range(col, n + 1):
                row_r[c] -= factor * row_col[c]

    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        piv = a[r][r]
        if abs(piv) < 1e-12:
            x[r] = 0.0
            continue
        s = a[r][n]
        row_r = a[r]
        for c in range(r + 1, n):
            s -= row_r[c] * x[c]
        x[r] = s / piv
    return x


class Layer1EfficiencyEngine:
    """Layer 1 對手修正效率、短半衰期聯盟基準解耦與 Four Factors 運氣回歸引擎."""

    def __init__(
        self,
        half_life_days: float = 40.0,
        baseline_half_life_days: float = 11.0,
        season_carryover: float = 0.60,
        ridge_eff: float = 4.0,
        ridge_pace: float = 6.0,
        off_3pt_luck_reg: float = 0.35,
        def_3pt_luck_reg: float = 0.55,
        ft_luck_reg: float = 0.25,
    ) -> None:
        if not (15.0 <= half_life_days <= 90.0):
            raise ValueError("half_life_days 必須處於合理籃球衰減範圍")
        if not (5.0 <= baseline_half_life_days <= 25.0):
            raise ValueError("baseline_half_life_days 必須處於短半衰期範圍")
        self.half_life_days = half_life_days
        self.baseline_half_life_days = baseline_half_life_days
        self.season_carryover = season_carryover
        self.ridge_eff = ridge_eff
        self.ridge_pace = ridge_pace
        self.off_3pt_luck_reg = off_3pt_luck_reg
        self.def_3pt_luck_reg = def_3pt_luck_reg
        self.ft_luck_reg = ft_luck_reg

    def _preprocess_chronological(self, history_games: list[dict[str, Any]]) -> list[_ProcessedGameObs]:
        """嚴格按時間順序逐場推導賽前三分／罰球命中率期望，拆解每場短期投射運氣."""
        ordered = sorted(history_games, key=lambda g: (str(g["game_utc"]), str(g["game_id"])))

        team_3pm: dict[str, float] = {}
        team_3pa: dict[str, float] = {}
        opp_3pm: dict[str, float] = {}
        opp_3pa: dict[str, float] = {}
        team_ftm: dict[str, float] = {}
        team_fta: dict[str, float] = {}
        lg_3pm = 365.0
        lg_3pa = 1000.0
        lg_ftm = 780.0
        lg_fta = 1000.0

        processed: list[_ProcessedGameObs] = []

        for g in ordered:
            assert_no_market_fields(g)
            h_team = str(g["home_team"])
            a_team = str(g["away_team"])
            hbox = g["home_box"]
            abox = g["away_box"]

            poss = estimate_possessions(hbox, abox)
            ot_periods = int(g.get("ot_periods", 0) or 0)
            game_minutes = 48.0 + 5.0 * ot_periods
            pace_48 = poss * (48.0 / game_minutes)

            lg_3p_rate = lg_3pm / max(1.0, lg_3pa)
            lg_ft_rate = lg_ftm / max(1.0, lg_fta)

            h_3p_off = (team_3pm.get(h_team, 0.0) + 240.0 * lg_3p_rate) / (team_3pa.get(h_team, 0.0) + 240.0)
            a_3p_off = (team_3pm.get(a_team, 0.0) + 240.0 * lg_3p_rate) / (team_3pa.get(a_team, 0.0) + 240.0)
            h_3p_def = (opp_3pm.get(h_team, 0.0) + 650.0 * lg_3p_rate) / (opp_3pa.get(h_team, 0.0) + 650.0)
            a_3p_def = (opp_3pm.get(a_team, 0.0) + 650.0 * lg_3p_rate) / (opp_3pa.get(a_team, 0.0) + 650.0)

            exp_h_3p = 0.75 * h_3p_off + 0.25 * a_3p_def
            exp_a_3p = 0.75 * a_3p_off + 0.25 * h_3p_def

            h_ft_skill = (team_ftm.get(h_team, 0.0) + 150.0 * lg_ft_rate) / (team_fta.get(h_team, 0.0) + 150.0)
            a_ft_skill = (team_ftm.get(a_team, 0.0) + 150.0 * lg_ft_rate) / (team_fta.get(a_team, 0.0) + 150.0)

            h_pts = float(g["home_score"])
            a_pts = float(g["away_score"])

            h_tpm, h_tpa = float(hbox["tpm"]), float(hbox["tpa"])
            a_tpm, a_tpa = float(abox["tpm"]), float(abox["tpa"])
            h_ftm, h_fta = float(hbox["ftm"]), float(hbox["fta"])
            a_ftm, a_fta = float(abox["ftm"]), float(abox["fta"])

            h_3pt_luck_pts = 3.0 * (h_tpm - h_tpa * exp_h_3p)
            a_3pt_luck_pts = 3.0 * (a_tpm - a_tpa * exp_a_3p)
            h_ft_luck_pts = 1.0 * (h_ftm - h_fta * h_ft_skill)
            a_ft_luck_pts = 1.0 * (a_ftm - a_fta * a_ft_skill)

            h_pts_xoff = h_pts - self.off_3pt_luck_reg * h_3pt_luck_pts - self.ft_luck_reg * h_ft_luck_pts
            a_pts_xoff = a_pts - self.off_3pt_luck_reg * a_3pt_luck_pts - self.ft_luck_reg * a_ft_luck_pts

            h_pts_xdef = h_pts - self.def_3pt_luck_reg * h_3pt_luck_pts - self.ft_luck_reg * h_ft_luck_pts
            a_pts_xdef = a_pts - self.def_3pt_luck_reg * a_3pt_luck_pts - self.ft_luck_reg * a_ft_luck_pts

            def _calc_ff(
                box: dict[str, Any],
                opp_box: dict[str, Any],
                exp_3p: float,
                luck_3pt_pts: float,
            ) -> tuple[float, float, float, float, float, float]:
                fga = max(1.0, float(box["fga"]))
                fgm = float(box["fgm"])
                tpm = float(box["tpm"])
                tpa = float(box["tpa"])
                fta = float(box["fta"])
                tov = float(box["tov"])
                oreb = float(box["oreb"])
                opp_dreb = float(opp_box["dreb"])

                efg = (fgm + 0.5 * tpm) / fga
                reg_tpm = 0.5 * tpm + 0.5 * (tpa * exp_3p)
                two_pm = fgm - tpm
                x_efg = (two_pm + 1.5 * reg_tpm) / fga
                tov_pct = tov / max(1.0, fga + 0.44 * fta + tov)
                orb_pct = oreb / max(1.0, oreb + opp_dreb)
                ftr = fta / fga
                luck_100 = 100.0 * luck_3pt_pts / poss
                return (efg, x_efg, luck_100, tov_pct, orb_pct, ftr)

            h_ff = _calc_ff(hbox, abox, exp_h_3p, h_3pt_luck_pts)
            a_ff = _calc_ff(abox, hbox, exp_a_3p, a_3pt_luck_pts)

            processed.append(
                _ProcessedGameObs(
                    game_utc=str(g["game_utc"]),
                    day_ordinal=_parse_utc_days(str(g["game_utc"])),
                    season=int(g["season"]),
                    season_type=int(g.get("season_type", 2) or 2),
                    home_team=h_team,
                    away_team=a_team,
                    neutral_site=bool(g.get("neutral_site", False)),
                    poss=poss,
                    pace_48=pace_48,
                    home_ortg_raw=100.0 * h_pts / poss,
                    away_ortg_raw=100.0 * a_pts / poss,
                    home_ortg_xoff=100.0 * h_pts_xoff / poss,
                    away_ortg_xoff=100.0 * a_pts_xoff / poss,
                    home_ortg_xdef=100.0 * h_pts_xdef / poss,
                    away_ortg_xdef=100.0 * a_pts_xdef / poss,
                    home_ff_raw=h_ff,
                    away_ff_raw=a_ff,
                )
            )

            for tm, tpm_v, tpa_v, opp_tpm_v, opp_tpa_v, ftm_v, fta_v in (
                (h_team, h_tpm, h_tpa, a_tpm, a_tpa, h_ftm, h_fta),
                (a_team, a_tpm, a_tpa, h_tpm, h_tpa, a_ftm, a_fta),
            ):
                team_3pm[tm] = 0.992 * team_3pm.get(tm, 0.0) + tpm_v
                team_3pa[tm] = 0.992 * team_3pa.get(tm, 0.0) + tpa_v
                opp_3pm[tm] = 0.992 * opp_3pm.get(tm, 0.0) + opp_tpm_v
                opp_3pa[tm] = 0.992 * opp_3pa.get(tm, 0.0) + opp_tpa_v
                team_ftm[tm] = 0.992 * team_ftm.get(tm, 0.0) + ftm_v
                team_fta[tm] = 0.992 * team_fta.get(tm, 0.0) + fta_v

            lg_3pm = 0.9995 * lg_3pm + h_tpm + a_tpm
            lg_3pa = 0.9995 * lg_3pa + h_tpa + a_tpa
            lg_ftm = 0.9995 * lg_ftm + h_ftm + a_ftm
            lg_fta = 0.9995 * lg_fta + h_fta + a_fta

        return processed

    def build_snapshot(
        self,
        history_games: list[dict[str, Any]],
        target_game_utc: str,
        target_season: int,
    ) -> Layer1Snapshot:
        """僅利用 `< target_game_utc` 之純籃球賽事求解全域對手修正效率與短半衰期聯盟基準."""
        strict_past = [g for g in history_games if str(g["game_utc"]) < target_game_utc]
        obs_list = self._preprocess_chronological(strict_past)
        return self._solve_from_obs(obs_list, target_game_utc, target_season)

    @staticmethod
    def _regime_to_regular_offset(season_type: int) -> tuple[float, float]:
        """將季後賽／附加賽觀測還原至常規賽等效尺度之歷史先驗偏移 `(pace_add, ortg_add)`."""
        if season_type == 3:
            return 3.40, 1.65
        if season_type == 5:
            return 0.80, 1.85
        return 0.0, 0.0

    def _solve_from_obs(
        self,
        obs_list: list[_ProcessedGameObs],
        target_game_utc: str,
        target_season: int,
    ) -> Layer1Snapshot:
        if not obs_list:
            return Layer1Snapshot(
                league_ortg=114.0,
                league_pace=99.5,
                league_ortg_long=114.0,
                league_pace_long=99.5,
                hca_per100=2.3,
                teams={},
            )

        target_day = _parse_utc_days(target_game_utc)
        ln2_long = math.log(2.0) / self.half_life_days
        ln2_short = math.log(2.0) / self.baseline_half_life_days

        teams_set: set[str] = set()
        weights: list[float] = []
        w_long_sum = 0.0
        ortg_long_sum = 0.0
        pace_long_sum = 0.0
        hca_diff_w_sum = 0.0
        hca_w_sum = 0.0

        # 短半衰期（10–14 日）常規賽聯盟整體得分與節奏基準（快速追蹤季內吹罰尺度漂移）
        w_short_sum = 0.0
        ortg_short_sum = 0.0
        pace_short_sum = 0.0

        for ob in obs_list:
            dt_days = max(0.0, target_day - ob.day_ordinal)
            season_gap = max(0, target_season - ob.season)
            w = math.exp(-ln2_long * dt_days) * (self.season_carryover ** season_gap)
            weights.append(w)

            pace_add, ortg_add = self._regime_to_regular_offset(ob.season_type)
            reg_eq_ortg = 0.5 * (ob.home_ortg_raw + ob.away_ortg_raw) + ortg_add
            reg_eq_pace = ob.pace_48 + pace_add

            if w >= 1e-6:
                teams_set.add(ob.home_team)
                teams_set.add(ob.away_team)
                w_long_sum += w
                ortg_long_sum += w * reg_eq_ortg
                pace_long_sum += w * reg_eq_pace
                if not ob.neutral_site:
                    hca_w_sum += w
                    hca_diff_w_sum += w * (ob.home_ortg_raw - ob.away_ortg_raw)

            # 短半衰期基準優先由常規賽直接觀測構成（跨季僅保留 0.25 輕微銜接以便開季 10 日即完成收斂）
            w_s = math.exp(-ln2_short * dt_days) * (0.25 ** season_gap)
            if ob.season_type != 2:
                w_s *= 0.35
            if w_s >= 1e-6:
                w_short_sum += w_s
                ortg_short_sum += w_s * reg_eq_ortg
                pace_short_sum += w_s * reg_eq_pace

        if w_long_sum <= 1e-9 or not teams_set:
            return Layer1Snapshot(
                league_ortg=114.0,
                league_pace=99.5,
                league_ortg_long=114.0,
                league_pace_long=99.5,
                hca_per100=2.3,
                teams={},
            )

        league_ortg_long = ortg_long_sum / w_long_sum
        league_pace_long = pace_long_sum / w_long_sum

        # 以 5.0 場有效先驗平滑短半衰期基準，兼顧開季首週穩定度與季中快速反應
        prior_short = 5.0
        league_ortg_short = (ortg_short_sum + prior_short * league_ortg_long) / (w_short_sum + prior_short)
        league_pace_short = (pace_short_sum + prior_short * league_pace_long) / (w_short_sum + prior_short)

        hca_per100 = (hca_diff_w_sum + 50.0 * 2.3) / (hca_w_sum + 50.0)
        hca_per100 = max(0.8, min(4.5, hca_per100))

        teams_sorted = sorted(teams_set)
        n = len(teams_sorted)
        t_idx = {t: i for i, t in enumerate(teams_sorted)}

        dim = 2 * n
        mat_eff = [[0.0] * dim for _ in range(dim)]
        rhs_eff = [0.0] * dim
        for i in range(dim):
            mat_eff[i][i] = self.ridge_eff

        mat_pace = [[0.0] * n for _ in range(n)]
        rhs_pace = [0.0] * n
        for i in range(n):
            mat_pace[i][i] = self.ridge_pace

        team_w_games = [0.0] * n
        ff_acc = [[0.0] * 11 for _ in range(n)]

        for ob, w in zip(obs_list, weights):
            if w < 1e-6:
                continue
            hi = t_idx[ob.home_team]
            ai = t_idx[ob.away_team]
            loc = 0.0 if ob.neutral_site else 0.5 * hca_per100
            pace_add, ortg_add = self._regime_to_regular_offset(ob.season_type)

            team_w_games[hi] += w
            team_w_games[ai] += w

            res_h_off = (ob.home_ortg_xoff + ortg_add) - (league_ortg_long + loc)
            res_a_def = (ob.home_ortg_xdef + ortg_add) - (league_ortg_long + loc)
            mat_eff[hi][hi] += w
            mat_eff[n + ai][n + ai] += w
            mat_eff[hi][n + ai] -= w
            mat_eff[n + ai][hi] -= w
            rhs_eff[hi] += w * res_h_off
            rhs_eff[n + ai] -= w * res_a_def

            res_a_off = (ob.away_ortg_xoff + ortg_add) - (league_ortg_long - loc)
            res_h_def = (ob.away_ortg_xdef + ortg_add) - (league_ortg_long - loc)
            mat_eff[ai][ai] += w
            mat_eff[n + hi][n + hi] += w
            mat_eff[ai][n + hi] -= w
            mat_eff[n + hi][ai] -= w
            rhs_eff[ai] += w * res_a_off
            rhs_eff[n + hi] -= w * res_h_def

            res_pace = (ob.pace_48 + pace_add) - league_pace_long
            mat_pace[hi][hi] += w
            mat_pace[ai][ai] += w
            mat_pace[hi][ai] += w
            mat_pace[ai][hi] += w
            rhs_pace[hi] += w * res_pace
            rhs_pace[ai] += w * res_pace

            h_efg, h_xefg, h_luck, h_tov, h_orb, h_ftr = ob.home_ff_raw
            a_efg, a_xefg, a_luck, a_tov, a_orb, a_ftr = ob.away_ff_raw

            for idx_self, self_ff, opp_ff in (
                (hi, (h_efg, h_xefg, h_luck, h_tov, h_orb, h_ftr), (a_efg, a_xefg, a_luck, a_tov, a_orb, a_ftr)),
                (ai, (a_efg, a_xefg, a_luck, a_tov, a_orb, a_ftr), (h_efg, h_xefg, h_luck, h_tov, h_orb, h_ftr)),
            ):
                acc = ff_acc[idx_self]
                acc[0] += w * self_ff[0]
                acc[1] += w * self_ff[1]
                acc[2] += w * self_ff[2]
                acc[3] += w * self_ff[3]
                acc[4] += w * self_ff[4]
                acc[5] += w * (1.0 - opp_ff[4])
                acc[6] += w * self_ff[5]
                acc[7] += w * opp_ff[0]
                acc[8] += w * opp_ff[1]
                acc[9] += w * opp_ff[3]
                acc[10] += w * opp_ff[5]

        theta_eff = solve_linear_system(mat_eff, rhs_eff)
        theta_pace = solve_linear_system(mat_pace, rhs_pace)

        mean_o = sum(theta_eff[:n]) / n
        mean_d = sum(theta_eff[n:]) / n
        mean_p = sum(theta_pace) / n

        team_map: dict[str, TeamRatingSnapshot] = {}
        prior_w = 4.0
        for i, tm in enumerate(teams_sorted):
            o_val = theta_eff[i] - mean_o
            d_val = theta_eff[n + i] - mean_d
            p_val = theta_pace[i] - mean_p
            wg = team_w_games[i]
            acc = ff_acc[i]

            ff = TeamFourFactors(
                efg_pct=(acc[0] + prior_w * 0.542) / (wg + prior_w),
                x_efg_pct=(acc[1] + prior_w * 0.542) / (wg + prior_w),
                three_pt_luck_per100=acc[2] / max(1.0, wg + prior_w),
                tov_pct=(acc[3] + prior_w * 0.135) / (wg + prior_w),
                orb_pct=(acc[4] + prior_w * 0.245) / (wg + prior_w),
                drb_pct=(acc[5] + prior_w * 0.755) / (wg + prior_w),
                ftr=(acc[6] + prior_w * 0.250) / (wg + prior_w),
                opp_efg_pct=(acc[7] + prior_w * 0.542) / (wg + prior_w),
                opp_x_efg_pct=(acc[8] + prior_w * 0.542) / (wg + prior_w),
                opp_tov_pct=(acc[9] + prior_w * 0.135) / (wg + prior_w),
                opp_ftr=(acc[10] + prior_w * 0.250) / (wg + prior_w),
            )
            # 錨定於短半衰期聯盟基準，而相對差值 (ortg_adj - league_ortg) = o_val 維持 40 日穩定評估
            ortg_adj = league_ortg_short + o_val
            drtg_adj = league_ortg_short - d_val
            team_map[tm] = TeamRatingSnapshot(
                team=tm,
                ortg_adj=ortg_adj,
                drtg_adj=drtg_adj,
                net_rtg_adj=ortg_adj - drtg_adj,
                pace_adj=league_pace_short + p_val,
                weighted_games=wg,
                four_factors=ff,
            )

        return Layer1Snapshot(
            league_ortg=league_ortg_short,
            league_pace=league_pace_short,
            league_ortg_long=league_ortg_long,
            league_pace_long=league_pace_long,
            hca_per100=hca_per100,
            teams=team_map,
        )
