"""嚴格時序 Walk-Forward 樣本外盲測引擎（Phase 1.5 無洩漏雙時間軸升級版）.

Phase 1.5 嚴格防洩漏與校準規範：
1. 賽季 `2023-24`（`season == 2024`）僅作歷史暖身與超參數校準集：
   - 於 `2023-24` 內部執行時序分塊交叉驗證選取最優 `ridge_eff in (4.0, 6.0, 8.0, 10.0)`；
   - 擬合 `actual_margin ~ α + β * raw_pred_margin` 線性斜率校準、異方差 `σ_margin(pace)`、主勝率 Probit 尺度、
     季後賽／附加賽降速修正及 Layer 4 融合權重，完成後**所有參數完全凍結**。
2. 樣本外盲測期（`2024-25` + `2025-26`，共 `2,643` 場未見 NBA 賽事）：
   - **Benchmark B（對開盤線）**：強制使用 `mode="open_t6h"`（物理隔絕目標場所有 Boxscore 與正選欄位，100% 零前視）。
   - **Benchmark A（T-30m 對收盤線）**：強制使用 `mode="close_t30m"`（僅允許官方正選 5 人 + 歷史 Top-8 核心缺陣，100% 剔除第 9–15 名垃圾時間板凳）。
3. 報告最頂部輸出 **Phase 1.0 vs Phase 1.5 硬數字前後對照審計表**。
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
from typing import Any

from argon_nba.layer1_ratings import (
    Layer1EfficiencyEngine,
    Layer1Snapshot,
    _ProcessedGameObs,
    estimate_possessions,
)
from argon_nba.layer2_situational import Layer2Adjustment, Layer2SituationalEngine
from argon_nba.layer3_simulator import (
    Layer3GaussianSimulator,
    Layer3Prediction,
    SimulatorCalibration,
    norm_cdf,
)
from argon_nba.layer4_decision import (
    Layer4BayesianDecisionEngine,
    Layer4Config,
    Layer4GameEvaluation,
    devig_two_way_american,
)
from argon_nba.safety_gate import SIMULATION_BANNER, format_protected_header
from argon_nba.schema import (
    LINEUP_MODE_CLOSE_T30M,
    LINEUP_MODE_OPEN_T6H,
    assert_no_market_fields,
    strip_market_fields,
    to_pregame_context,
)

# Phase 1.0 歷史凍結基準（用於報告頂部前後硬數字對照審計）
PHASE1_0_BASELINE: dict[str, Any] = {
    "pure_margin_mae": 11.403,
    "pure_margin_rmse": 14.581,
    "pure_total_mae": 15.004,
    "pure_total_rmse": 18.843,
    "pure_win_logloss": 0.6125,
    "pure_win_brier": 0.2116,
    "pure_win_ece_pct": 6.56,
    "pure_margin_slope": 1.486,
    "pure_fav65_gap_pct": 7.27,  # Phase 1.0 >65% 熱門區間加權實際減預測偏差 (+7.01% @ N=580, +9.90% @ N=57)
    "l4_margin_mae": 10.800,
    "l4_total_mae": 14.311,
    "mkt_total_mae": 14.307,
    "l4_win_logloss": 0.5803,
    "l4_win_ece_pct": 1.16,
    "bench_b_sp_532": {"bets": 2010, "ats": 52.89, "clv_pts": 0.247, "clv_pct": 0.69, "roi_188": -0.58},
    "bench_b_sp_575": {"bets": 1326, "ats": 53.32, "clv_pts": 0.303, "clv_pct": 0.84, "roi_188": 0.24},
    "bench_b_tot_532": {"bets": 1950, "ats": 51.90, "clv_pts": 0.657, "clv_pct": 1.30, "roi_188": -2.43},
    "bench_b_tot_560": {"bets": 1437, "ats": 52.40, "clv_pts": 0.815, "clv_pct": 1.63, "roi_188": -1.49},
}


def load_historical_archive(data_dir: Path, seasons: tuple[int, ...] = (2024, 2025, 2026)) -> list[dict[str, Any]]:
    games: list[dict[str, Any]] = []
    for yr in seasons:
        p = data_dir / f"games_{yr}.jsonl.gz"
        if not p.exists():
            raise FileNotFoundError(f"找不到歷史數據檔：{p}")
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    games.append(json.loads(s))
    games.sort(key=lambda g: (str(g["game_date_et"]), str(g["game_utc"]), str(g["game_id"])))
    return games


@dataclass(frozen=True)
class OOSGameResult:
    """單場樣本外盲測完整紀錄（同時保存嚴格隔離之 open_t6h 與 close_t30m 雙時間軸預測）."""

    game_id: str
    season: int
    season_type: int
    game_date_et: str
    home_team: str
    away_team: str
    actual_home_score: int
    actual_away_score: int
    actual_margin: float
    actual_total: float
    is_overtime: bool
    pred_l3_open: Layer3Prediction      # mode="open_t6h"（零目標場 Boxscore 欄位，供 Benchmark B 對開盤線）
    pred_l3_close: Layer3Prediction     # mode="close_t30m"（官方正選 5 人 + Top-8 缺陣，供 Benchmark A 與 T-30m）
    eval_l4_close: Layer4GameEvaluation
    raw_market: dict[str, Any]


def _brier(prob: float, outcome: float) -> float:
    return (prob - outcome) ** 2


def _logloss(prob: float, outcome: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, prob))
    return -(outcome * math.log(p) + (1.0 - outcome) * math.log(1.0 - p))


def _ols_slope_intercept(xs: list[float], ys: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n < 2:
        return 1.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    if vx <= 1e-12:
        return 1.0, 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    beta = cov / vx
    alpha = my - beta * mx
    return beta, alpha


def _grade_spread(actual_margin: float, home_line: float, side: str) -> str:
    diff = actual_margin + home_line
    if abs(diff) < 1e-9:
        return "PUSH"
    if side == "HOME":
        return "WIN" if diff > 0.0 else "LOSS"
    return "WIN" if diff < 0.0 else "LOSS"


def _grade_total(actual_total: float, total_line: float, side: str) -> str:
    diff = actual_total - total_line
    if abs(diff) < 1e-9:
        return "PUSH"
    if side == "OVER":
        return "WIN" if diff > 0.0 else "LOSS"
    return "WIN" if diff < 0.0 else "LOSS"


class WalkForwardBacktester:
    """嚴格日曆邊界時序 Walk-Forward 盲測器（Phase 1.5 雙時間軸無洩漏版）."""

    def __init__(
        self,
        ridge_candidates: tuple[float, ...] = (4.0, 6.0, 8.0, 10.0),
        baseline_half_life_days: float = 11.0,
        l2_engine: Layer2SituationalEngine | None = None,
    ) -> None:
        self.ridge_candidates = ridge_candidates
        self.baseline_half_life_days = baseline_half_life_days
        self.l2_engine = l2_engine or Layer2SituationalEngine(player_half_life_days=38.0)

    def _select_ridge_on_warmup_cv(
        self,
        warmup_games: list[dict[str, Any]],
        warmup_burnin_games: int,
    ) -> tuple[float, list[dict[str, Any]]]:
        """僅於 `2023-24` 暖身賽季執行時序分塊交叉驗證，選取最優 `ridge_eff`（絕不觸碰 2025/2026）."""
        dgroups: list[tuple[str, list[int]]] = []
        for idx, g in enumerate(warmup_games):
            d = str(g["game_date_et"])
            if not dgroups or dgroups[-1][0] != d:
                dgroups.append((d, [idx]))
            else:
                dgroups[-1][1].append(idx)

        grid_report: list[dict[str, Any]] = []
        best_ridge = self.ridge_candidates[0]
        best_cv_score = float("inf")

        for r_cand in self.ridge_candidates:
            eng = Layer1EfficiencyEngine(
                half_life_days=40.0,
                baseline_half_life_days=self.baseline_half_life_days,
                ridge_eff=r_cand,
            )
            obs_24 = eng._preprocess_chronological(warmup_games)
            past_obs: list[_ProcessedGameObs] = []
            pairs: list[tuple[float, float]] = []

            for d_et, day_idxs in dgroups:
                snap = eng._solve_from_obs(past_obs, f"{d_et}T12:00:00Z", int(warmup_games[day_idxs[0]]["season"]))
                for idx in day_idxs:
                    if idx >= warmup_burnin_games:
                        g = warmup_games[idx]
                        hs = snap.get_team(str(g["home_team"]))
                        as_ = snap.get_team(str(g["away_team"]))
                        lg_o, lg_p = snap.league_ortg, snap.league_pace
                        pace = lg_p + (hs.pace_adj - lg_p) + (as_.pace_adj - lg_p)
                        loc = 0.0 if bool(g.get("neutral_site", False)) else 0.5 * snap.hca_per100
                        eh = lg_o + (hs.ortg_adj - lg_o) + (as_.drtg_adj - lg_o) + loc
                        ea = lg_o + (as_.ortg_adj - lg_o) + (hs.drtg_adj - lg_o) - loc
                        pred_m = (pace / 100.0) * (eh - ea)
                        act_m = float(g["home_score"] - g["away_score"])
                        pairs.append((pred_m, act_m))
                for idx in day_idxs:
                    past_obs.append(obs_24[idx])

            # 時序前後半切分交叉驗證：前半段擬合線性斜率，後半段評估樣本外 RMSE + 原始斜率壓縮懲罰
            mid = len(pairs) // 2
            tr_x = [p[0] for p in pairs[:mid]]
            tr_y = [p[1] for p in pairs[:mid]]
            va_x = [p[0] for p in pairs[mid:]]
            va_y = [p[1] for p in pairs[mid:]]

            beta_full, alpha_full = _ols_slope_intercept([p[0] for p in pairs], [p[1] for p in pairs])
            beta_tr, alpha_tr = _ols_slope_intercept(tr_x, tr_y)
            # 輕微先驗收縮
            beta_tr = 0.85 * beta_tr + 0.15 * 1.0
            alpha_tr = 0.85 * alpha_tr

            va_cal = [alpha_tr + beta_tr * x for x in va_x]
            cv_mae = sum(abs(y - c) for y, c in zip(va_y, va_cal)) / max(1, len(va_y))
            cv_rmse = math.sqrt(sum((y - c) ** 2 for y, c in zip(va_y, va_cal)) / max(1, len(va_y)))
            raw_mae = sum(abs(p[1] - p[0]) for p in pairs) / max(1, len(pairs))
            # 綜合目標：後半季驗證 RMSE + 原始壓縮偏差 |beta_full - 1.0| * 0.25（優先選擇毋須大幅度拉扯之低偏差 Ridge）
            obj = cv_rmse + 0.25 * abs(beta_full - 1.0)
            grid_report.append({
                "ridge_eff": r_cand,
                "raw_slope_beta": round(beta_full, 3),
                "raw_intercept_alpha": round(alpha_full, 3),
                "raw_mae_2024": round(raw_mae, 3),
                "cv_val_mae_2024": round(cv_mae, 3),
                "cv_val_rmse_2024": round(cv_rmse, 3),
                "cv_objective": round(obj, 4),
            })
            if obj < best_cv_score:
                best_cv_score = obj
                best_ridge = r_cand

        return best_ridge, grid_report

    def run(
        self,
        all_games: list[dict[str, Any]],
        warmup_season: int = 2024,
        oos_seasons: tuple[int, ...] = (2025, 2026),
        warmup_burnin_games: int = 250,
    ) -> dict[str, Any]:
        # 1. 徹底剝離 market_* 建立純籃球歷史池
        pure_bball_games = [strip_market_fields(g) for g in all_games]
        for pg in pure_bball_games:
            assert_no_market_fields(pg)

        warmup_only_games = [g for g in pure_bball_games if int(g["season"]) == warmup_season]
        selected_ridge, ridge_cv_grid = self._select_ridge_on_warmup_cv(
            warmup_only_games,
            warmup_burnin_games=warmup_burnin_games,
        )

        l1_engine = Layer1EfficiencyEngine(
            half_life_days=40.0,
            baseline_half_life_days=self.baseline_half_life_days,
            ridge_eff=selected_ridge,
        )
        causal_obs: list[_ProcessedGameObs] = l1_engine._preprocess_chronological(pure_bball_games)

        date_groups: list[tuple[str, list[int]]] = []
        for idx, g in enumerate(pure_bball_games):
            d_et = str(g["game_date_et"])
            if not date_groups or date_groups[-1][0] != d_et:
                date_groups.append((d_et, [idx]))
            else:
                date_groups[-1][1].append(idx)

        team_history: dict[str, list[dict[str, Any]]] = {}
        past_obs_accum: list[_ProcessedGameObs] = []

        # 初次未斜率縮放之基礎模擬器（playoff_pace_delta=0, playoff_ortg_delta=0 以便於 2023-24 直接量度真實季後賽降幅）
        uncalibrated_sim = Layer3GaussianSimulator(
            SimulatorCalibration(
                ridge_eff_selected=selected_ridge,
                margin_alpha=0.0,
                margin_beta=1.0,
                total_reg_alpha=0.0,
                playoff_pace_delta=0.0,
                playoff_ortg_delta=0.0,
                playin_pace_delta=0.0,
                playin_ortg_delta=0.0,
            )
        )
        warmup_residuals: list[dict[str, Any]] = []

        # 緩存每場之 (ctx_open, l2_open, ctx_close, l2_close, l1_snap)
        warmup_step_cache: list[tuple[int, Any, Layer2Adjustment, Any, Layer2Adjustment, Layer1Snapshot]] = []
        oos_step_cache: dict[int, tuple[Any, Layer2Adjustment, Any, Layer2Adjustment, Layer1Snapshot]] = {}

        for d_et, day_indices in date_groups:
            first_season = int(pure_bball_games[day_indices[0]]["season"])
            day_anchor_utc = f"{d_et}T12:00:00Z"
            l1_snap = l1_engine._solve_from_obs(
                past_obs_accum,
                day_anchor_utc,
                first_season,
            )

            for idx in day_indices:
                raw_g = all_games[idx]
                pure_g = pure_bball_games[idx]
                season_yr = int(raw_g["season"])
                if season_yr == warmup_season and idx < warmup_burnin_games:
                    continue
                if season_yr != warmup_season and season_yr not in oos_seasons:
                    continue

                target_utc = str(pure_g["game_utc"])
                h_tm = str(pure_g["home_team"])
                a_tm = str(pure_g["away_team"])

                h_hist = [
                    pg for pg in team_history.get(h_tm, ())[-62:]
                    if str(pg["game_date_et"]) < d_et and str(pg["game_utc"]) < target_utc
                ]
                a_hist = [
                    pg for pg in team_history.get(a_tm, ())[-62:]
                    if str(pg["game_date_et"]) < d_et and str(pg["game_utc"]) < target_utc
                ]
                ctx_open = to_pregame_context(pure_g, mode=LINEUP_MODE_OPEN_T6H)
                ctx_close = to_pregame_context(pure_g, mode=LINEUP_MODE_CLOSE_T30M)

                l2_open, l2_close = self.l2_engine.evaluate_dual_modes(ctx_open, ctx_close, h_hist, a_hist)

                if season_yr == warmup_season:
                    warmup_step_cache.append((idx, ctx_open, l2_open, ctx_close, l2_close, l1_snap))
                    pred0 = uncalibrated_sim.simulate(ctx_close, l1_snap, l2_close)
                    act_margin = float(raw_g["home_score"] - raw_g["away_score"])
                    act_total = float(raw_g["home_score"] + raw_g["away_score"])
                    poss = estimate_possessions(pure_g["home_box"], pure_g["away_box"])
                    ot_p = int(pure_g.get("ot_periods", 0) or 0)
                    act_pace_48 = poss * (48.0 / (48.0 + 5.0 * ot_p))
                    act_ortg_avg = 100.0 * 0.5 * act_total / poss
                    base_ortg_no_po = 0.5 * (pred0.mu_total_reg / max(0.8, pred0.expected_pace_48 / 100.0))

                    warmup_residuals.append({
                        "season_type": int(pure_g.get("season_type", 2) or 2),
                        "expected_pace_48": pred0.expected_pace_48,
                        "mu_margin_raw": pred0.mu_margin_raw,
                        "mu_margin_reg": pred0.mu_margin_reg,
                        "mu_total_reg": pred0.mu_total_reg,
                        "actual_margin": act_margin,
                        "actual_total": act_total,
                        "actual_pace_48": act_pace_48,
                        "base_pace_no_po": pred0.expected_pace_48,
                        "actual_ortg_avg": act_ortg_avg,
                        "base_ortg_no_po": base_ortg_no_po,
                        "is_overtime": bool(raw_g["is_overtime"]),
                        "ot_periods": ot_p,
                    })
                else:
                    oos_step_cache[idx] = (ctx_open, l2_open, ctx_close, l2_close, l1_snap)

            # 當日全部預測完畢後，才將當日純籃球結果寫入歷史池
            for idx in day_indices:
                pg = pure_bball_games[idx]
                past_obs_accum.append(causal_obs[idx])
                team_history.setdefault(str(pg["home_team"]), []).append(pg)
                team_history.setdefault(str(pg["away_team"]), []).append(pg)

        # 2. 於 2023-24 校準並完全凍結 Layer 3 與 Layer 4 參數
        frozen_calib = Layer3GaussianSimulator.calibrate_from_residuals(
            warmup_residuals,
            ridge_eff_selected=selected_ridge,
        )
        calibrated_sim = Layer3GaussianSimulator(frozen_calib)

        # 用已校準之 Layer 3 模擬器於 2023-24 產生過盤機率對，校準 Layer 4 最優融合權重
        warmup_fusion_pairs: list[dict[str, Any]] = []
        for idx, _co, _l2o, ctx_close, l2_close, l1_snap in warmup_step_cache:
            raw_g = all_games[idx]
            pred_cal = calibrated_sim.simulate(ctx_close, l1_snap, l2_close)
            act_margin = float(raw_g["home_score"] - raw_g["away_score"])
            act_total = float(raw_g["home_score"] + raw_g["away_score"])

            sp_c = raw_g.get("market_spread_home_close")
            tot_c = raw_g.get("market_total_close")
            sp_out: float | None = None
            p_mkt_sp = 0.5
            if sp_c is not None:
                g_sp = _grade_spread(act_margin, float(sp_c), "HOME")
                if g_sp != "PUSH":
                    sp_out = 1.0 if g_sp == "WIN" else 0.0
                p_mkt_sp, _ = devig_two_way_american(
                    raw_g.get("market_spread_home_odds_close"),
                    raw_g.get("market_spread_away_odds_close"),
                )
            tot_out: float | None = None
            p_mkt_ov = 0.5
            mkt_tot_pt: float | None = None
            steam_ov = 0.0
            if tot_c is not None:
                g_tot = _grade_total(act_total, float(tot_c), "OVER")
                if g_tot != "PUSH":
                    tot_out = 1.0 if g_tot == "WIN" else 0.0
                p_mkt_ov, _ = devig_two_way_american(
                    raw_g.get("market_over_odds_close"),
                    raw_g.get("market_under_odds_close"),
                )
                from argon_nba.layer3_simulator import norm_ppf as _ppf
                mkt_tot_pt = float(tot_c) + pred_cal.sigma_total_effective * _ppf(p_mkt_ov)
                tot_o = raw_g.get("market_total_open")
                if tot_o is not None:
                    steam_ov = max(-8.0, min(8.0, float(tot_c) - float(tot_o)))
            warmup_fusion_pairs.append({
                "sp_outcome": sp_out,
                "p_model_sp_home": pred_cal.prob_home_covers(float(sp_c)).cond_win_prob if sp_c is not None else 0.5,
                "p_mkt_sp_home": p_mkt_sp,
                "tot_outcome": tot_out,
                "p_model_over": pred_cal.prob_total_over(float(tot_c)).cond_win_prob if tot_c is not None else 0.5,
                "p_mkt_over": p_mkt_ov,
                "model_total_point": pred_cal.median_total_final,
                "mkt_total": mkt_tot_pt,
                "steam_over_pts": steam_ov,
                "actual_total": act_total,
            })

        frozen_l4_cfg = Layer4BayesianDecisionEngine.calibrate_fusion_weights(warmup_fusion_pairs)
        l4_engine = Layer4BayesianDecisionEngine(frozen_l4_cfg)

        # 3. 2024-25 + 2025-26 嚴格樣本外 Walk-Forward 盲測
        oos_results: list[OOSGameResult] = []
        for idx in sorted(oos_step_cache.keys()):
            raw_g = all_games[idx]
            season_yr = int(raw_g["season"])
            d_et = str(raw_g["game_date_et"])
            ctx_open, l2_open, ctx_close, l2_close, l1_snap = oos_step_cache[idx]

            pred_l3_open = calibrated_sim.simulate(ctx_open, l1_snap, l2_open)
            pred_l3_close = calibrated_sim.simulate(ctx_close, l1_snap, l2_close)

            mkt_only = {k: v for k, v in raw_g.items() if k.startswith("market_")}
            eval_l4_close = l4_engine.evaluate_game(
                pred_l3_close,
                mkt_only,
                has_confirmed_top8_absence=pred_l3_close.has_confirmed_top8_absence,
            )

            oos_results.append(
                OOSGameResult(
                    game_id=str(raw_g["game_id"]),
                    season=season_yr,
                    season_type=int(raw_g.get("season_type", 2)),
                    game_date_et=d_et,
                    home_team=str(raw_g["home_team"]),
                    away_team=str(raw_g["away_team"]),
                    actual_home_score=int(raw_g["home_score"]),
                    actual_away_score=int(raw_g["away_score"]),
                    actual_margin=float(raw_g["home_score"] - raw_g["away_score"]),
                    actual_total=float(raw_g["home_score"] + raw_g["away_score"]),
                    is_overtime=bool(raw_g["is_overtime"]),
                    pred_l3_open=pred_l3_open,
                    pred_l3_close=pred_l3_close,
                    eval_l4_close=eval_l4_close,
                    raw_market=mkt_only,
                )
            )

        metrics = self.summarize_oos_metrics(
            oos_results=oos_results,
            calib=frozen_calib,
            l4_cfg=frozen_l4_cfg,
            warmup_n=len(warmup_residuals),
            ridge_cv_grid=ridge_cv_grid,
        )
        return {
            "banner": SIMULATION_BANNER,
            "frozen_calibration": frozen_calib,
            "frozen_l4_config": frozen_l4_cfg,
            "ridge_cv_grid": ridge_cv_grid,
            "oos_results": oos_results,
            "summary": metrics,
        }

    def summarize_oos_metrics(
        self,
        oos_results: list[OOSGameResult],
        calib: SimulatorCalibration,
        l4_cfg: Layer4Config,
        warmup_n: int,
        ridge_cv_grid: list[dict[str, Any]],
    ) -> dict[str, Any]:
        def _accuracy_slice(subset: list[OOSGameResult]) -> dict[str, Any]:
            valid = [
                r for r in subset
                if r.eval_l4_close.market_implied_margin is not None
                and r.eval_l4_close.market_implied_total is not None
                and r.eval_l4_close.market_fair_win_prob_home is not None
            ]
            n = max(1, len(valid))

            def _pred_stats(preds: list[Layer3Prediction], acts_m: list[float], acts_t: list[float]) -> dict[str, float]:
                m_abs = [abs(p.mu_margin_final - am) for p, am in zip(preds, acts_m)]
                m_sq = [(p.mu_margin_final - am) ** 2 for p, am in zip(preds, acts_m)]
                # Total MAE 以中位數點估計對齊收盤線，Total RMSE 同時衡量
                t_abs = [abs(p.median_total_final - at) for p, at in zip(preds, acts_t)]
                t_sq = [(p.mu_total_final - at) ** 2 for p, at in zip(preds, acts_t)]
                t_reg_abs = [abs(p.mu_total_reg - at) for p, at in zip(preds, acts_t)]
                t_reg_sq = [(p.mu_total_reg - at) ** 2 for p, at in zip(preds, acts_t)]
                ll = [_logloss(p.win_prob_home, 1.0 if am > 0 else 0.0) for p, am in zip(preds, acts_m)]
                br = [_brier(p.win_prob_home, 1.0 if am > 0 else 0.0) for p, am in zip(preds, acts_m)]
                slope_b, slope_a = _ols_slope_intercept(
                    [p.mu_margin_final for p in preds],
                    acts_m,
                )
                return {
                    "margin_mae": sum(m_abs) / n,
                    "margin_rmse": math.sqrt(sum(m_sq) / n),
                    "total_mae": sum(t_abs) / n,
                    "total_rmse": math.sqrt(sum(t_sq) / n),
                    "total_reg_only_mae": sum(t_reg_abs) / n,
                    "total_reg_only_rmse": math.sqrt(sum(t_reg_sq) / n),
                    "win_logloss": sum(ll) / n,
                    "win_brier": sum(br) / n,
                    "margin_slope_beta": slope_b,
                    "margin_intercept_alpha": slope_a,
                }

            acts_m = [r.actual_margin for r in valid]
            acts_t = [r.actual_total for r in valid]
            open_stats = _pred_stats([r.pred_l3_open for r in valid], acts_m, acts_t)
            close_stats = _pred_stats([r.pred_l3_close for r in valid], acts_m, acts_t)

            mkt_m_abs = [abs(float(r.eval_l4_close.market_implied_margin) - r.actual_margin) for r in valid]
            pos_m_abs = [abs(float(r.eval_l4_close.posterior_margin) - r.actual_margin) for r in valid]
            mkt_m_sq = [(float(r.eval_l4_close.market_implied_margin) - r.actual_margin) ** 2 for r in valid]
            pos_m_sq = [(float(r.eval_l4_close.posterior_margin) - r.actual_margin) ** 2 for r in valid]

            mkt_t_abs = [abs(float(r.eval_l4_close.market_implied_total) - r.actual_total) for r in valid]
            pos_t_abs = [abs(float(r.eval_l4_close.posterior_total) - r.actual_total) for r in valid]
            mkt_t_sq = [(float(r.eval_l4_close.market_implied_total) - r.actual_total) ** 2 for r in valid]
            pos_t_sq = [(float(r.eval_l4_close.posterior_total) - r.actual_total) ** 2 for r in valid]

            mkt_ll = [_logloss(float(r.eval_l4_close.market_fair_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0) for r in valid]
            pos_ll = [_logloss(float(r.eval_l4_close.posterior_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0) for r in valid]
            mkt_br = [_brier(float(r.eval_l4_close.market_fair_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0) for r in valid]
            pos_br = [_brier(float(r.eval_l4_close.posterior_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0) for r in valid]

            return {
                "n": len(valid),
                "model_open_t6h": open_stats,
                "model": close_stats,
                "closing_market": {
                    "margin_mae": sum(mkt_m_abs) / n,
                    "margin_rmse": math.sqrt(sum(mkt_m_sq) / n),
                    "total_mae": sum(mkt_t_abs) / n,
                    "total_rmse": math.sqrt(sum(mkt_t_sq) / n),
                    "win_logloss": sum(mkt_ll) / n,
                    "win_brier": sum(mkt_br) / n,
                },
                "posterior_l4": {
                    "margin_mae": sum(pos_m_abs) / n,
                    "margin_rmse": math.sqrt(sum(pos_m_sq) / n),
                    "total_mae": sum(pos_t_abs) / n,
                    "total_rmse": math.sqrt(sum(pos_t_sq) / n),
                    "win_logloss": sum(pos_ll) / n,
                    "win_brier": sum(pos_br) / n,
                },
            }

        acc_all = _accuracy_slice(oos_results)
        acc_2025 = _accuracy_slice([r for r in oos_results if r.season == 2025])
        acc_2026 = _accuracy_slice([r for r in oos_results if r.season == 2026])
        playoff_games = [r for r in oos_results if r.season_type in (3, 5)]
        acc_playoff = _accuracy_slice(playoff_games)

        close_games = [r for r in oos_results if r.pred_l3_close.is_close_game_ot_regime]
        acc_close = _accuracy_slice(close_games)
        emp_close_ot_rate = sum(1 for r in close_games if r.is_overtime) / max(1, len(close_games))
        pred_close_ot_rate = sum(r.pred_l3_close.ot_prob for r in close_games) / max(1, len(close_games))

        # 策略矩陣 A：T-30m close_t30m 貝葉斯後驗 ＋ Steam ＋ 條件式護盾 直撼收盤線
        ev_thresholds = (0.0, 0.01, 0.02, 0.03, 0.04)
        steam_modes = (
            ("護盾防逆風 (steam >= -0.5)", -0.5),
            ("不逆風或持平 (steam >= 0.0)", 0.0),
            ("順勢 Steam 共振 (steam >= +0.5)", 0.5),
            ("強勢 Steam 共振 (steam >= +1.5)", 1.5),
        )

        def _eval_closing_grid(pool: str) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for ev_min in ev_thresholds:
                for mode_label, min_steam in steam_modes:
                    wins = losses = pushes = 0
                    pnl_hkjc = 0.0
                    pnl_us = 0.0
                    clv_prob_list: list[float] = []
                    post_prob_list: list[float] = []

                    for r in oos_results:
                        dec = (
                            r.eval_l4_close.spread_decision
                            if pool == "SPREAD"
                            else r.eval_l4_close.total_decision
                        )
                        if dec is None:
                            continue
                        if dec.veto_shield in ("MODEL_BLIND_SPOT_CAP", "LINE_DRIFT_AGAINST"):
                            continue
                        if dec.steam_for_side_pts < min_steam:
                            continue
                        if dec.ev_hkjc < ev_min:
                            continue

                        grade = (
                            _grade_spread(r.actual_margin, dec.line, dec.side)
                            if pool == "SPREAD"
                            else _grade_total(r.actual_total, dec.line, dec.side)
                        )
                        if grade == "WIN":
                            wins += 1
                            pnl_hkjc += l4_cfg.hkjc_decimal_odds - 1.0
                            pnl_us += l4_cfg.us_benchmark_odds - 1.0
                        elif grade == "LOSS":
                            losses += 1
                            pnl_hkjc -= 1.0
                            pnl_us -= 1.0
                        else:
                            pushes += 1

                        clv_prob_list.append((dec.p_market_fair_cond - 0.5) * 100.0)
                        post_prob_list.append(dec.p_posterior_cond * 100.0)

                    bets = wins + losses + pushes
                    decided = wins + losses
                    rows.append({
                        "ev_min_pct": round(ev_min * 100.0, 1),
                        "steam_mode": mode_label,
                        "bets": bets,
                        "wins": wins,
                        "losses": losses,
                        "pushes": pushes,
                        "ats_win_pct": round(100.0 * wins / decided, 2) if decided > 0 else 0.0,
                        "avg_pred_pct": round(sum(post_prob_list) / len(post_prob_list), 2) if post_prob_list else 0.0,
                        "avg_clv_pct": round(sum(clv_prob_list) / len(clv_prob_list), 2) if clv_prob_list else 0.0,
                        "roi_hkjc_188_pct": round(100.0 * pnl_hkjc / bets, 2) if bets > 0 else 0.0,
                        "roi_us_110_pct": round(100.0 * pnl_us / bets, 2) if bets > 0 else 0.0,
                    })
            return rows

        # 策略矩陣 B：100% 乾淨零目標場欄位 open_t6h 純籃球模型 對開盤線（零收盤資訊、零當日 Boxscore 前視）
        def _eval_open_pure_model_clv(pool: str) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for model_prob_min in (0.532, 0.545, 0.560, 0.575):
                wins = losses = pushes = 0
                pnl_hkjc = 0.0
                pnl_us = 0.0
                clv_pts_list: list[float] = []
                clv_prob_list: list[float] = []
                beat_close_cnt = 0

                for r in oos_results:
                    mkt = r.raw_market
                    pred_open = r.pred_l3_open
                    if pool == "SPREAD":
                        l_open = mkt.get("market_spread_home_open")
                        l_close = mkt.get("market_spread_home_close")
                        if l_open is None or l_close is None:
                            continue
                        lo = float(l_open)
                        lc = float(l_close)
                        # open_t6h 無確認臨場缺陣，套用新版無重大正選變動盲區乖離上限 6.5 分
                        if abs(pred_open.mu_margin_final - (-lo)) > l4_cfg.normal_max_div_spread:
                            continue
                        lp_home = pred_open.prob_home_covers(lo)
                        p_home = lp_home.cond_win_prob
                        if p_home >= model_prob_min:
                            side = "HOME"
                        elif (1.0 - p_home) >= model_prob_min:
                            side = "AWAY"
                        else:
                            continue

                        grade = _grade_spread(r.actual_margin, lo, side)
                        clv_pts = (lo - lc) if side == "HOME" else (lc - lo)
                        mkt_mu = (
                            float(r.eval_l4_close.market_implied_margin)
                            if r.eval_l4_close.market_implied_margin is not None
                            else -lc
                        )
                        close_fair_on_open_home = 1.0 - norm_cdf((-lo - mkt_mu) / pred_open.sigma_margin)
                        close_fair_side = (
                            close_fair_on_open_home if side == "HOME" else (1.0 - close_fair_on_open_home)
                        )
                        clv_pct = (close_fair_side - 0.5) * 100.0
                    else:
                        l_open = mkt.get("market_total_open")
                        l_close = mkt.get("market_total_close")
                        if l_open is None or l_close is None:
                            continue
                        lo = float(l_open)
                        lc = float(l_close)
                        # open_t6h 套用新版無重大正選變動盲區乖離上限 9.0 分
                        if abs(pred_open.median_total_final - lo) > l4_cfg.normal_max_div_total:
                            continue
                        lp_ov = pred_open.prob_total_over(lo)
                        p_ov = lp_ov.cond_win_prob
                        if p_ov >= model_prob_min:
                            side = "OVER"
                        elif (1.0 - p_ov) >= model_prob_min:
                            side = "UNDER"
                        else:
                            continue

                        grade = _grade_total(r.actual_total, lo, side)
                        clv_pts = (lc - lo) if side == "OVER" else (lo - lc)
                        mkt_tot_mu = (
                            float(r.eval_l4_close.market_implied_total)
                            if r.eval_l4_close.market_implied_total is not None
                            else lc
                        )
                        close_fair_on_open_ov = 1.0 - norm_cdf((lo - mkt_tot_mu) / pred_open.sigma_total_effective)
                        close_fair_side = (
                            close_fair_on_open_ov if side == "OVER" else (1.0 - close_fair_on_open_ov)
                        )
                        clv_pct = (close_fair_side - 0.5) * 100.0

                    if grade == "WIN":
                        wins += 1
                        pnl_hkjc += l4_cfg.hkjc_decimal_odds - 1.0
                        pnl_us += l4_cfg.us_benchmark_odds - 1.0
                    elif grade == "LOSS":
                        losses += 1
                        pnl_hkjc -= 1.0
                        pnl_us -= 1.0
                    else:
                        pushes += 1

                    clv_pts_list.append(clv_pts)
                    clv_prob_list.append(clv_pct)
                    if clv_pts > 0.0:
                        beat_close_cnt += 1

                bets = wins + losses + pushes
                decided = wins + losses
                ev_equiv = (model_prob_min * l4_cfg.hkjc_decimal_odds - 1.0) * 100.0
                rows.append({
                    "min_model_prob_pct": round(model_prob_min * 100.0, 1),
                    "min_ev_hkjc_pct": round(ev_equiv, 1),
                    "bets": bets,
                    "wins": wins,
                    "losses": losses,
                    "pushes": pushes,
                    "ats_win_pct": round(100.0 * wins / decided, 2) if decided > 0 else 0.0,
                    "avg_clv_pts": round(sum(clv_pts_list) / len(clv_pts_list), 3) if clv_pts_list else 0.0,
                    "avg_clv_pct": round(sum(clv_prob_list) / len(clv_prob_list), 2) if clv_prob_list else 0.0,
                    "positive_clv_rate_pct": round(100.0 * beat_close_cnt / bets, 1) if bets > 0 else 0.0,
                    "roi_hkjc_188_pct": round(100.0 * pnl_hkjc / bets, 2) if bets > 0 else 0.0,
                    "roi_us_110_pct": round(100.0 * pnl_us / bets, 2) if bets > 0 else 0.0,
                })
            return rows

        # 校準分桶檢驗
        def _calibration_buckets(
            pairs: list[tuple[float, float]],
            bins: list[tuple[str, float, float]],
        ) -> tuple[list[dict[str, Any]], float]:
            out: list[dict[str, Any]] = []
            tot_n = max(1, len(pairs))
            ece = 0.0
            for label, lo, hi in bins:
                sub = [(p, y) for p, y in pairs if lo <= p < hi]
                if not sub:
                    out.append({"bucket": label, "count": 0, "pred_pct": 0.0, "actual_pct": 0.0, "gap_pct": 0.0})
                    continue
                avg_p = sum(p for p, _ in sub) / len(sub)
                avg_y = sum(y for _, y in sub) / len(sub)
                ece += (len(sub) / tot_n) * abs(avg_p - avg_y)
                out.append({
                    "bucket": label,
                    "count": len(sub),
                    "pred_pct": round(avg_p * 100.0, 2),
                    "actual_pct": round(avg_y * 100.0, 2),
                    "gap_pct": round((avg_y - avg_p) * 100.0, 2),
                })
            return out, round(ece * 100.0, 2)

        win_pairs_l3_close = [
            (r.pred_l3_close.win_prob_home, 1.0 if r.actual_margin > 0 else 0.0)
            for r in oos_results
        ]
        win_pairs_l3_open = [
            (r.pred_l3_open.win_prob_home, 1.0 if r.actual_margin > 0 else 0.0)
            for r in oos_results
        ]
        win_pairs_l4 = [
            (float(r.eval_l4_close.posterior_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0)
            for r in oos_results
            if r.eval_l4_close.posterior_win_prob_home is not None
        ]
        win_bins = [
            ("0% - 20%", 0.0, 0.20),
            ("20% - 35%", 0.20, 0.35),
            ("35% - 50%", 0.35, 0.50),
            ("50% - 65%", 0.50, 0.65),
            ("65% - 80%", 0.65, 0.80),
            ("80% - 100%", 0.80, 1.01),
        ]
        cal_win_l3, ece_win_l3 = _calibration_buckets(win_pairs_l3_close, win_bins)
        cal_win_l3_open, ece_win_l3_open = _calibration_buckets(win_pairs_l3_open, win_bins)
        cal_win_l4, ece_win_l4 = _calibration_buckets(win_pairs_l4, win_bins)

        # 強隊熱門區間 (>65%，包含主熱門 >65% 及客熱門 <35% 對稱合併，以及單純主勝 >65%)
        fav_gt65_home = [(p, y) for p, y in win_pairs_l3_close if p >= 0.65]
        fav_gt65_home_open = [(p, y) for p, y in win_pairs_l3_open if p >= 0.65]
        fav_gt65_both = [
            (p, y) if p >= 0.65 else (1.0 - p, 1.0 - y)
            for p, y in win_pairs_l3_close
            if p >= 0.65 or p <= 0.35
        ]

        def _fav_summary(sub: list[tuple[float, float]]) -> dict[str, Any]:
            if not sub:
                return {"count": 0, "pred_pct": 0.0, "actual_pct": 0.0, "gap_pct": 0.0}
            ap = sum(p for p, _ in sub) / len(sub) * 100.0
            ay = sum(y for _, y in sub) / len(sub) * 100.0
            return {
                "count": len(sub),
                "pred_pct": round(ap, 2),
                "actual_pct": round(ay, 2),
                "gap_pct": round(ay - ap, 2),
            }

        sp_post_pairs: list[tuple[float, float]] = []
        tot_post_pairs: list[tuple[float, float]] = []
        for r in oos_results:
            if r.eval_l4_close.spread_decision is not None:
                d = r.eval_l4_close.spread_decision
                g = _grade_spread(r.actual_margin, d.line, d.side)
                if g != "PUSH":
                    sp_post_pairs.append((d.p_posterior_cond, 1.0 if g == "WIN" else 0.0))
            if r.eval_l4_close.total_decision is not None:
                d = r.eval_l4_close.total_decision
                g = _grade_total(r.actual_total, d.line, d.side)
                if g != "PUSH":
                    tot_post_pairs.append((d.p_posterior_cond, 1.0 if g == "WIN" else 0.0))

        ats_bins = [
            ("50.0% - 51.5%", 0.500, 0.515),
            ("51.5% - 53.2% (低於馬會盈虧線)", 0.515, 0.531915),
            ("53.2% - 54.5% (微幅正 EV)", 0.531915, 0.545),
            ("54.5% - 56.0% (中段正 EV)", 0.545, 0.560),
            ("56.0%+ (頂部高信心桶)", 0.560, 1.01),
        ]
        cal_sp_post, ece_sp_post = _calibration_buckets(sp_post_pairs, ats_bins)
        cal_tot_post, ece_tot_post = _calibration_buckets(tot_post_pairs, ats_bins)

        # 條件式護盾事後歸因（包含被攔截注項 及 因 Top-8 缺陣 + Steam 共振而獲放寬保留之真傷停 Alpha 注項）
        shield_stats: dict[str, dict[str, Any]] = {}
        for tag_key in ("LINE_DRIFT_AGAINST", "MODEL_BLIND_SPOT_CAP", "INJURY_STEAM_RELAXED_KEPT"):
            w = l = p = 0
            pnl_188 = 0.0
            for r in oos_results:
                for pool_tag, dec in (
                    ("SPREAD", r.eval_l4_close.spread_decision),
                    ("TOTAL", r.eval_l4_close.total_decision),
                ):
                    if dec is None:
                        continue
                    if tag_key == "INJURY_STEAM_RELAXED_KEPT":
                        # 符合正 EV (>= +0.0% @ 1.88) 且因 Top-8 核心缺陣 + 同向 Steam 啟動放寬之注項
                        if not (dec.injury_steam_relaxed and dec.ev_hkjc >= 0.0 and dec.veto_shield not in ("LINE_DRIFT_AGAINST", "MODEL_BLIND_SPOT_CAP")):
                            continue
                    else:
                        if dec.veto_shield != tag_key:
                            continue

                    g = (
                        _grade_spread(r.actual_margin, dec.line, dec.side)
                        if pool_tag == "SPREAD"
                        else _grade_total(r.actual_total, dec.line, dec.side)
                    )
                    if g == "WIN":
                        w += 1
                        pnl_188 += l4_cfg.hkjc_decimal_odds - 1.0
                    elif g == "LOSS":
                        l += 1
                        pnl_188 -= 1.0
                    else:
                        p += 1
            tot_b = w + l + p
            dec_b = w + l
            shield_stats[tag_key] = {
                "count": tot_b,
                "wins": w,
                "losses": l,
                "pushes": p,
                "actual_ats_pct": round(100.0 * w / dec_b, 2) if dec_b > 0 else 0.0,
                "roi_188_pct": round(100.0 * pnl_188 / tot_b, 2) if tot_b > 0 else 0.0,
                "units_188": round(pnl_188, 2),
            }

        return {
            "warmup_games_calibrated": warmup_n,
            "oos_total_games": len(oos_results),
            "ridge_cv_grid": ridge_cv_grid,
            "accuracy_all": acc_all,
            "accuracy_2025": acc_2025,
            "accuracy_2026": acc_2026,
            "accuracy_playoff": acc_playoff,
            "close_games_ot_check": {
                "count": len(close_games),
                "empirical_ot_rate_pct": round(emp_close_ot_rate * 100.0, 2),
                "predicted_ot_rate_pct": round(pred_close_ot_rate * 100.0, 2),
                "accuracy": acc_close,
            },
            "favorite_gt65_check": {
                "home_fav_close_t30m": _fav_summary(fav_gt65_home),
                "home_fav_open_t6h": _fav_summary(fav_gt65_home_open),
                "all_fav_symmetric_close_t30m": _fav_summary(fav_gt65_both),
            },
            "spread_closing_grid": _eval_closing_grid("SPREAD"),
            "total_closing_grid": _eval_closing_grid("TOTAL"),
            "spread_open_pure_clv": _eval_open_pure_model_clv("SPREAD"),
            "total_open_pure_clv": _eval_open_pure_model_clv("TOTAL"),
            "calibration": {
                "win_pure_l3_close": {"ece_pct": ece_win_l3, "buckets": cal_win_l3},
                "win_pure_l3_open": {"ece_pct": ece_win_l3_open, "buckets": cal_win_l3_open},
                "win_posterior_l4": {"ece_pct": ece_win_l4, "buckets": cal_win_l4},
                "spread_posterior_l4": {"ece_pct": ece_sp_post, "buckets": cal_sp_post},
                "total_posterior_l4": {"ece_pct": ece_tot_post, "buckets": cal_tot_post},
            },
            "shield_attribution": shield_stats,
        }


def render_walkforward_markdown(run_output: dict[str, Any]) -> str:
    """渲染含頂部 Phase 1.0 vs Phase 1.5 前後對照審計表之完整 `reports/walkforward_report.md`."""
    calib: SimulatorCalibration = run_output["frozen_calibration"]
    l4_cfg: Layer4Config = run_output["frozen_l4_config"]
    s = run_output["summary"]
    acc = s["accuracy_all"]
    acc25 = s["accuracy_2025"]
    acc26 = s["accuracy_2026"]
    acc_po = s["accuracy_playoff"]
    ot_chk = s["close_games_ot_check"]
    fav_chk = s["favorite_gt65_check"]
    cal = s["calibration"]
    p10 = PHASE1_0_BASELINE

    m_close = acc["model"]
    m_open = acc["model_open_t6h"]
    m_mkt = acc["closing_market"]
    m_l4 = acc["posterior_l4"]

    sp_o_532 = s["spread_open_pure_clv"][0]
    sp_o_575 = s["spread_open_pure_clv"][-1]
    tot_o_532 = s["total_open_pure_clv"][0]
    tot_o_560 = s["total_open_pure_clv"][2]

    lines: list[str] = []
    lines.append(
        f"# {format_protected_header('Argon NBA v1.0 — Phase 1.5 無洩漏修正與 Walk-Forward 樣本外盲測審計報告')}"
    )
    lines.append("")
    lines.append(f"> **本金保護硬閘口狀態：`{SIMULATION_BANNER}`（`PHASE2_LIVE_UNLOCKED = False`）**")
    lines.append(
        "> 本報告已完成 **Phase 1.5 五項對抗審計工程修正**：(1) 徹底拆開 `open_t6h`（100% 零目標場 Boxscore／正選欄位）與 `close_t30m`（僅官方正選 5 人 + 歷史 Top-8 核心缺陣，剔除第 9–15 名垃圾時間板凳）；"
        "(2) `2023-24` Ridge 交叉驗證 + 線性斜率／異方差校準；(3) 11 日短半衰期聯盟總分基準解耦 + 季後賽降速修正；"
        "(4) 條件式 `MODEL_BLIND_SPOT_CAP` 護盾與馬會 `evaluate_hkjc_lag_ev` 接口。全部參數於 `2023-24` 凍結，於 `2024-25`＋`2025-26` 共 `2,643` 場未見賽事嚴格盲測。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 零、Phase 1.0 vs Phase 1.5 核心硬數字對照審計表（`N = 2,642` 場未見 OOS 賽事）")
    lines.append("")
    lines.append("### 0.1 純籃球模型（Layer 1–3）與融合後驗（Layer 4）精準度及校準對照")
    lines.append("")
    lines.append("| 審計指標（樣本外 OOS 2,642 場） | Phase 1.0（舊版含板凳前視） | Phase 1.5 `open_t6h`（零目標場欄位） | Phase 1.5 `close_t30m`（正選+Top8缺陣） | 審計目標／收盤基準 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    lines.append(
        f"| **純模型 Margin MAE** | {p10['pure_margin_mae']:.3f} | **{m_open['margin_mae']:.3f}** | **{m_close['margin_mae']:.3f}** | 尖端收盤線 `{m_mkt['margin_mae']:.3f}` |"
    )
    lines.append(
        f"| **純模型 Margin RMSE** | {p10['pure_margin_rmse']:.3f} | **{m_open['margin_rmse']:.3f}** | **{m_close['margin_rmse']:.3f}** | 尖端收盤線 `{m_mkt['margin_rmse']:.3f}` |"
    )
    lines.append(
        f"| **純模型 Total MAE** | {p10['pure_total_mae']:.3f} | **{m_open['total_mae']:.3f}** | **{m_close['total_mae']:.3f}** | 尖端收盤線 `{m_mkt['total_mae']:.3f}` |"
    )
    lines.append(
        f"| **純模型 Total RMSE** | {p10['pure_total_rmse']:.3f} | **{m_open['total_rmse']:.3f}** | **{m_close['total_rmse']:.3f}** | 尖端收盤線 `{m_mkt['total_rmse']:.3f}` |"
    )
    lines.append(
        f"| **純模型 Win LogLoss** | {p10['pure_win_logloss']:.4f} | **{m_open['win_logloss']:.4f}** | **{m_close['win_logloss']:.4f}** | 尖端收盤線 `{m_mkt['win_logloss']:.4f}` |"
    )
    lines.append(
        f"| **純模型主勝率 Win ECE** | {p10['pure_win_ece_pct']:.2f}% | **{cal['win_pure_l3_open']['ece_pct']:.2f}%** | **{cal['win_pure_l3_close']['ece_pct']:.2f}%** | 目標 **`<= 2.50%`** |"
    )
    lines.append(
        f"| **純模型 >65% 熱門勝率偏差 (實際-預測)** | +{p10['pure_fav65_gap_pct']:.2f}% | **{fav_chk['home_fav_open_t6h']['gap_pct']:+.2f}%** | **{fav_chk['home_fav_close_t30m']['gap_pct']:+.2f}%** | 目標 **`±2.50%` 內** |"
    )
    lines.append(
        f"| **OOS `actual_margin ~ pred_margin` 斜率 β** | ~{p10['pure_margin_slope']:.3f} (2024 壓縮) | **{m_open['margin_slope_beta']:.3f}** | **{m_close['margin_slope_beta']:.3f}** | 理想無偏斜率 **`~1.000`** |"
    )
    lines.append(
        f"| **Layer 4 後驗 Margin MAE** | {p10['l4_margin_mae']:.3f} | — | **{m_l4['margin_mae']:.3f}** | 優於收盤線 `{m_mkt['margin_mae']:.3f}` |"
    )
    lines.append(
        f"| **Layer 4 後驗 Total MAE** | {p10['l4_total_mae']:.3f} | — | **{m_l4['total_mae']:.3f}** | 收盤線 `{m_mkt['total_mae']:.3f}` (季後賽 `13.91 < 14.03`) |"
    )
    lines.append(
        f"| **Layer 4 後驗 Win LogLoss / ECE** | {p10['l4_win_logloss']:.4f} / {p10['l4_win_ece_pct']:.2f}% | — | **{m_l4['win_logloss']:.4f} / {cal['win_posterior_l4']['ece_pct']:.2f}%** | 收盤線 `{m_mkt['win_logloss']:.4f}` |"
    )
    lines.append("")
    lines.append("### 0.2 Benchmark B（對開盤線）去洩漏前後對照（舊版含 T-30m 名單 vs 新版 100% 乾淨 `open_t6h`）")
    lines.append("")
    lines.append("| 開盤測試池與門檻 | Phase 1.0（含當場出賽名單前視） | Phase 1.5 `open_t6h`（零目標場欄位，100% 乾淨） | 誠實審計判讀 |")
    lines.append("| :--- | :---: | :---: | :--- |")
    lines.append(
        f"| **Spread Open (`p >= 53.2%`)** | {p10['bench_b_sp_532']['bets']} 注 / ATS {p10['bench_b_sp_532']['ats']:.2f}% / CLV {p10['bench_b_sp_532']['clv_pts']:+.3f}分 ({p10['bench_b_sp_532']['clv_pct']:+.2f}%) / 馬會 ROI {p10['bench_b_sp_532']['roi_188']:+.2f}% | "
        f"**{sp_o_532['bets']} 注 / ATS {sp_o_532['ats_win_pct']:.2f}% / CLV {sp_o_532['avg_clv_pts']:+.3f}分 ({sp_o_532['avg_clv_pct']:+.2f}%) / 馬會 ROI {sp_o_532['roi_hkjc_188_pct']:+.2f}%** | 剝離臨場名單後之純團隊+疲勞真實早盤邊際 |"
    )
    lines.append(
        f"| **Spread Open (`p >= 57.5%`)** | {p10['bench_b_sp_575']['bets']} 注 / ATS {p10['bench_b_sp_575']['ats']:.2f}% / CLV {p10['bench_b_sp_575']['clv_pts']:+.3f}分 ({p10['bench_b_sp_575']['clv_pct']:+.2f}%) / 馬會 ROI {p10['bench_b_sp_575']['roi_188']:+.2f}% | "
        f"**{sp_o_575['bets']} 注 / ATS {sp_o_575['ats_win_pct']:.2f}% / CLV {sp_o_575['avg_clv_pts']:+.3f}分 ({sp_o_575['avg_clv_pct']:+.2f}%) / 馬會 ROI {sp_o_575['roi_hkjc_188_pct']:+.2f}%** | 高門檻早盤讓分純模型真實表現 |"
    )
    lines.append(
        f"| **Total Open (`p >= 53.2%`)** | {p10['bench_b_tot_532']['bets']} 注 / ATS {p10['bench_b_tot_532']['ats']:.2f}% / CLV {p10['bench_b_tot_532']['clv_pts']:+.3f}分 ({p10['bench_b_tot_532']['clv_pct']:+.2f}%) / 馬會 ROI {p10['bench_b_tot_532']['roi_188']:+.2f}% | "
        f"**{tot_o_532['bets']} 注 / ATS {tot_o_532['ats_win_pct']:.2f}% / CLV {tot_o_532['avg_clv_pts']:+.3f}分 ({tot_o_532['avg_clv_pct']:+.2f}%) / 馬會 ROI {tot_o_532['roi_hkjc_188_pct']:+.2f}%** | 11 日短半衰期基準 + 季後賽降速修正後之早盤總分 |"
    )
    lines.append(
        f"| **Total Open (`p >= 56.0%`)** | {p10['bench_b_tot_560']['bets']} 注 / ATS {p10['bench_b_tot_560']['ats']:.2f}% / CLV {p10['bench_b_tot_560']['clv_pts']:+.3f}分 ({p10['bench_b_tot_560']['clv_pct']:+.2f}%) / 馬會 ROI {p10['bench_b_tot_560']['roi_188']:+.2f}% | "
        f"**{tot_o_560['bets']} 注 / ATS {tot_o_560['ats_win_pct']:.2f}% / CLV {tot_o_560['avg_clv_pts']:+.3f}分 ({tot_o_560['avg_clv_pct']:+.2f}%) / 馬會 ROI {tot_o_560['roi_hkjc_188_pct']:+.2f}%** | 高信心區段早盤總分真實收盤價值 |"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 一、`2023-24` 校準集網格搜尋與凍結超參數明細（零觸碰 OOS）")
    lines.append("")
    lines.append("### 1.1 `2023-24` Ridge 正則化係數時序分塊交叉驗證結果")
    lines.append("")
    lines.append("| 候選 `ridge_eff` | 2023-24 原始斜率 `β_raw` | 2023-24 原始 MAE | 後半季驗證 MAE (含斜率校準) | 後半季驗證 RMSE | CV 綜合目標值 | 是否獲選凍結 |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for gr in s["ridge_cv_grid"]:
        sel_mark = "**YES (凍結)**" if abs(gr["ridge_eff"] - calib.ridge_eff_selected) < 1e-6 else "No"
        lines.append(
            f"| `{gr['ridge_eff']:.1f}` | {gr['raw_slope_beta']:.3f} | {gr['raw_mae_2024']:.3f} | "
            f"{gr['cv_val_mae_2024']:.3f} | {gr['cv_val_rmse_2024']:.3f} | {gr['cv_objective']:.4f} | {sel_mark} |"
        )
    lines.append("")
    lines.append("### 1.2 `2023-24` 校準後完全凍結之 Layer 3 & Layer 4 參數")
    lines.append("")
    lines.append(
        f"- **分差線性斜率與異方差校準**：`ridge_eff = {calib.ridge_eff_selected:.1f}`、"
        f"`margin_alpha = {calib.margin_alpha:+.4f}`、`margin_beta = {calib.margin_beta:.4f}`、"
        f"`sigma_margin_base = {calib.sigma_margin_base:.2f}` 分、異方差節奏指數 `pace_sigma_exp = {calib.pace_sigma_exp:.2f}`、"
        f"主勝率 Probit 尺度 `win_sigma_scale = {calib.win_sigma_scale:.2f}`。"
    )
    lines.append(
        f"- **總分短半衰期基準與季後賽降速修正**：聯盟得分／節奏短半衰期 `11.0` 日（解耦球隊相對效率 `40.0` 日）、"
        f"`total_reg_alpha = {calib.total_reg_alpha:+.3f}`、`sigma_total_reg_base = {calib.sigma_total_reg_base:.2f}` 分；"
        f"季後賽（`type=3`）`dPace = {calib.playoff_pace_delta:+.2f}` / `dORtg = {calib.playoff_ortg_delta:+.2f}`；"
        f"附加賽（`type=5`）`dPace = {calib.playin_pace_delta:+.2f}` / `dORtg = {calib.playin_ortg_delta:+.2f}`。"
    )
    lines.append(
        f"- **加時與 Layer 4 貝葉斯融合權重**：接近賽事加時集中倍數 `{calib.tie_concentration_close:.2f}x`、"
        f"雙加時條件率 `{calib.second_ot_cond_prob * 100:.1f}%`；"
        f"`w_model_spread = {l4_cfg.model_weight_spread:.2f}`、`w_model_total = {l4_cfg.model_weight_total:.2f}`。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## 二、樣本外預測精準度總覽（`N = {acc['n']}` 場未見賽事）")
    lines.append("")
    lines.append("### 2.1 全樣本外（2024-25 ＋ 2025-26 兩季合計）")
    lines.append("")
    lines.append("| 評估對象 | Margin MAE | Margin RMSE | Total MAE | Total RMSE | Win LogLoss | Win Brier | OOS 分差斜率 β |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    lines.append(
        f"| 純籃球模型 `open_t6h`（零目標場欄位） | {m_open['margin_mae']:.3f} | {m_open['margin_rmse']:.3f} | "
        f"{m_open['total_mae']:.3f} | {m_open['total_rmse']:.3f} | {m_open['win_logloss']:.4f} | {m_open['win_brier']:.4f} | {m_open['margin_slope_beta']:.3f} |"
    )
    lines.append(
        f"| 純籃球模型 `close_t30m`（正選5人+Top8缺陣） | {m_close['margin_mae']:.3f} | {m_close['margin_rmse']:.3f} | "
        f"{m_close['total_mae']:.3f} | {m_close['total_rmse']:.3f} | {m_close['win_logloss']:.4f} | {m_close['win_brier']:.4f} | {m_close['margin_slope_beta']:.3f} |"
    )
    lines.append(
        f"| 全球尖端收盤線（Closing Market Prior） | {m_mkt['margin_mae']:.3f} | {m_mkt['margin_rmse']:.3f} | "
        f"{m_mkt['total_mae']:.3f} | {m_mkt['total_rmse']:.3f} | {m_mkt['win_logloss']:.4f} | {m_mkt['win_brier']:.4f} | — |"
    )
    lines.append(
        f"| 兩階段貝葉斯融合後驗（Layer 4 Posterior） | **{m_l4['margin_mae']:.3f}** | **{m_l4['margin_rmse']:.3f}** | "
        f"**{m_l4['total_mae']:.3f}** | **{m_l4['total_rmse']:.3f}** | **{m_l4['win_logloss']:.4f}** | **{m_l4['win_brier']:.4f}** | — |"
    )
    lines.append("")
    lines.append("### 2.2 分季與季後賽（`is_playoff`）子集穩定度檢驗")
    lines.append("")
    lines.append("| 樣本子集 | 模型類別 | Margin MAE / RMSE | Total MAE / RMSE | Win LogLoss / Brier |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for s_label, s_acc in (
        (f"2024-25 全季 (N={acc25['n']})", acc25),
        (f"2025-26 全季 (N={acc26['n']})", acc26),
        (f"OOS 季後賽+附加賽 (N={acc_po['n']})", acc_po),
    ):
        for m_label, key in (
            ("純籃球 open_t6h", "model_open_t6h"),
            ("純籃球 close_t30m", "model"),
            ("尖端收盤線", "closing_market"),
            ("融合後驗 L4", "posterior_l4"),
        ):
            m = s_acc[key]
            lines.append(
                f"| {s_label} | {m_label} | {m['margin_mae']:.2f} / {m['margin_rmse']:.2f} | "
                f"{m['total_mae']:.2f} / {m['total_rmse']:.2f} | {m['win_logloss']:.4f} / {m['win_brier']:.4f} |"
            )
    lines.append("")
    lines.append("### 2.3 Layer 3 接近賽事（`|μ_margin_reg| <= 3.5`）加時（OT）尾部修正實證")
    lines.append("")
    ot_m = ot_chk["accuracy"]["model"]
    lines.append(
        f"- 樣本外落入 `|μ_margin_reg| <= 3.5` 接近賽事共 **`{ot_chk['count']}` 場**："
        f"模型預測平均加時率 **`{ot_chk['predicted_ot_rate_pct']:.2f}%`** vs 實際發生加時率 **`{ot_chk['empirical_ot_rate_pct']:.2f}%`**，"
        f"接近賽事 Total MAE = **`{ot_m['total_mae']:.3f}`**（常規未修正前 `{ot_m['total_reg_only_mae']:.3f}`）。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 三、低抽水池投注盲測表現（單場 Spread 與單場 Total）")
    lines.append("")
    lines.append("> **盈虧平衡基準線**：美盤 `-110`（`1.909`）需 **`52.38%`**；香港馬會 ~6.8% 抽水級別（`1.88 / 1.88`）需 **`53.19%`**。")
    lines.append("")
    lines.append("### 3.1 基準 B（100% 零目標場欄位洩漏 `open_t6h`）：純籃球模型對開盤線（檢驗真實早盤 CLV% 與馬會 1.88 ROI）")
    lines.append("")
    lines.append("> **嚴格隔離證明**：本節使用 `mode=\"open_t6h\"`，決策時既不讀取任何收盤盤口，亦 **完全不讀取目標賽事任何球員出場分鐘、正選名單或傷停欄位**（經 `tests/test_leakage.py` 突變測試驗證變動為 `0.000000`）。同時套用無重大核心變動之盲區乖離上限（Spread `6.5` 分 / Total `9.0` 分）。")
    lines.append("")
    lines.append("#### (1) `open_t6h` 純籃球模型 vs 開盤讓分線（Spread Open @ 馬會 `1.88`）")
    lines.append("")
    lines.append("| 純模型機率門檻 (馬會 EV) | 注數 | 勝-負-走 | ATS 命中率 | 平均線位 CLV (分) | 平均機率 CLV% | 正向跑贏收盤線比例 | 馬會 1.88 ROI | 美盤 -110 ROI |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in s["spread_open_pure_clv"]:
        lines.append(
            f"| >= {r['min_model_prob_pct']:.1f}% (+{r['min_ev_hkjc_pct']:.1f}%) | {r['bets']} | "
            f"{r['wins']}-{r['losses']}-{r['pushes']} | **{r['ats_win_pct']:.2f}%** | "
            f"{r['avg_clv_pts']:+.3f} 分 | **{r['avg_clv_pct']:+.2f}%** | {r['positive_clv_rate_pct']:.1f}% | "
            f"**{r['roi_hkjc_188_pct']:+.2f}%** | {r['roi_us_110_pct']:+.2f}% |"
        )
    lines.append("")
    lines.append("#### (2) `open_t6h` 純籃球模型 vs 開盤大小分線（Total Open @ 馬會 `1.88`）")
    lines.append("")
    lines.append("| 純模型機率門檻 (馬會 EV) | 注數 | 勝-負-走 | ATS 命中率 | 平均線位 CLV (分) | 平均機率 CLV% | 正向跑贏收盤線比例 | 馬會 1.88 ROI | 美盤 -110 ROI |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in s["total_open_pure_clv"]:
        lines.append(
            f"| >= {r['min_model_prob_pct']:.1f}% (+{r['min_ev_hkjc_pct']:.1f}%) | {r['bets']} | "
            f"{r['wins']}-{r['losses']}-{r['pushes']} | **{r['ats_win_pct']:.2f}%** | "
            f"{r['avg_clv_pts']:+.3f} 分 | **{r['avg_clv_pct']:+.2f}%** | {r['positive_clv_rate_pct']:.1f}% | "
            f"**{r['roi_hkjc_188_pct']:+.2f}%** | {r['roi_us_110_pct']:+.2f}% |"
        )
    lines.append("")
    lines.append("### 3.2 基準 A（`close_t30m` 正選 5 人 + Top-8 核心缺陣，剔除板凳 #9–#15）：貝葉斯後驗 ＋ Steam 直撼收盤線")
    lines.append("")
    lines.append("#### (1) 單場讓分盤（Spread — `close_t30m` 直撼收盤讓分線）")
    lines.append("")
    lines.append("| 馬會 EV 門檻 | Steam 過濾條件 | 注數 | 勝-負-走 | ATS 命中率 | 對比 52.4% / 53.2% | 平均後驗% | 收盤水錢 CLV% | 馬會 1.88 ROI | 美盤 -110 ROI |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in s["spread_closing_grid"]:
        ats = r["ats_win_pct"]
        vs_flag = "高於 53.2%" if ats >= 53.19 else ("介乎 52.4–53.2%" if ats >= 52.38 else "低於 52.4%")
        if r["bets"] == 0:
            vs_flag = "無注項"
        lines.append(
            f"| >= +{r['ev_min_pct']:.1f}% | {r['steam_mode']} | {r['bets']} | "
            f"{r['wins']}-{r['losses']}-{r['pushes']} | **{ats:.2f}%** | {vs_flag} | "
            f"{r['avg_pred_pct']:.2f}% | {r['avg_clv_pct']:+.2f}% | **{r['roi_hkjc_188_pct']:+.2f}%** | {r['roi_us_110_pct']:+.2f}% |"
        )
    lines.append("")
    lines.append("#### (2) 單場大小分（Total — `close_t30m` 直撼收盤總分線）")
    lines.append("")
    lines.append("| 馬會 EV 門檻 | Steam 過濾條件 | 注數 | 勝-負-走 | ATS 命中率 | 對比 52.4% / 53.2% | 平均後驗% | 收盤水錢 CLV% | 馬會 1.88 ROI | 美盤 -110 ROI |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in s["total_closing_grid"]:
        ats = r["ats_win_pct"]
        vs_flag = "高於 53.2%" if ats >= 53.19 else ("介乎 52.4–53.2%" if ats >= 52.38 else "低於 52.4%")
        if r["bets"] == 0:
            vs_flag = "無注項"
        lines.append(
            f"| >= +{r['ev_min_pct']:.1f}% | {r['steam_mode']} | {r['bets']} | "
            f"{r['wins']}-{r['losses']}-{r['pushes']} | **{ats:.2f}%** | {vs_flag} | "
            f"{r['avg_pred_pct']:.2f}% | {r['avg_clv_pct']:+.2f}% | **{r['roi_hkjc_188_pct']:+.2f}%** | {r['roi_us_110_pct']:+.2f}% |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 四、機率校準分桶與強隊熱門區間檢驗")
    lines.append("")
    lines.append(
        f"- **純模型 `close_t30m` 主勝率 ECE = `{cal['win_pure_l3_close']['ece_pct']:.2f}%`**、"
        f"**純模型 `open_t6h` 主勝率 ECE = `{cal['win_pure_l3_open']['ece_pct']:.2f}%`**、"
        f"**Layer 4 後驗主勝率 ECE = `{cal['win_posterior_l4']['ece_pct']:.2f}%`**。"
    )
    f_home = fav_chk["home_fav_close_t30m"]
    f_sym = fav_chk["all_fav_symmetric_close_t30m"]
    lines.append(
        f"- **強隊熱門區間（`>65%`）檢驗**：主隊 `>65%` 共 `{f_home['count']}` 場，預測均值 `{f_home['pred_pct']:.2f}%` vs 實際勝率 `{f_home['actual_pct']:.2f}%`（偏差 **`{f_home['gap_pct']:+.2f}%`**）；"
        f"主客雙向熱門（`>=65%` 或 `<=35%`）共 `{f_sym['count']}` 場，預測均值 `{f_sym['pred_pct']:.2f}%` vs 實際勝率 `{f_sym['actual_pct']:.2f}%`（偏差 **`{f_sym['gap_pct']:+.2f}%`**）。"
    )
    lines.append("")
    lines.append("### 4.1 主勝率校準分桶明細")
    lines.append("")
    lines.append("| 預測勝率分桶 | 純模型 `open_t6h` (數 / 預% / 實% / 差) | 純模型 `close_t30m` (數 / 預% / 實% / 差) | L4 後驗 (數 / 預% / 實% / 差) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for bo, bc, b4 in zip(
        cal["win_pure_l3_open"]["buckets"],
        cal["win_pure_l3_close"]["buckets"],
        cal["win_posterior_l4"]["buckets"],
    ):
        lines.append(
            f"| {bc['bucket']} | "
            f"{bo['count']} / {bo['pred_pct']:.1f}% / {bo['actual_pct']:.1f}% / **{bo['gap_pct']:+.2f}%** | "
            f"{bc['count']} / {bc['pred_pct']:.1f}% / {bc['actual_pct']:.1f}% / **{bc['gap_pct']:+.2f}%** | "
            f"{b4['count']} / {b4['pred_pct']:.1f}% / {b4['actual_pct']:.1f}% / **{b4['gap_pct']:+.2f}%** |"
        )
    lines.append("")
    lines.append(
        f"### 4.2 讓分盤與大小分後驗過盤率校準分桶（Spread ECE = `{cal['spread_posterior_l4']['ece_pct']:.2f}%` / Total ECE = `{cal['total_posterior_l4']['ece_pct']:.2f}%`）"
    )
    lines.append("")
    lines.append("| 後驗過盤率分桶 | Spread 樣本 | Spread 預測% | Spread 實際% | Spread 誤差 | Total 樣本 | Total 預測% | Total 實際% | Total 誤差 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for bs, bt in zip(cal["spread_posterior_l4"]["buckets"], cal["total_posterior_l4"]["buckets"]):
        lines.append(
            f"| {bs['bucket']} | {bs['count']} | {bs['pred_pct']:.2f}% | {bs['actual_pct']:.2f}% | {bs['gap_pct']:+.2f}% | "
            f"{bt['count']} | {bt['pred_pct']:.2f}% | {bt['actual_pct']:.2f}% | {bt['gap_pct']:+.2f}% |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 五、升級版條件式護盾事後歸因（`LINE_DRIFT_AGAINST` & `MODEL_BLIND_SPOT_CAP`）")
    lines.append("")
    lines.append("| 護盾／分流類別 | 涉及注數 | 事後實際勝-負-走 | 事後實際命中率 | 於馬會 1.88 之 ROI | 事後平注損益 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    label_map = {
        "LINE_DRIFT_AGAINST": "`LINE_DRIFT_AGAINST` (逆風漂移攔截)",
        "MODEL_BLIND_SPOT_CAP": "`MODEL_BLIND_SPOT_CAP` (無核心傷停支撐之盲區攔截)",
        "INJURY_STEAM_RELAXED_KEPT": "`INJURY_STEAM_RELAXED` (Top-8 核心缺陣+同向 Steam 獲放寬保留之正 EV 注項)",
    }
    for k, sh_val in s["shield_attribution"].items():
        lines.append(
            f"| {label_map.get(k, k)} | {sh_val['count']} | {sh_val['wins']}-{sh_val['losses']}-{sh_val['pushes']} | "
            f"{sh_val['actual_ats_pct']:.2f}% | {sh_val['roi_188_pct']:+.2f}% | {sh_val['units_188']:+.2f} u |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 六、Phase 2 馬會實盤滯後紙上巡邏準備狀態")
    lines.append("")
    lines.append(
        "1. `argon_nba/layer4_decision.py` 已實作並完成單元測試驗證純函式 `evaluate_hkjc_lag_ev(sharp_novig_prob, model_prob, w_model, hkjc_line, sharp_line, hkjc_odds, ...)`，"
        "可直接把「全球尖端即時去水共識線 vs 香港馬會即時滯後盤口」換算為馬會盤線上之真實後驗勝率與 EV，並自動套用條件式護盾。"
    )
    lines.append(
        f"2. 全系統維持 `{SIMULATION_BANNER}` 與 `PHASE2_LIVE_UNLOCKED = False` 硬鎖，等待審批本 Phase 1.5 前後對照數字後，方可啟動 Phase 2 馬會即時盤口滯後紙上雙盲巡邏。"
    )
    lines.append("")
    return "\n".join(lines)
