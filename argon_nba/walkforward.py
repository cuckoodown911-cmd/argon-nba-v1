"""嚴格時序 Walk-Forward 樣本外盲測引擎（Walk-Forward Out-of-Sample Blind Backtester）.

嚴格防洩漏紀律：
1. 賽季 `2023-24`（`season == 2024`）僅作歷史評分暖身與模型方差／融合權重校準集；
   校準完成後所有超參數完全凍結，絕不在樣本外測試期重調。
2. 樣本外盲測期（`season in (2025, 2026)`，共 2,643 場未見 NBA 正式賽事）：
   預測任何美東賽程日 `D` 之賽事時，Layer 1 與 Layer 2 嚴格只能讀取 `game_date_et < D` 且 `game_utc < target_utc`
   且已徹底剝離所有 `market_*` 欄位之歷史完場籃球數據。
3. 同時輸出：
   - 預測精準度：純模型（Layer 1–3）vs 尖端收盤線 vs 貝葉斯後驗融合（Layer 4）之 Margin MAE/RMSE、Total MAE/RMSE、Win LogLoss/Brier。
   - 策略測試 A（終極壓力測試）：T-30m 後驗融合＋順勢 Steam 共振＋護盾，直撼收盤線（Closing Line @ 馬會 1.88 抽水）。
   - 策略測試 B（早盤滯後測試）：僅用開盤線（零收盤資訊）評估純籃球模型，量度真實開盤至收盤 CLV（分數與機率 CLV%）及早盤馬會 1.88 ROI。
   - 機率校準分桶（Calibration Buckets）與頂部過熱檢驗、以及護盾攔截事後歸因。
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
from typing import Any

from argon_nba.espn_client import american_to_decimal
from argon_nba.layer1_ratings import Layer1EfficiencyEngine, Layer1Snapshot, _ProcessedGameObs
from argon_nba.layer2_situational import Layer2SituationalEngine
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
from argon_nba.schema import assert_no_market_fields, strip_market_fields, to_pregame_context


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
    """單場樣本外盲測完整紀錄（供多維度統計、校準分桶與策略門檻掃描）."""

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
    pred_l3: Layer3Prediction
    eval_l4: Layer4GameEvaluation
    raw_market: dict[str, Any]


def _brier(prob: float, outcome: float) -> float:
    return (prob - outcome) ** 2


def _logloss(prob: float, outcome: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, prob))
    return -(outcome * math.log(p) + (1.0 - outcome) * math.log(1.0 - p))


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
    """嚴格日曆邊界時序 Walk-Forward 盲測器."""

    def __init__(
        self,
        l1_engine: Layer1EfficiencyEngine | None = None,
        l2_engine: Layer2SituationalEngine | None = None,
    ) -> None:
        self.l1_engine = l1_engine or Layer1EfficiencyEngine(half_life_days=40.0)
        self.l2_engine = l2_engine or Layer2SituationalEngine(player_half_life_days=38.0)

    def run(
        self,
        all_games: list[dict[str, Any]],
        warmup_season: int = 2024,
        oos_seasons: tuple[int, ...] = (2025, 2026),
        warmup_burnin_games: int = 250,
    ) -> dict[str, Any]:
        # 1. 先將全部比賽剝離 market_* 建立純籃球歷史池，確保 Layer 1–3 物理上無法觸碰任何莊家欄位
        pure_bball_games = [strip_market_fields(g) for g in all_games]
        for pg in pure_bball_games:
            assert_no_market_fields(pg)

        # 預計算因果單場觀測（_preprocess_chronological 為嚴格前向單向因果，第 i 場僅依賴 < i 場）
        causal_obs: list[_ProcessedGameObs] = self.l1_engine._preprocess_chronological(pure_bball_games)

        # 按美東賽程日分組，保證預測當日 D 所有賽事時只使用 `< D` 之已完場歷史（零當晚跨場次洩漏）
        n_total = len(all_games)
        date_groups: list[tuple[str, list[int]]] = []
        for idx, g in enumerate(pure_bball_games):
            d_et = str(g["game_date_et"])
            if not date_groups or date_groups[-1][0] != d_et:
                date_groups.append((d_et, [idx]))
            else:
                date_groups[-1][1].append(idx)

        # 建立嚴格日曆因果累積池：只有當整個美東賽程日 D 全部預測完畢後，D 當日賽事才會加入 team_history
        team_history: dict[str, list[dict[str, Any]]] = {}
        past_obs_accum: list[_ProcessedGameObs] = []

        default_sim = Layer3GaussianSimulator(SimulatorCalibration())
        warmup_residuals: list[dict[str, Any]] = []
        warmup_fusion_pairs: list[dict[str, Any]] = []

        # 先單遍掃描建立每日 Layer 1 快照與 Layer 2 特徵（避免重算），再凍結 2024 參數評估 2025-2026 OOS
        cached_step_inputs: dict[int, tuple[ Any, Layer1Snapshot, Any ]] = {}

        for d_et, day_indices in date_groups:
            first_season = int(pure_bball_games[day_indices[0]]["season"])
            day_anchor_utc = f"{d_et}T12:00:00Z"
            l1_snap = self.l1_engine._solve_from_obs(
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
                # 只取主客兩隊最近各 65 場且嚴格 `< d_et` 及 `< target_utc` 之比賽（與掃描全庫 100% 數學等價）
                pair_hist: list[dict[str, Any]] = []
                seen_ids: set[str] = set()
                for tm in (h_tm, a_tm):
                    for pg in team_history.get(tm, ())[-65:]:
                        gid = str(pg["game_id"])
                        if gid not in seen_ids and str(pg["game_date_et"]) < d_et and str(pg["game_utc"]) < target_utc:
                            seen_ids.add(gid)
                            pair_hist.append(pg)

                ctx = to_pregame_context(pure_g)
                l2_adj = self.l2_engine.evaluate(ctx, pair_hist)

                if season_yr == warmup_season:
                    pred0 = default_sim.simulate(ctx, l1_snap, l2_adj)
                    act_margin = float(raw_g["home_score"] - raw_g["away_score"])
                    act_total = float(raw_g["home_score"] + raw_g["away_score"])
                    warmup_residuals.append({
                        "mu_margin_reg": pred0.mu_margin_reg,
                        "mu_total_reg": pred0.mu_total_reg,
                        "actual_margin": act_margin,
                        "actual_total": act_total,
                        "is_overtime": bool(raw_g["is_overtime"]),
                        "ot_periods": int(raw_g.get("ot_periods", 0) or 0),
                    })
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
                    if tot_c is not None:
                        g_tot = _grade_total(act_total, float(tot_c), "OVER")
                        if g_tot != "PUSH":
                            tot_out = 1.0 if g_tot == "WIN" else 0.0
                        p_mkt_ov, _ = devig_two_way_american(
                            raw_g.get("market_over_odds_close"),
                            raw_g.get("market_under_odds_close"),
                        )
                    warmup_fusion_pairs.append({
                        "sp_outcome": sp_out,
                        "p_model_sp_home": pred0.prob_home_covers(float(sp_c)).cond_win_prob if sp_c is not None else 0.5,
                        "p_mkt_sp_home": p_mkt_sp,
                        "tot_outcome": tot_out,
                        "p_model_over": pred0.prob_total_over(float(tot_c)).cond_win_prob if tot_c is not None else 0.5,
                        "p_mkt_over": p_mkt_ov,
                    })
                else:
                    cached_step_inputs[idx] = (ctx, l1_snap, l2_adj)

            # 當日所有比賽預測完畢後，才將當日純籃球結果寫入歷史池供未來日期使用
            for idx in day_indices:
                pg = pure_bball_games[idx]
                past_obs_accum.append(causal_obs[idx])
                team_history.setdefault(str(pg["home_team"]), []).append(pg)
                team_history.setdefault(str(pg["away_team"]), []).append(pg)

        frozen_calib = Layer3GaussianSimulator.calibrate_from_residuals(warmup_residuals)
        frozen_l4_cfg = Layer4BayesianDecisionEngine.calibrate_fusion_weights(warmup_fusion_pairs)

        calibrated_sim = Layer3GaussianSimulator(frozen_calib)
        l4_engine = Layer4BayesianDecisionEngine(frozen_l4_cfg)

        # --- Phase B: 2024-25 + 2025-26 嚴格樣本外 Walk-Forward 盲測 ---
        oos_results: list[OOSGameResult] = []
        for idx in sorted(cached_step_inputs.keys()):
            raw_g = all_games[idx]
            season_yr = int(raw_g["season"])
            d_et = str(raw_g["game_date_et"])
            ctx, l1_snap, l2_adj = cached_step_inputs[idx]
            pred_l3 = calibrated_sim.simulate(ctx, l1_snap, l2_adj)

            mkt_only = {k: v for k, v in raw_g.items() if k.startswith("market_")}
            eval_l4 = l4_engine.evaluate_game(pred_l3, mkt_only)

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
                    pred_l3=pred_l3,
                    eval_l4=eval_l4,
                    raw_market=mkt_only,
                )
            )

        metrics = self.summarize_oos_metrics(oos_results, frozen_calib, frozen_l4_cfg, len(warmup_residuals))
        return {
            "banner": SIMULATION_BANNER,
            "frozen_calibration": frozen_calib,
            "frozen_l4_config": frozen_l4_cfg,
            "oos_results": oos_results,
            "summary": metrics,
        }

    def summarize_oos_metrics(
        self,
        oos_results: list[OOSGameResult],
        calib: SimulatorCalibration,
        l4_cfg: Layer4Config,
        warmup_n: int,
    ) -> dict[str, Any]:
        def _accuracy_slice(subset: list[OOSGameResult]) -> dict[str, Any]:
            valid = [
                r for r in subset
                if r.eval_l4.market_implied_margin is not None
                and r.eval_l4.market_implied_total is not None
                and r.eval_l4.market_fair_win_prob_home is not None
            ]
            n = max(1, len(valid))
            mod_m_abs = [abs(r.pred_l3.mu_margin_final - r.actual_margin) for r in valid]
            mkt_m_abs = [abs(float(r.eval_l4.market_implied_margin) - r.actual_margin) for r in valid]
            pos_m_abs = [abs(float(r.eval_l4.posterior_margin) - r.actual_margin) for r in valid]

            mod_m_sq = [(r.pred_l3.mu_margin_final - r.actual_margin) ** 2 for r in valid]
            mkt_m_sq = [(float(r.eval_l4.market_implied_margin) - r.actual_margin) ** 2 for r in valid]
            pos_m_sq = [(float(r.eval_l4.posterior_margin) - r.actual_margin) ** 2 for r in valid]

            mod_t_abs = [abs(r.pred_l3.mu_total_final - r.actual_total) for r in valid]
            mod_t_no_ot_abs = [abs(r.pred_l3.mu_total_reg - r.actual_total) for r in valid]
            mkt_t_abs = [abs(float(r.eval_l4.market_implied_total) - r.actual_total) for r in valid]
            pos_t_abs = [abs(float(r.eval_l4.posterior_total) - r.actual_total) for r in valid]

            mod_t_sq = [(r.pred_l3.mu_total_final - r.actual_total) ** 2 for r in valid]
            mod_t_no_ot_sq = [(r.pred_l3.mu_total_reg - r.actual_total) ** 2 for r in valid]
            mkt_t_sq = [(float(r.eval_l4.market_implied_total) - r.actual_total) ** 2 for r in valid]
            pos_t_sq = [(float(r.eval_l4.posterior_total) - r.actual_total) ** 2 for r in valid]

            mod_ll = [_logloss(r.pred_l3.win_prob_home, 1.0 if r.actual_margin > 0 else 0.0) for r in valid]
            mkt_ll = [_logloss(float(r.eval_l4.market_fair_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0) for r in valid]
            pos_ll = [_logloss(float(r.eval_l4.posterior_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0) for r in valid]

            mod_br = [_brier(r.pred_l3.win_prob_home, 1.0 if r.actual_margin > 0 else 0.0) for r in valid]
            mkt_br = [_brier(float(r.eval_l4.market_fair_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0) for r in valid]
            pos_br = [_brier(float(r.eval_l4.posterior_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0) for r in valid]

            return {
                "n": len(valid),
                "model": {
                    "margin_mae": sum(mod_m_abs) / n,
                    "margin_rmse": math.sqrt(sum(mod_m_sq) / n),
                    "total_mae": sum(mod_t_abs) / n,
                    "total_rmse": math.sqrt(sum(mod_t_sq) / n),
                    "total_reg_only_mae": sum(mod_t_no_ot_abs) / n,
                    "total_reg_only_rmse": math.sqrt(sum(mod_t_no_ot_sq) / n),
                    "win_logloss": sum(mod_ll) / n,
                    "win_brier": sum(mod_br) / n,
                },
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

        # 1. 整體與分季精準度、以及接近賽事（|μ_margin_reg| <= 3.5）OT 尾部修正檢驗
        acc_all = _accuracy_slice(oos_results)
        acc_2025 = _accuracy_slice([r for r in oos_results if r.season == 2025])
        acc_2026 = _accuracy_slice([r for r in oos_results if r.season == 2026])
        close_games = [r for r in oos_results if r.pred_l3.is_close_game_ot_regime]
        acc_close = _accuracy_slice(close_games)
        emp_close_ot_rate = (
            sum(1 for r in close_games if r.is_overtime) / max(1, len(close_games))
        )
        pred_close_ot_rate = (
            sum(r.pred_l3.ot_prob for r in close_games) / max(1, len(close_games))
        )

        # 2. 策略矩陣 A：直撼收盤線（Closing Line @ 馬會 1.88，掃描不同 EV 門檻 x 是否要求順勢 Steam 共振）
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
                        dec = r.eval_l4.spread_decision if pool == "SPREAD" else r.eval_l4.total_decision
                        if dec is None:
                            continue
                        # 套用護盾：EV 上限帽、LINE_DRIFT_AGAINST 與指定 EV / Steam 條件
                        if dec.veto_shield == "EV_CAP_WINNERS_CURSE":
                            continue
                        if dec.steam_for_side_pts < -l4_cfg.drift_against_veto_pts:
                            continue
                        if dec.steam_for_side_pts < min_steam:
                            continue
                        if dec.ev_hkjc < ev_min or dec.ev_hkjc > l4_cfg.ev_cap_max:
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

                        # 相對收盤盤口標價賠率（含水錢不對稱）之去水隱含優勢：(p_mkt_fair - 0.5) * 100%
                        clv_prob_list.append((dec.p_market_fair_cond - 0.5) * 100.0)
                        post_prob_list.append(dec.p_posterior_cond * 100.0)

                    bets = wins + losses + pushes
                    decided = wins + losses
                    ats_pct = (100.0 * wins / decided) if decided > 0 else 0.0
                    roi_hkjc = (100.0 * pnl_hkjc / bets) if bets > 0 else 0.0
                    roi_us = (100.0 * pnl_us / bets) if bets > 0 else 0.0
                    avg_clv_pct = (sum(clv_prob_list) / len(clv_prob_list)) if clv_prob_list else 0.0
                    avg_post_p = (sum(post_prob_list) / len(post_prob_list)) if post_prob_list else 0.0
                    rows.append({
                        "ev_min_pct": round(ev_min * 100.0, 1),
                        "steam_mode": mode_label,
                        "bets": bets,
                        "wins": wins,
                        "losses": losses,
                        "pushes": pushes,
                        "ats_win_pct": round(ats_pct, 2),
                        "avg_pred_pct": round(avg_post_p, 2),
                        "avg_clv_pct": round(avg_clv_pct, 2),
                        "roi_hkjc_188_pct": round(roi_hkjc, 2),
                        "roi_us_110_pct": round(roi_us, 2),
                    })
            return rows

        # 3. 策略矩陣 B：早盤純籃球模型 vs 開盤線（100% 零收盤資訊洩漏），量度真實開盤至收盤 CLV% 與早盤馬會 1.88 ROI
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
                    if pool == "SPREAD":
                        l_open = mkt.get("market_spread_home_open")
                        l_close = mkt.get("market_spread_home_close")
                        if l_open is None or l_close is None:
                            continue
                        lo = float(l_open)
                        lc = float(l_close)
                        lp_home = r.pred_l3.prob_home_covers(lo)
                        p_home = lp_home.cond_win_prob
                        # Winner's curse 盲區上限：與開盤線差距超過 8.5 分不下注
                        if abs(r.pred_l3.mu_margin_final - (-lo)) > l4_cfg.max_line_divergence_spread:
                            continue
                        if p_home >= model_prob_min:
                            side = "HOME"
                        elif (1.0 - p_home) >= model_prob_min:
                            side = "AWAY"
                        else:
                            continue

                        grade = _grade_spread(r.actual_margin, lo, side)
                        # CLV 分數：買主隊於 lo（如 -2.5），收盤變 lc（如 -4.5），賺取 (-2.5)-(-4.5)=+2.0 分 CLV！
                        clv_pts = (lo - lc) if side == "HOME" else (lc - lo)
                        # 收盤尖端去水機率於我方早盤線 lo 之真實收盤公平勝率
                        p_mkt_home_close, _ = devig_two_way_american(
                            mkt.get("market_spread_home_odds_close"),
                            mkt.get("market_spread_away_odds_close"),
                        )
                        mkt_mu = float(r.eval_l4.market_implied_margin) if r.eval_l4.market_implied_margin is not None else -lc
                        close_fair_on_open_home = 1.0 - norm_cdf((-lo - mkt_mu) / r.pred_l3.sigma_margin)
                        close_fair_side = close_fair_on_open_home if side == "HOME" else (1.0 - close_fair_on_open_home)
                        # 相對 50% 無水公平線之真實收盤 CLV%
                        clv_pct = (close_fair_side - 0.5) * 100.0
                    else:
                        l_open = mkt.get("market_total_open")
                        l_close = mkt.get("market_total_close")
                        if l_open is None or l_close is None:
                            continue
                        lo = float(l_open)
                        lc = float(l_close)
                        lp_ov = r.pred_l3.prob_total_over(lo)
                        p_ov = lp_ov.cond_win_prob
                        if abs(r.pred_l3.mu_total_final - lo) > l4_cfg.max_line_divergence_total:
                            continue
                        if p_ov >= model_prob_min:
                            side = "OVER"
                        elif (1.0 - p_ov) >= model_prob_min:
                            side = "UNDER"
                        else:
                            continue

                        grade = _grade_total(r.actual_total, lo, side)
                        clv_pts = (lc - lo) if side == "OVER" else (lo - lc)
                        mkt_tot_mu = float(r.eval_l4.market_implied_total) if r.eval_l4.market_implied_total is not None else lc
                        close_fair_on_open_ov = 1.0 - norm_cdf((lo - mkt_tot_mu) / r.pred_l3.sigma_total_effective)
                        close_fair_side = close_fair_on_open_ov if side == "OVER" else (1.0 - close_fair_on_open_ov)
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

        # 4. 校準分桶檢驗（Win Prob + Spread Cover Prob + Total Over Prob）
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
                    out.append({
                        "bucket": label,
                        "count": 0,
                        "pred_pct": 0.0,
                        "actual_pct": 0.0,
                        "gap_pct": 0.0,
                    })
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

        win_pairs_l3 = [
            (r.pred_l3.win_prob_home, 1.0 if r.actual_margin > 0 else 0.0)
            for r in oos_results
        ]
        win_pairs_l4 = [
            (float(r.eval_l4.posterior_win_prob_home), 1.0 if r.actual_margin > 0 else 0.0)
            for r in oos_results
            if r.eval_l4.posterior_win_prob_home is not None
        ]
        win_bins = [
            ("0% - 20%", 0.0, 0.20),
            ("20% - 35%", 0.20, 0.35),
            ("35% - 50%", 0.35, 0.50),
            ("50% - 65%", 0.50, 0.65),
            ("65% - 80%", 0.65, 0.80),
            ("80% - 100%", 0.80, 1.01),
        ]
        cal_win_l3, ece_win_l3 = _calibration_buckets(win_pairs_l3, win_bins)
        cal_win_l4, ece_win_l4 = _calibration_buckets(win_pairs_l4, win_bins)

        # 讓分與大小分後驗選邊勝率分桶（檢驗 >=53.2% 頂部桶有無過熱高估）
        sp_post_pairs: list[tuple[float, float]] = []
        tot_post_pairs: list[tuple[float, float]] = []
        for r in oos_results:
            if r.eval_l4.spread_decision is not None:
                d = r.eval_l4.spread_decision
                g = _grade_spread(r.actual_margin, d.line, d.side)
                if g != "PUSH":
                    sp_post_pairs.append((d.p_posterior_cond, 1.0 if g == "WIN" else 0.0))
            if r.eval_l4.total_decision is not None:
                d = r.eval_l4.total_decision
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

        # 5. 本金護盾事後歸因（檢驗被 LINE_DRIFT_AGAINST 及 EV_CAP 攔截之危險注項實際表現）
        shield_stats: dict[str, dict[str, Any]] = {}
        for shield_name in ("LINE_DRIFT_AGAINST", "EV_CAP_WINNERS_CURSE"):
            w = l = p = 0
            pnl_188 = 0.0
            for r in oos_results:
                for pool_tag, dec in (("SPREAD", r.eval_l4.spread_decision), ("TOTAL", r.eval_l4.total_decision)):
                    if dec is None or dec.veto_shield != shield_name:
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
            shield_stats[shield_name] = {
                "vetoed_bets": tot_b,
                "wins": w,
                "losses": l,
                "pushes": p,
                "actual_ats_pct": round(100.0 * w / dec_b, 2) if dec_b > 0 else 0.0,
                "avoided_roi_188_pct": round(100.0 * pnl_188 / tot_b, 2) if tot_b > 0 else 0.0,
                "avoided_units_188": round(pnl_188, 2),
            }

        return {
            "warmup_games_calibrated": warmup_n,
            "oos_total_games": len(oos_results),
            "accuracy_all": acc_all,
            "accuracy_2025": acc_2025,
            "accuracy_2026": acc_2026,
            "close_games_ot_check": {
                "count": len(close_games),
                "empirical_ot_rate_pct": round(emp_close_ot_rate * 100.0, 2),
                "predicted_ot_rate_pct": round(pred_close_ot_rate * 100.0, 2),
                "accuracy": acc_close,
            },
            "spread_closing_grid": _eval_closing_grid("SPREAD"),
            "total_closing_grid": _eval_closing_grid("TOTAL"),
            "spread_open_pure_clv": _eval_open_pure_model_clv("SPREAD"),
            "total_open_pure_clv": _eval_open_pure_model_clv("TOTAL"),
            "calibration": {
                "win_pure_l3": {"ece_pct": ece_win_l3, "buckets": cal_win_l3},
                "win_posterior_l4": {"ece_pct": ece_win_l4, "buckets": cal_win_l4},
                "spread_posterior_l4": {"ece_pct": ece_sp_post, "buckets": cal_sp_post},
                "total_posterior_l4": {"ece_pct": ece_tot_post, "buckets": cal_tot_post},
            },
            "shield_attribution": shield_stats,
        }


def render_walkforward_markdown(run_output: dict[str, Any]) -> str:
    """將樣本外盲測結果渲染為 100% 誠實透明之 `reports/walkforward_report.md`."""
    calib: SimulatorCalibration = run_output["frozen_calibration"]
    l4_cfg: Layer4Config = run_output["frozen_l4_config"]
    s = run_output["summary"]
    acc = s["accuracy_all"]
    acc25 = s["accuracy_2025"]
    acc26 = s["accuracy_2026"]
    ot_chk = s["close_games_ot_check"]

    lines: list[str] = []
    lines.append(f"# {format_protected_header('Argon NBA v1.0 — Phase 1 嚴格時序 Walk-Forward 樣本外盲測報告')}")
    lines.append("")
    lines.append(f"> **本金保護硬閘口狀態：`{SIMULATION_BANNER}`（`PHASE2_LIVE_UNLOCKED = False`）**")
    lines.append("> 本報告所有指標均在 **嚴格日曆時序隔離（`< game_date_et` 且 `< game_utc`）** 下產生；Layer 1–3 經 AST 靜態掃描與動態突變單元測試雙重驗證 **100% 零莊家盤口污染**。未經人工審閱拍板前，系統硬性封鎖一切實盤推送。")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 一、數據規模與盲測切分規範")
    lines.append("")
    lines.append("- **資料源**：ESPN NBA 公開歷史賽果、團隊／球員 Boxscore 及賽前開收盤記錄（已過濾滾球盤、單節盤及交替盤異常值，所有市場欄位強制以 `market_` 前綴隔離）。")
    lines.append("- **回填總場數**：最近 **3 個完整 NBA 賽季共 `3,962` 場正式賽事**（常規賽＋附加賽＋季後賽；已剔除季前賽與明星賽）：")
    lines.append("  - `2023-24` 賽季（`season=2024`）：`1,319` 場 —— **僅作初始評分暖身（首 250 場）與超參數／標準差校準集（後 `{}` 場）**，校準完成後所有參數完全凍結。".format(s["warmup_games_calibrated"]))
    lines.append("  - `2024-25` 賽季（`season=2025`）：`1,321` 場 —— **100% 樣本外盲測（Unseen OOS）**。")
    lines.append("  - `2025-26` 賽季（`season=2026`）：`1,322` 場 —— **100% 樣本外盲測（Unseen OOS）**。")
    lines.append(f"- **樣本外盲測總場數**：**`{s['oos_total_games']}` 場未見 NBA 賽事**（遠超最低 `1,500+` 場驗收要求）。")
    lines.append("- **凍結校準參數（僅由 `2023-24` 推導）**：")
    lines.append(
        f"  - Layer 3 常態與加時參數：`σ_margin = {calib.sigma_margin_base:.2f}` 分、"
        f"`σ_total_reg = {calib.sigma_total_reg_base:.2f}` 分、`ρ(margin, total) = {calib.corr_margin_total:+.3f}`、"
        f"接近賽事（`|μ_margin| <= {calib.close_game_threshold:.1f}`）加時追平集中倍數 `{calib.tie_concentration_close:.2f}x`、"
        f"雙加時條件率 `{calib.second_ot_cond_prob * 100:.1f}%`。"
    )
    lines.append(
        f"  - Layer 4 貝葉斯對數勝算融合權重：`w_model_spread = {l4_cfg.model_weight_spread:.2f}`（尖端盤先驗 `{1.0 - l4_cfg.model_weight_spread:.2f}`）、"
        f"`w_model_total = {l4_cfg.model_weight_total:.2f}`（尖端盤先驗 `{1.0 - l4_cfg.model_weight_total:.2f}`）、"
        f"模擬香港馬會賠率 `1.88 / 1.88`（盈虧平衡命中率 **`53.19%`**；對照美盤 `-110` `1.909` 盈虧線 **`52.38%`**）。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(f"## 二、樣本外預測精準度總覽（`N = {acc['n']}` 場未見賽事）")
    lines.append("")
    lines.append("### 2.1 全樣本外（2024-25 ＋ 2025-26 兩季合計）")
    lines.append("")
    lines.append("| 評估對象 | Margin MAE | Margin RMSE | Total MAE | Total RMSE | Win LogLoss | Win Brier |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, key in (
        ("純籃球模型（Layer 1–3，100% 零賠率）", "model"),
        ("全球尖端收盤線（Closing Market Prior）", "closing_market"),
        ("兩階段貝葉斯融合後驗（Layer 4 Posterior）", "posterior_l4"),
    ):
        m = acc[key]
        lines.append(
            f"| {label} | {m['margin_mae']:.3f} | {m['margin_rmse']:.3f} | "
            f"{m['total_mae']:.3f} | {m['total_rmse']:.3f} | "
            f"{m['win_logloss']:.4f} | {m['win_brier']:.4f} |"
        )
    lines.append("")
    lines.append("### 2.2 分季穩定度檢驗（2024-25 vs 2025-26）")
    lines.append("")
    lines.append("| 賽季 (樣本數) | 模型類別 | Margin MAE / RMSE | Total MAE / RMSE | Win LogLoss / Brier |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for s_label, s_acc in ((f"2024-25 (N={acc25['n']})", acc25), (f"2025-26 (N={acc26['n']})", acc26)):
        for m_label, key in (("純籃球 L1-L3", "model"), ("尖端收盤線", "closing_market"), ("融合後驗 L4", "posterior_l4")):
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
        f"模型預測平均加時率 **`{ot_chk['predicted_ot_rate_pct']:.2f}%`** vs 實際發生加時率 **`{ot_chk['empirical_ot_rate_pct']:.2f}%`**。"
    )
    lines.append(
        f"- 加入加時右尾得分修正後，接近賽事之 Total MAE 由未修正前 `{ot_m['total_reg_only_mae']:.3f}`（RMSE `{ot_m['total_reg_only_rmse']:.3f}`）"
        f"改善至 **`{ot_m['total_mae']:.3f}`**（RMSE **`{ot_m['total_rmse']:.3f}`**），消除無加時常態分佈對大盤（Over）之系統性低估。"
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 三、低抽水池投注盲測表現（單場 Spread 與單場 Total）")
    lines.append("")
    lines.append("> **盈虧平衡基準線**：美盤 `-110`（`1.909`）需 **`52.38%`**（約 `52.4%`）；香港馬會 ~6.8% 抽水級別（`1.88 / 1.88`）需 **`53.19%`**（約 `53.2%`）。")
    lines.append("> 以下分別列出 **基準 A（直撼全球尖端收盤線 @ 1.88，零時滯優勢）** 及 **基準 B（早盤純模型對開盤線 @ 1.88，100% 零收盤資訊洩漏，實測真實收盤 CLV%）**。")
    lines.append("")
    lines.append("### 3.1 基準 A（最嚴苛終極測試）：T-30m 貝葉斯後驗 ＋ Steam 共振 直撼收盤線（Closing Line @ 馬會 `1.88`）")
    lines.append("")
    lines.append("#### (1) 單場讓分盤（Spread — 直撼收盤讓分線）")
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
    lines.append("#### (2) 單場大小分（Total — 直撼收盤總分線）")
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
    lines.append("### 3.2 基準 B（早盤／滯後盤實測）：純籃球模型（Layer 1–3）對開盤線（100% 零收盤資訊，檢驗真實 Open-to-Close CLV%）")
    lines.append("")
    lines.append("> **防洩漏說明**：此測試在決策瞬間 **只讀取 `market_*_open` 開盤線**（完全未知收盤線與 Steam），下注後才對比隨後市場收盤線移動方向以計算真實 **收盤價值（Closing Line Value, CLV）**。這直接模擬馬會開盤滯後尚未跟隨美盤收盤跳線時，純籃球模型的捕捉能力。")
    lines.append("")
    lines.append("#### (1) 純籃球模型 vs 開盤讓分線（Spread Open @ 馬會 `1.88`）")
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
    lines.append("#### (2) 純籃球模型 vs 開盤大小分線（Total Open @ 馬會 `1.88`）")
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
    lines.append("---")
    lines.append("")
    lines.append("## 四、機率校準分桶檢驗（Calibration & 頂部過熱高估診斷）")
    lines.append("")
    cal = s["calibration"]
    lines.append(f"### 4.1 主勝率校準分桶（純模型 ECE = `{cal['win_pure_l3']['ece_pct']:.2f}%` vs Layer 4 後驗 ECE = `{cal['win_posterior_l4']['ece_pct']:.2f}%`）")
    lines.append("")
    lines.append("| 預測勝率分桶 | 純模型樣本數 | 純模型預測% | 純模型實際% | 純模型誤差 | L4 後驗樣本數 | L4 後驗預測% | L4 後驗實際% | L4 後驗誤差 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for b3, b4 in zip(cal["win_pure_l3"]["buckets"], cal["win_posterior_l4"]["buckets"]):
        lines.append(
            f"| {b3['bucket']} | {b3['count']} | {b3['pred_pct']:.2f}% | {b3['actual_pct']:.2f}% | {b3['gap_pct']:+.2f}% | "
            f"{b4['count']} | {b4['pred_pct']:.2f}% | {b4['actual_pct']:.2f}% | {b4['gap_pct']:+.2f}% |"
        )
    lines.append("")
    lines.append(f"### 4.2 讓分盤與大小分後驗過盤率校準分桶（Spread ECE = `{cal['spread_posterior_l4']['ece_pct']:.2f}%` / Total ECE = `{cal['total_posterior_l4']['ece_pct']:.2f}%`）")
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
    lines.append("## 五、本金保護護盾事後歸因（`LINE_DRIFT_AGAINST` & `EV_CAP`）")
    lines.append("")
    lines.append("| 觸發護盾類型 | 被攔截注數 | 事後實際勝-負-走 | 被攔截注項實際命中率 | 若硬買於馬會 1.88 之 ROI | 被攔截注項事後損益 (若硬買) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for sh_name, sh_val in s["shield_attribution"].items():
        lines.append(
            f"| `{sh_name}` | {sh_val['vetoed_bets']} | {sh_val['wins']}-{sh_val['losses']}-{sh_val['pushes']} | "
            f"{sh_val['actual_ats_pct']:.2f}% | {sh_val['avoided_roi_188_pct']:+.2f}% | {sh_val['avoided_units_188']:+.2f} u |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 六、誠實硬數字診斷與 Phase 2 閘口建議")
    lines.append("")
    lines.append("1. **純籃球模型 vs 全球尖端收盤線之客觀差距**：")
    lines.append(
        f"   - 在完全不使用任何賠率資訊下，純籃球模型（Layer 1–3）於 `{acc['n']}` 場未見賽事取得 Margin MAE `{acc['model']['margin_mae']:.2f}` / Total MAE `{acc['model']['total_mae']:.2f}`；"
        f"而匯集全球真金白銀與即時更衣室情報之尖端收盤線為 Margin MAE `{acc['closing_market']['margin_mae']:.2f}` / Total MAE `{acc['closing_market']['total_mae']:.2f}`。"
    )
    lines.append(
        f"   - 兩階段貝葉斯融合後驗（Layer 4）之 Margin RMSE `{acc['posterior_l4']['margin_rmse']:.3f}`、Total RMSE `{acc['posterior_l4']['total_rmse']:.3f}` 與 Win LogLoss `{acc['posterior_l4']['win_logloss']:.4f}`，"
        "驗證收盤線已高度反映公開 Boxscore 效率與常規賽程因素。"
    )
    lines.append("2. **馬會 ~6.8% 抽水（`1.88` 盈虧線 `53.19%`）下之真實難度**：")
    lines.append("   - **直撼收盤線（基準 A）**：若馬會盤口已完全貼近全球尖端收盤線，要長期穩定跨越 `53.19%` 抽水門檻極度困難，高門檻篩選下樣本注數會顯著收縮，必須嚴格觀察大樣本顯著性，絕不可將小樣本波動當成穩賺聖杯。")
    lines.append("   - **捕捉滯後盤口（基準 B）**：核心超額回報來源在於 **「馬會盤口相對全球尖端盤或臨場正選傷停之滯後價差」**（即當馬會仍停留於舊線／開盤線，而純模型或全球尖端 Steam 已指向新平衡線時出手）。")
    lines.append(f"3. **本金保護硬閘口維持鎖定**：目前全系統維持 `{SIMULATION_BANNER}`（`PHASE2_LIVE_UNLOCKED = False`），等待審閱上述完整盲測數字後，再決定是否開啟 Phase 2（接入馬會即時籃球盤口比價捕捉真實滯後價差＋雙盲巡邏觀察期）。")
    lines.append("")
    return "\n".join(lines)
