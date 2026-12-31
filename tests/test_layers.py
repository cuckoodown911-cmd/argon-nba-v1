"""四層量化模型數學性質、季後賽降速、條件式護盾、馬會 Line Lag EV 接口與本金保護閘口單元測試."""

from __future__ import annotations

import unittest

from argon_nba.layer1_ratings import Layer1EfficiencyEngine, estimate_possessions
from argon_nba.layer2_situational import Layer2SituationalEngine
from argon_nba.layer3_simulator import (
    Layer3GaussianSimulator,
    SimulatorCalibration,
)
from argon_nba.layer4_decision import (
    Layer4BayesianDecisionEngine,
    Layer4Config,
    evaluate_hkjc_lag_ev,
)
from argon_nba.safety_gate import (
    PHASE2_LIVE_UNLOCKED,
    SIMULATION_BANNER,
    ForbiddenPoolError,
    LiveTradingLockedError,
    assert_allowed_pool,
    assert_live_push_allowed,
    format_protected_header,
)
from argon_nba.schema import (
    LINEUP_MODE_CLOSE_T30M,
    PregameContext,
    PregameLineupInfo,
)


def _make_game(
    gid: str,
    date_et: str,
    utc: str,
    home: str,
    away: str,
    h_pts: int,
    a_pts: int,
    ot_periods: int = 0,
    star_active: bool = True,
) -> dict:
    h_players = [
        {
            "player_id": f"{home}_STAR",
            "name": f"{home} Superstar",
            "pos": "F",
            "starter": star_active,
            "did_not_play": not star_active,
            "dnp_reason": "" if star_active else "INJURY",
            "minutes": 36.0 if star_active else 0.0,
            "pts": 32 if star_active else 0,
            "fgm": 12 if star_active else 0,
            "fga": 20 if star_active else 0,
            "tpm": 4 if star_active else 0,
            "tpa": 9 if star_active else 0,
            "ftm": 4 if star_active else 0,
            "fta": 5 if star_active else 0,
            "oreb": 2,
            "dreb": 7,
            "reb": 9,
            "ast": 9 if star_active else 0,
            "stl": 2,
            "blk": 1,
            "tov": 2,
            "pf": 2,
            "plus_minus": 14 if star_active else 0,
        },
    ]
    for i in range(1, 8):
        h_players.append({
            "player_id": f"{home}_P{i}",
            "name": f"{home} Role {i}",
            "pos": "G",
            "starter": i <= 4,
            "did_not_play": False,
            "dnp_reason": "",
            "minutes": 29.0,
            "pts": 11,
            "fgm": 4,
            "fga": 10,
            "tpm": 1,
            "tpa": 4,
            "ftm": 2,
            "fta": 2,
            "oreb": 1,
            "dreb": 3,
            "reb": 4,
            "ast": 2,
            "stl": 1,
            "blk": 0,
            "tov": 1,
            "pf": 2,
            "plus_minus": 1,
        })
    return {
        "game_id": gid,
        "season": 2025,
        "season_type": 2,
        "game_utc": utc,
        "game_date_et": date_et,
        "neutral_site": False,
        "venue_city": "Denver" if home == "DEN" else "Boston",
        "venue_state": "CO" if home == "DEN" else "MA",
        "is_overtime": ot_periods > 0,
        "ot_periods": ot_periods,
        "home_team": home,
        "away_team": away,
        "home_score": h_pts,
        "away_score": a_pts,
        "home_box": {
            "fgm": 43, "fga": 88, "tpm": 14, "tpa": 38, "ftm": 18, "fta": 22,
            "oreb": 10, "dreb": 35, "reb": 45, "ast": 27, "stl": 8, "blk": 5, "tov": 12, "pf": 18,
        },
        "away_box": {
            "fgm": 38, "fga": 88, "tpm": 11, "tpa": 36, "ftm": 15, "fta": 20,
            "oreb": 9, "dreb": 31, "reb": 40, "ast": 22, "stl": 6, "blk": 4, "tov": 14, "pf": 19,
        },
        "home_players": h_players,
        "away_players": [],
    }


class TestLayersAndSafetyGate(unittest.TestCase):
    def test_bankroll_protection_hard_gate(self) -> None:
        """Phase 1.5 本金保護硬閘口必須維持鎖死實盤推送並攔截串關與獨贏池."""
        self.assertFalse(PHASE2_LIVE_UNLOCKED)
        with self.assertRaises(LiveTradingLockedError):
            assert_live_push_allowed()

        self.assertEqual(assert_allowed_pool("spread"), "SPREAD")
        self.assertEqual(assert_allowed_pool("TOTAL"), "TOTAL")
        for forbidden in ("PARLAY", "ALL_UP", "MONEYLINE", "PROPS"):
            with self.assertRaises(ForbiddenPoolError):
                assert_allowed_pool(forbidden)

        hdr = format_protected_header("盲測摘要")
        self.assertTrue(hdr.startswith(SIMULATION_BANNER))

    def test_layer1_decoupled_short_baseline_and_ot_pace_normalization(self) -> None:
        """驗證短半衰期（11 日）聯盟得分基準快速跟貼吹罰尺度下降，且加時不虛增 48 分鐘 Pace."""
        games = [
            _make_game("1", "2024-11-01", "2024-11-01T23:00:00Z", "BOS", "DET", 126, 118),
            _make_game("2", "2024-11-05", "2024-11-05T23:00:00Z", "WSH", "DET", 124, 122, ot_periods=2),
            # 30 日後吹罰尺度突變收緊，聯盟每場得分急降
            _make_game("3", "2024-12-08", "2024-12-08T23:00:00Z", "BOS", "WSH", 104, 96),
            _make_game("4", "2024-12-10", "2024-12-10T23:00:00Z", "DET", "WSH", 102, 98),
            _make_game("5", "2024-12-12", "2024-12-12T23:00:00Z", "BOS", "DET", 106, 94),
        ]
        poss = estimate_possessions(games[0]["home_box"], games[0]["away_box"])
        expected_poss = 0.5 * (88 - 10 + 12 + 0.44 * 22) + 0.5 * (88 - 9 + 14 + 0.44 * 20)
        self.assertAlmostEqual(poss, expected_poss, places=3)

        eng = Layer1EfficiencyEngine(half_life_days=40.0, baseline_half_life_days=11.0, ridge_eff=4.0)
        snap = eng.build_snapshot(games, "2024-12-14T00:00:00Z", 2025)
        self.assertGreater(snap.get_team("BOS").net_rtg_adj, snap.get_team("DET").net_rtg_adj)
        # 短半衰期 league_ortg 必須低於長窗 league_ortg_long，反映近期吹罰降分
        self.assertLess(snap.league_ortg, snap.league_ortg_long)

    def test_layer2_b2b_3in4_altitude_star_absence_and_pace_impact(self) -> None:
        """驗證客場 B2B + 3-in-4 疲勞、丹佛高原主場、Top-8 球星缺陣扣分及對 Pace 邊際影響."""
        hist = [
            _make_game("1", "2024-11-01", "2024-11-01T23:00:00Z", "DEN", "UTAH", 118, 104),
            _make_game("2", "2024-11-03", "2024-11-03T23:00:00Z", "DEN", "OKC", 115, 110),
            _make_game("3", "2024-11-05", "2024-11-05T23:00:00Z", "DEN", "LAL", 120, 108),
            _make_game("4", "2024-11-04", "2024-11-04T23:00:00Z", "GS", "BOS", 110, 112),
            _make_game("5", "2024-11-06", "2024-11-06T23:00:00Z", "SAC", "BOS", 109, 111),
        ]
        l2 = Layer2SituationalEngine()
        bos_fat = l2.compute_team_fatigue("BOS", is_home=False, target_date_et="2024-11-07", history_games=hist)
        self.assertTrue(bos_fat.is_b2b)
        self.assertTrue(bos_fat.is_away_b2b)
        self.assertTrue(bos_fat.is_3_in_4)
        self.assertLess(bos_fat.margin_impact, -2.5)

        full_ids = tuple(["DEN_STAR"] + [f"DEN_P{i}" for i in range(1, 8)])
        no_star_ids = tuple([f"DEN_P{i}" for i in range(1, 8)])

        ctx_full = PregameContext(
            game_id="10", season=2025, season_type=2,
            game_utc="2024-11-07T23:00:00Z", game_date_et="2024-11-07",
            home_team="DEN", away_team="BOS", home_team_id="7", away_team_id="2",
            neutral_site=False, venue_city="Denver", venue_state="CO",
            home_lineup=PregameLineupInfo(full_ids, full_ids[:5], (), (), LINEUP_MODE_CLOSE_T30M),
            away_lineup=PregameLineupInfo((), (), (), (), LINEUP_MODE_CLOSE_T30M),
            lineup_mode=LINEUP_MODE_CLOSE_T30M,
        )
        ctx_no_star = PregameContext(
            game_id="10", season=2025, season_type=2,
            game_utc="2024-11-07T23:00:00Z", game_date_et="2024-11-07",
            home_team="DEN", away_team="BOS", home_team_id="7", away_team_id="2",
            neutral_site=False, venue_city="Denver", venue_state="CO",
            home_lineup=PregameLineupInfo(no_star_ids, no_star_ids[:5], ("DEN_STAR",), (), LINEUP_MODE_CLOSE_T30M),
            away_lineup=PregameLineupInfo((), (), (), (), LINEUP_MODE_CLOSE_T30M),
            lineup_mode=LINEUP_MODE_CLOSE_T30M,
        )
        adj_full = l2.evaluate(ctx_full, hist)
        adj_missing = l2.evaluate(ctx_no_star, hist)

        self.assertGreater(adj_full.altitude_home_bonus, 1.5)
        self.assertFalse(adj_full.has_confirmed_top8_absence)
        self.assertTrue(adj_missing.has_confirmed_top8_absence)
        self.assertLess(adj_missing.home_lineup_adj.delta_margin, adj_full.home_lineup_adj.delta_margin - 0.8)
        # 高助攻推進球星缺陣，球隊預期節奏亦應微幅放緩
        self.assertLess(adj_missing.home_lineup_adj.delta_pace, adj_full.home_lineup_adj.delta_pace)

    def test_layer3_playoff_slowdown_ot_tail_and_probability_conservation(self) -> None:
        """驗證季後賽 `season_type=3` 顯著壓低預期 Pace 與 Total，且三態機率嚴格總和為 1."""
        l1 = Layer1EfficiencyEngine().build_snapshot([], "2024-11-07T23:00:00Z", 2025)
        ctx_reg = PregameContext(
            game_id="99", season=2025, season_type=2,
            game_utc="2024-11-07T23:00:00Z", game_date_et="2024-11-07",
            home_team="BOS", away_team="NY", home_team_id="2", away_team_id="18",
            neutral_site=True, venue_city="Paris", venue_state="",
            home_lineup=PregameLineupInfo(), away_lineup=PregameLineupInfo(),
        )
        ctx_po = PregameContext(
            game_id="100", season=2025, season_type=3,
            game_utc="2025-05-01T23:00:00Z", game_date_et="2025-05-01",
            home_team="BOS", away_team="NY", home_team_id="2", away_team_id="18",
            neutral_site=True, venue_city="Boston", venue_state="MA",
            home_lineup=PregameLineupInfo(), away_lineup=PregameLineupInfo(),
        )
        l2_eng = Layer2SituationalEngine()
        sim = Layer3GaussianSimulator(SimulatorCalibration())

        pred_reg = sim.simulate(ctx_reg, l1, l2_eng.evaluate(ctx_reg, []))
        pred_po = sim.simulate(ctx_po, l1, l2_eng.evaluate(ctx_po, []))

        self.assertFalse(pred_reg.is_playoff)
        self.assertTrue(pred_po.is_playoff)
        self.assertLess(pred_po.expected_pace_48, pred_reg.expected_pace_48 - 2.5)
        self.assertLess(pred_po.median_total_final, pred_reg.median_total_final - 8.0)

        self.assertAlmostEqual(pred_reg.win_prob_home, 0.5, places=5)
        self.assertTrue(pred_reg.is_close_game_ot_regime)
        self.assertAlmostEqual(pred_reg.prob_total_over(pred_reg.median_total_final + 0.0001).win_prob, 0.5, delta=0.01)

        for line in (-4.5, -4.0, 0.0, 3.0, 3.5):
            h_cov = pred_reg.prob_home_covers(line)
            a_cov = pred_reg.prob_away_covers(line)
            self.assertAlmostEqual(h_cov.win_prob + h_cov.push_prob + h_cov.loss_prob, 1.0, places=6)
            self.assertAlmostEqual(h_cov.win_prob, a_cov.loss_prob, places=6)

    def test_layer4_conditional_blind_spot_cap_and_hkjc_lag_ev_interface(self) -> None:
        """驗證條件式 `MODEL_BLIND_SPOT_CAP`（無核心傷停 6.5 分攔截 vs Top-8 缺陣+Steam 放寬至 12 分）及 `evaluate_hkjc_lag_ev` 接口."""
        l1 = Layer1EfficiencyEngine().build_snapshot([], "2024-11-07T23:00:00Z", 2025)
        ctx = PregameContext(
            game_id="101", season=2025, season_type=2,
            game_utc="2024-11-07T23:00:00Z", game_date_et="2024-11-07",
            home_team="BOS", away_team="NY", home_team_id="2", away_team_id="18",
            neutral_site=False, venue_city="Boston", venue_state="MA",
            home_lineup=PregameLineupInfo(), away_lineup=PregameLineupInfo(),
        )
        pred = Layer3GaussianSimulator().simulate(ctx, l1, Layer2SituationalEngine().evaluate(ctx, []))
        # pred.mu_margin_final 約 +2.3 分
        l4 = Layer4BayesianDecisionEngine(Layer4Config(model_weight_spread=0.35, min_ev_threshold=0.01))

        # 1. 逆風漂移 > 0.5 分 -> LINE_DRIFT_AGAINST
        mkt_drift = {
            "market_spread_home_open": -1.5,
            "market_spread_home_close": 2.5,
            "market_spread_home_odds_close": -115,
            "market_spread_away_odds_close": -105,
        }
        ev_drift = l4.evaluate_game(pred, mkt_drift, has_confirmed_top8_absence=False)
        self.assertEqual(ev_drift.spread_decision.veto_shield, "LINE_DRIFT_AGAINST")

        # 2. 模型 (+2.3) vs 收盤主受讓 +6.5 (市場隱含 -6.5，乖離 ~8.8 分 > 6.5 分，且有 +1.0 分同向 Steam 由 +7.5 -> +6.5)：
        #    (a) 無已確認 Top-8 核心缺陣 -> 必須觸發 MODEL_BLIND_SPOT_CAP 攔截！
        #    (b) 有已確認 Top-8 核心缺陣 + 同向 Steam -> 放寬至 12.0 分，不應被 MODEL_BLIND_SPOT_CAP 誤殺！
        mkt_gap_88 = {
            "market_spread_home_open": 7.5,
            "market_spread_home_close": 6.5,
            "market_spread_home_odds_close": -110,
            "market_spread_away_odds_close": -110,
        }
        ev_no_inj = l4.evaluate_game(pred, mkt_gap_88, has_confirmed_top8_absence=False)
        self.assertEqual(ev_no_inj.spread_decision.action, "PASS")
        self.assertEqual(ev_no_inj.spread_decision.veto_shield, "MODEL_BLIND_SPOT_CAP")

        ev_with_inj = l4.evaluate_game(pred, mkt_gap_88, has_confirmed_top8_absence=True)
        self.assertTrue(ev_with_inj.spread_decision.injury_steam_relaxed)
        self.assertEqual(ev_with_inj.spread_decision.action, "BET_SIMULATED")
        self.assertEqual(ev_with_inj.spread_decision.veto_shield, "")

        # 3. 驗證預置馬會 Line Lag EV 接口 evaluate_hkjc_lag_ev(...)
        # 尖端盤已跳至主讓 -5.5 (去水勝率 50.5%)，馬會仍滯後於主讓 -3.5 @ 1.88 (+2.0 分滯後優勢)
        lag_bet = evaluate_hkjc_lag_ev(
            0.505,
            0.565,
            0.12,
            -3.5,
            -5.5,
            1.88,
            pool="SPREAD",
            side="HOME",
            sigma=13.5,
            steam_for_side_pts=1.5,
        )
        self.assertEqual(lag_bet.banner, SIMULATION_BANNER)
        self.assertAlmostEqual(lag_bet.line_lag_pts, 2.0, places=3)
        self.assertGreater(lag_bet.sharp_translated_prob_at_hkjc, 0.55)
        self.assertGreater(lag_bet.ev_hkjc, 0.04)
        self.assertEqual(lag_bet.action, "BET_SIMULATED")

        # 若馬會已追平尖端盤 -5.5 @ 1.88 (line_lag_pts = 0.0)，在 6.8% 抽水下應為負 EV -> PASS
        no_lag = evaluate_hkjc_lag_ev(
            0.500,
            0.510,
            0.10,
            -5.5,
            -5.5,
            1.88,
            pool="SPREAD",
            side="HOME",
            sigma=13.5,
        )
        self.assertEqual(no_lag.line_lag_pts, 0.0)
        self.assertLess(no_lag.ev_hkjc, 0.0)
        self.assertEqual(no_lag.action, "PASS")
        self.assertEqual(no_lag.veto_shield, "BELOW_MIN_EV")


if __name__ == "__main__":
    unittest.main()
