"""四層量化模型數學性質、OT 尾部修正、風控護盾與本金保護硬閘口單元測試."""

from __future__ import annotations

import unittest

from argon_nba.layer1_ratings import Layer1EfficiencyEngine, estimate_possessions
from argon_nba.layer2_situational import Layer2SituationalEngine
from argon_nba.layer3_simulator import (
    Layer3GaussianSimulator,
    SimulatorCalibration,
)
from argon_nba.layer4_decision import Layer4BayesianDecisionEngine, Layer4Config
from argon_nba.safety_gate import (
    PHASE2_LIVE_UNLOCKED,
    SIMULATION_BANNER,
    ForbiddenPoolError,
    LiveTradingLockedError,
    assert_allowed_pool,
    assert_live_push_allowed,
    format_protected_header,
)
from argon_nba.schema import PregameContext, PregameLineupInfo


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
            "ast": 8 if star_active else 0,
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
        """Phase 1 本金保護硬閘口必須鎖死實盤推送並攔截串關與獨贏池."""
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

    def test_layer1_ot_pace_normalization_and_opponent_rating(self) -> None:
        """加時賽事標準化為 48 分鐘節奏後不應虛增 Pace；強隊 ORtg/NetRtg 應顯著高於弱隊."""
        g1 = _make_game("1", "2024-11-01", "2024-11-01T23:00:00Z", "BOS", "DET", 120, 100, ot_periods=0)
        g2 = _make_game("2", "2024-11-03", "2024-11-03T23:00:00Z", "BOS", "WSH", 122, 98, ot_periods=0)
        g3 = _make_game("3", "2024-11-05", "2024-11-05T23:00:00Z", "WSH", "DET", 108, 106, ot_periods=2)

        poss = estimate_possessions(g1["home_box"], g1["away_box"])
        expected_poss = 0.5 * (88 - 10 + 12 + 0.44 * 22) + 0.5 * (88 - 9 + 14 + 0.44 * 20)
        self.assertAlmostEqual(poss, expected_poss, places=3)

        eng = Layer1EfficiencyEngine(half_life_days=40.0)
        snap = eng.build_snapshot([g1, g2, g3], "2024-11-07T00:00:00Z", 2025)
        self.assertGreater(snap.get_team("BOS").net_rtg_adj, snap.get_team("DET").net_rtg_adj)
        # g3 為 2OT（58 分鐘），48 分鐘節奏應被壓回合理範圍而非破百暴衝
        self.assertLess(snap.get_team("WSH").pace_adj, 105.0)

    def test_layer2_b2b_3in4_altitude_and_star_absence(self) -> None:
        """驗證客場 B2B + 3-in-4 疲勞、丹佛高原主場加成、以及核心球星缺陣扣分（含傷停與 T-30m 兩種模式）."""
        hist = [
            _make_game("1", "2024-11-01", "2024-11-01T23:00:00Z", "DEN", "UTAH", 118, 104),
            _make_game("2", "2024-11-03", "2024-11-03T23:00:00Z", "DEN", "OKC", 115, 110),
            _make_game("3", "2024-11-05", "2024-11-05T23:00:00Z", "DEN", "LAL", 120, 108),
            # BOS 於 11-04、11-06、11-07 構成客場 B2B + 4 日 3 賽 (3-in-4)
            _make_game("4", "2024-11-04", "2024-11-04T23:00:00Z", "GS", "BOS", 110, 112),
            _make_game("5", "2024-11-06", "2024-11-06T23:00:00Z", "SAC", "BOS", 109, 111),
        ]
        l2 = Layer2SituationalEngine()
        bos_fat = l2.compute_team_fatigue("BOS", is_home=False, target_date_et="2024-11-07", history_games=hist)
        self.assertTrue(bos_fat.is_b2b)
        self.assertTrue(bos_fat.is_away_b2b)
        self.assertTrue(bos_fat.is_3_in_4)
        self.assertLess(bos_fat.margin_impact, -2.5)

        # 測試 DEN 超級球星於 T-30m 缺席 vs 全員齊整
        full_ids = tuple([f"DEN_STAR"] + [f"DEN_P{i}" for i in range(1, 8)])
        no_star_ids = tuple([f"DEN_P{i}" for i in range(1, 8)])

        ctx_full = PregameContext(
            game_id="10", season=2025, season_type=2,
            game_utc="2024-11-07T23:00:00Z", game_date_et="2024-11-07",
            home_team="DEN", away_team="BOS", home_team_id="7", away_team_id="2",
            neutral_site=False, venue_city="Denver", venue_state="CO",
            home_lineup=PregameLineupInfo(full_ids, full_ids[:5], (), ()),
            away_lineup=PregameLineupInfo((), (), (), ()),
        )
        ctx_no_star = PregameContext(
            game_id="10", season=2025, season_type=2,
            game_utc="2024-11-07T23:00:00Z", game_date_et="2024-11-07",
            home_team="DEN", away_team="BOS", home_team_id="7", away_team_id="2",
            neutral_site=False, venue_city="Denver", venue_state="CO",
            home_lineup=PregameLineupInfo(no_star_ids, no_star_ids[:5], ("DEN_STAR",), ()),
            away_lineup=PregameLineupInfo((), (), (), ()),
        )
        adj_full = l2.evaluate(ctx_full, hist)
        adj_missing = l2.evaluate(ctx_no_star, hist)

        # 丹佛主場且客隊 B2B，高原加成應顯著大於 +1.5 分
        self.assertGreater(adj_full.altitude_home_bonus, 1.5)
        # 球星缺陣後主隊預期分差必須顯著下調
        self.assertLess(adj_missing.home_lineup_adj.delta_margin, adj_full.home_lineup_adj.delta_margin - 0.8)
        self.assertTrue(len(adj_missing.home_lineup_adj.missing_key_players) >= 1)

        # 同步測試賽前傷停名單模式（無 T-30m active_ids，僅提供 out_player_ids）
        inj_only_lineup = PregameLineupInfo((), (), ("DEN_STAR",), ())
        inj_adj = l2.evaluate_team_lineup("DEN", inj_only_lineup, hist, "2024-11-07T23:00:00Z")
        self.assertEqual(inj_adj.mode_used, "PREGAME_INJURY_REPORT")
        self.assertLess(inj_adj.delta_margin, -0.8)

    def test_layer3_gaussian_ot_tail_and_probability_conservation(self) -> None:
        """驗證接近賽事 `|μ_margin| <= 3.5` 啟動 OT 右尾總分增益，且半盤／整數盤三態機率嚴格總和為 1."""
        l1 = Layer1EfficiencyEngine().build_snapshot([], "2024-11-07T23:00:00Z", 2025)
        ctx = PregameContext(
            game_id="99", season=2025, season_type=2,
            game_utc="2024-11-07T23:00:00Z", game_date_et="2024-11-07",
            home_team="BOS", away_team="NY", home_team_id="2", away_team_id="18",
            neutral_site=True, venue_city="Paris", venue_state="",
            home_lineup=PregameLineupInfo((), (), (), ()),
            away_lineup=PregameLineupInfo((), (), (), ()),
        )
        l2 = Layer2SituationalEngine().evaluate(ctx, [])
        sim = Layer3GaussianSimulator(SimulatorCalibration())
        pred = sim.simulate(ctx, l1, l2)

        # 中立場均勢對決：μ_margin_reg == 0 => 勝率嚴格 0.5，且屬於接近賽事 OT 區間
        self.assertAlmostEqual(pred.mu_margin_reg, 0.0, places=5)
        self.assertAlmostEqual(pred.win_prob_home, 0.5, places=5)
        self.assertTrue(pred.is_close_game_ot_regime)
        self.assertGreater(pred.mu_total_final, pred.mu_total_reg + 1.0)
        # 於常規總分均值處，因 OT 右偏長尾，大盤 Over 機率必須顯著大於 50%！
        over_at_reg_mean = pred.prob_total_over(pred.mu_total_reg + 0.5 if pred.mu_total_reg % 1 == 0 else pred.mu_total_reg)
        if abs(pred.mu_total_reg - round(pred.mu_total_reg)) > 0.1:
            self.assertGreater(pred.prob_total_over(pred.mu_total_reg).win_prob, 0.51)

        # 半盤與整數盤三態機率守恆測試
        for line in (-4.5, -4.0, 0.0, 3.0, 3.5):
            h_cov = pred.prob_home_covers(line)
            a_cov = pred.prob_away_covers(line)
            self.assertAlmostEqual(h_cov.win_prob + h_cov.push_prob + h_cov.loss_prob, 1.0, places=6)
            self.assertAlmostEqual(h_cov.win_prob, a_cov.loss_prob, places=6)
            self.assertAlmostEqual(h_cov.push_prob, a_cov.push_prob, places=6)
            if abs(line) > 0.1 and abs(line - round(line)) < 1e-6:
                self.assertGreater(h_cov.push_prob, 0.01)

        for tline in (224.0, 224.5):
            ov = pred.prob_total_over(tline)
            un = pred.prob_total_under(tline)
            self.assertAlmostEqual(ov.win_prob + ov.push_prob + ov.loss_prob, 1.0, places=6)
            self.assertAlmostEqual(ov.win_prob, un.loss_prob, places=6)

    def test_layer4_shields_line_drift_against_and_ev_cap(self) -> None:
        """驗證 Layer 4 之 `LINE_DRIFT_AGAINST` 逆風護盾與 `EV_CAP_WINNERS_CURSE` 上限帽."""
        l1 = Layer1EfficiencyEngine().build_snapshot([], "2024-11-07T23:00:00Z", 2025)
        ctx = PregameContext(
            game_id="101", season=2025, season_type=2,
            game_utc="2024-11-07T23:00:00Z", game_date_et="2024-11-07",
            home_team="BOS", away_team="NY", home_team_id="2", away_team_id="18",
            neutral_site=False, venue_city="Boston", venue_state="MA",
            home_lineup=PregameLineupInfo((), (), (), ()),
            away_lineup=PregameLineupInfo((), (), (), ()),
        )
        l2 = Layer2SituationalEngine().evaluate(ctx, [])
        pred = Layer3GaussianSimulator().simulate(ctx, l1, l2)  # 主場預期贏 ~2.3 分

        l4 = Layer4BayesianDecisionEngine(Layer4Config(model_weight_spread=0.45, min_ev_threshold=0.01))

        # 情境 1：模型看好主隊 (-2.3)，收盤主受讓 +3.5，但開盤原本係主讓 -1.5 -> 聰明錢狂砸客隊 5 分（逆風漂移！）
        mkt_drift_against = {
            "market_spread_home_open": -1.5,
            "market_spread_home_close": 3.5,
            "market_spread_home_odds_close": -115,
            "market_spread_away_odds_close": -105,
            "market_total_open": 225.5,
            "market_total_close": 225.5,
            "market_over_odds_close": -110,
            "market_under_odds_close": -110,
        }
        ev1 = l4.evaluate_game(pred, mkt_drift_against)
        self.assertIsNotNone(ev1.spread_decision)
        self.assertEqual(ev1.spread_decision.side, "HOME")
        self.assertEqual(ev1.spread_decision.action, "PASS")
        self.assertEqual(ev1.spread_decision.veto_shield, "LINE_DRIFT_AGAINST")

        # 情境 2：收盤線與模型差距超過 8.5 分（例如巨星臨場退賽未入模型），必須觸發 EV_CAP_WINNERS_CURSE
        mkt_extreme_gap = {
            "market_spread_home_open": 10.5,
            "market_spread_home_close": 10.5,
            "market_spread_home_odds_close": -110,
            "market_spread_away_odds_close": -110,
        }
        ev2 = l4.evaluate_game(pred, mkt_extreme_gap)
        self.assertEqual(ev2.spread_decision.action, "PASS")
        self.assertEqual(ev2.spread_decision.veto_shield, "EV_CAP_WINNERS_CURSE")


if __name__ == "__main__":
    unittest.main()
