"""Phase 2 單元測試：Brisbane AEST 時區、雙盲資料包零預測洩漏、SVG 圖表、通知水印與巡邏階段."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from argon_nba.autopilot import classify_stage
from argon_nba.layer1_ratings import Layer1EfficiencyEngine
from argon_nba.layer2_situational import Layer2SituationalEngine
from argon_nba.live_feeds import LiveUpcomingGame, normalize_team_abbr
from argon_nba.notify import send_muse_email, send_telegram_message
from argon_nba.raw_packet import generate_daily_raw_packet
from argon_nba.results_chart import compute_paper_stats, render_results_markdown, render_results_svg
from argon_nba.safety_gate import (
    PHASE2_LIVE_UNLOCKED,
    SIMULATION_BANNER,
    format_brisbane,
    to_brisbane,
)


class TestPhase2PaperPatrol(unittest.TestCase):
    def test_brisbane_timezone_utc_plus_10_no_dst(self) -> None:
        """驗證澳洲布里斯本時區（UTC+10 AEST，全年無夏令時間）精確轉換."""
        # 2027-01-02 18:00 UTC (NBA 美東下午 1pm) -> 布里斯本 2027-01-03 04:00 AEST
        dt_summer = to_brisbane("2027-01-02T18:00:00Z")
        self.assertEqual(dt_summer.strftime("%Y-%m-%d %H:%M"), "2027-01-03 04:00")
        self.assertEqual(format_brisbane("2027-01-03T00:00:00Z", "%Y-%m-%d %H:%M AEST"), "2027-01-03 10:00 AEST")
        # 驗證 7 月冬令期間同樣為 UTC+10（布里斯本無 DST）
        self.assertEqual(format_brisbane("2027-07-02T14:00:00Z", "%Y-%m-%d %H:%M AEST"), "2027-07-03 00:00 AEST")

    def test_stage_classification_and_team_normalization(self) -> None:
        self.assertEqual(classify_stage(30.0), "T30M")
        self.assertEqual(classify_stage(90.0), "T90M")
        self.assertEqual(classify_stage(360.0), "T6H")
        self.assertEqual(classify_stage(720.0), "EARLY")
        self.assertEqual(normalize_team_abbr("Golden State Warriors"), "GS")
        self.assertEqual(normalize_team_abbr("New York Knicks"), "NY")
        self.assertEqual(normalize_team_abbr("Utah Jazz"), "UTAH")
        self.assertEqual(normalize_team_abbr("San Antonio Spurs"), "SA")

    def test_double_blind_raw_packet_contains_zero_model_predictions(self) -> None:
        """雙盲 `daily_raw_packet.md` 必須 100% 隱藏模型預測分差、總分、EV 及 BET_SIMULATED 結論."""
        sample_game = LiveUpcomingGame(
            game_id="99999",
            season=2027,
            season_type=2,
            game_utc="2027-01-03T00:00:00Z",
            game_date_et="2027-01-02",
            tipoff_brisbane_str="01-03 10:00 AEST",
            minutes_to_tipoff=360.0,
            home_team="DEN",
            away_team="NY",
            home_team_id="7",
            away_team_id="18",
            neutral_site=False,
            venue_city="Denver",
            venue_state="CO",
            home_injuries=({"player_id": "1", "name": "Test Player", "status": "Out", "detail": "Knee"},),
            away_injuries=(),
            home_confirmed_starters=(),
            away_confirmed_starters=(),
            starters_confirmed=False,
            market_snapshot={
                "market_sharp_provider": "Pinnacle",
                "market_retail_source": "DraftKings (模擬馬會 1.88)",
                "market_spread_home_open": -4.0,
                "market_sharp_spread_home": -4.5,
                "market_retail_spread_home": -4.0,
                "market_sharp_spread_home_novig": 0.512,
                "market_total_open": 226.5,
                "market_sharp_total": 226.0,
                "market_retail_total": 226.5,
                "market_sharp_over_novig": 0.495,
            },
        )
        l1_snap = Layer1EfficiencyEngine().build_snapshot([], "2027-01-02T18:00:00Z", 2027)
        l2_eng = Layer2SituationalEngine()
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "daily_raw_packet.md"
            md = generate_daily_raw_packet(
                upcoming_games=[sample_game],
                l1_snap=l1_snap,
                l2_engine=l2_eng,
                pure_history=[],
                feed_meta={"pinnacle_live_count": 10},
                now_utc=datetime(2027, 1, 2, 14, 0, tzinfo=timezone.utc),
                out_path=out_p,
            )
            self.assertIn(SIMULATION_BANNER, md)
            self.assertIn("Brisbane AEST", md)
            self.assertIn("高原主場", md)
            # 嚴禁洩漏模型推論、EV 或買入裁決
            for forbidden in ("BET_SIMULATED", "ev_hkjc", "mu_margin", "模型預測主", "🟢 模擬候選"):
                self.assertNotIn(forbidden, md)

    def test_svg_chart_and_results_markdown_valid_xml(self) -> None:
        """驗證紙上戰績 SVG 向量圖為合法 XML 且帶本金保護水印與正確統計."""
        rows = [
            {
                "tipoff_brisbane": "01-03 10:00 AEST",
                "stage": "T30M",
                "matchup": "NY @ DEN",
                "pool": "TOTAL",
                "side": "UNDER",
                "taken_line": 226.5,
                "sharp_line": 225.0,
                "line_lag_pts": 1.5,
                "ev_hkjc_pct": 3.4,
                "final_away_score": 108,
                "final_home_score": 112,
                "status": "SETTLED",
                "result": "WIN",
                "pnl_hkjc_u": 0.88,
                "pnl_us_u": 0.9091,
                "clv_pct": 2.4,
            },
            {
                "tipoff_brisbane": "01-03 11:00 AEST",
                "stage": "T30M",
                "matchup": "LAL @ CHI",
                "pool": "SPREAD",
                "side": "HOME",
                "taken_line": 7.5,
                "sharp_line": 6.5,
                "line_lag_pts": 1.0,
                "ev_hkjc_pct": 2.6,
                "status": "PENDING",
            },
        ]
        st = compute_paper_stats(rows)
        self.assertEqual(st["wins"], 1)
        self.assertEqual(st["pending_count"], 1)
        self.assertAlmostEqual(st["net_u_hkjc"], 0.88, places=2)

        with tempfile.TemporaryDirectory() as td:
            svg_p = Path(td) / "results_chart.svg"
            md_p = Path(td) / "results.md"
            now_utc = datetime(2027, 1, 2, 14, 0, tzinfo=timezone.utc)
            svg_txt = render_results_svg(rows, now_utc, svg_p)
            md_txt = render_results_markdown(rows, now_utc, md_p)

            root = ET.fromstring(svg_txt)
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIn(SIMULATION_BANNER, svg_txt)
            self.assertIn("Brisbane AEST", svg_txt)
            self.assertIn(SIMULATION_BANNER, md_txt)

    def test_notify_dry_run_and_hard_gate_remains_locked(self) -> None:
        self.assertFalse(PHASE2_LIVE_UNLOCKED)
        tg = send_telegram_message("測試訊息", dry_run=True)
        self.assertFalse(tg["sent"])
        self.assertEqual(tg["reason"], "dry_run")
        ms = send_muse_email("測試主題", "測試正文", dry_run=True)
        self.assertFalse(ms["sent"])
        self.assertEqual(ms["reason"], "dry_run")


if __name__ == "__main__":
    unittest.main()
