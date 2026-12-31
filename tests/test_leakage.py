"""反時序洩漏（`< game_date`）、反賠率污染（`market_` 封死）及 `open_t6h` / `close_t30m` 陣容隔離單元測試."""

from __future__ import annotations

import ast
import copy
import gzip
import json
from pathlib import Path
import unittest

from argon_nba.layer1_ratings import Layer1EfficiencyEngine
from argon_nba.layer2_situational import Layer2SituationalEngine
from argon_nba.layer3_simulator import Layer3GaussianSimulator
from argon_nba.schema import (
    LINEUP_MODE_CLOSE_T30M,
    LINEUP_MODE_OPEN_T6H,
    PregameContext,
    PregameLineupInfo,
    filter_strict_historical_games,
    strip_market_fields,
    to_pregame_context,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestAntiOddsAndAntiLeakage(unittest.TestCase):
    """靜態 AST 掃描 ＋ 動態突變零影響（含 open_t6h 零目標場欄位與 close_t30m 剔除垃圾時間板凳）驗證."""

    def test_static_ast_zero_market_or_poisson_in_layers_1_to_3(self) -> None:
        """靜態語法樹掃描：Layer 1–3 源碼嚴禁出現任何 `market_` 欄位存取、賠率鍵名或泊松模型."""
        pure_layer_files = [
            REPO_ROOT / "argon_nba" / "layer1_ratings.py",
            REPO_ROOT / "argon_nba" / "layer2_situational.py",
            REPO_ROOT / "argon_nba" / "layer3_simulator.py",
        ]
        forbidden_substrings = (
            "market_",
            "pickcenter",
            "moneyline",
            "spreadodds",
            "overodds",
            "underodds",
            "overunder",
            "poisson",
        )
        allowed_guard_names = {"assert_no_market_fields"}

        for fpath in pure_layer_files:
            src = fpath.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(fpath))

            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mod = getattr(node, "module", "") or ""
                    self.assertNotIn("layer4", mod, f"{fpath.name} 嚴禁匯入 Layer 4")
                    self.assertNotIn("espn_client", mod, f"{fpath.name} 嚴禁匯入含賠率解析器之 espn_client")

                if isinstance(node, ast.Name):
                    if node.id in allowed_guard_names:
                        continue
                    low = node.id.lower()
                    for bad in forbidden_substrings:
                        self.assertNotIn(bad, low, f"{fpath.name} 發現違規識別字 {node.id!r}")

                if isinstance(node, ast.Attribute):
                    if node.attr in allowed_guard_names:
                        continue
                    low = node.attr.lower()
                    for bad in forbidden_substrings:
                        self.assertNotIn(bad, low, f"{fpath.name} 發現違規屬性存取 {node.attr!r}")

                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    low = node.value.lower()
                    for bad in ("market_", "pickcenter", "moneyline", "spreadodds", "overodds", "underodds"):
                        self.assertNotIn(bad, low, f"{fpath.name} 發現違規字串字面值 {node.value!r}")

    def test_unstripped_market_field_triggers_hard_assertion(self) -> None:
        """若未經 strip_market_fields 脫敏而直接把含 `market_` 記錄送入 Layer 1/2，必須即時拋出 AssertionError."""
        dirty_game = {
            "game_id": "1",
            "season": 2025,
            "game_utc": "2024-11-01T00:00:00Z",
            "game_date_et": "2024-10-31",
            "home_team": "BOS",
            "away_team": "NY",
            "home_score": 115,
            "away_score": 105,
            "home_box": {"fga": 88, "fgm": 42, "tpm": 15, "tpa": 38, "ftm": 16, "fta": 20, "oreb": 10, "dreb": 34, "tov": 12},
            "away_box": {"fga": 86, "fgm": 39, "tpm": 12, "tpa": 35, "ftm": 15, "fta": 19, "oreb": 9, "dreb": 31, "tov": 14},
            "home_players": [],
            "away_players": [],
            "market_spread_home_close": -6.5,
        }
        l1 = Layer1EfficiencyEngine()
        l2 = Layer2SituationalEngine()
        with self.assertRaises(AssertionError):
            l1.build_snapshot([dirty_game], "2024-11-05T00:00:00Z", 2025)
        with self.assertRaises(AssertionError):
            l2.compute_team_fatigue("BOS", True, "2024-11-05", [dirty_game])

    def test_open_t6h_target_boxscore_and_lineup_mutation_exact_zero_delta(self) -> None:
        """Phase 1.5 核心測試：`mode='open_t6h'` 下任意突變目標賽事之 `minutes`、`starter`、`active_player_ids`、全隊 DNP，Layer 1–3 輸出變動必須嚴格為 0.000000."""
        gz_path = REPO_ROOT / "data" / "historical" / "games_2025.jsonl.gz"
        self.assertTrue(gz_path.exists(), "必須先存在 games_2025.jsonl.gz")

        sample_games = []
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx >= 180:
                    break
                sample_games.append(json.loads(line))

        target_raw = sample_games[150]
        hist = filter_strict_historical_games(
            sample_games,
            before_game_utc=target_raw["game_utc"],
            before_date_et=target_raw["game_date_et"],
            strict_date_level=True,
        )

        l1_eng = Layer1EfficiencyEngine()
        l2_eng = Layer2SituationalEngine()
        l3_eng = Layer3GaussianSimulator()

        snap_base = l1_eng.build_snapshot(hist, target_raw["game_utc"], target_raw["season"])
        ctx_open_base = to_pregame_context(target_raw, mode=LINEUP_MODE_OPEN_T6H)
        adj_open_base = l2_eng.evaluate(ctx_open_base, hist, mode=LINEUP_MODE_OPEN_T6H)
        pred_open_base = l3_eng.simulate(ctx_open_base, snap_base, adj_open_base)

        # 突變 A：把目標場全部正選改為 False、所有主力改為 did_not_play=True / minutes=0，再塞入虛假球員
        mutated_raw = copy.deepcopy(target_raw)
        for pkey in ("home_players", "away_players"):
            for p in mutated_raw[pkey]:
                p["starter"] = False
                p["did_not_play"] = True
                p["minutes"] = 0.0
                p["pts"] = 0
            mutated_raw[pkey].append({
                "player_id": "FAKE_999999",
                "name": "Fake Walkon",
                "starter": True,
                "did_not_play": False,
                "minutes": 48.0,
                "pts": 100,
            })
        mutated_raw["home_injuries"] = [{"player_id": "4065648", "name": "Star", "status": "Out"}]

        ctx_open_mut1 = to_pregame_context(mutated_raw, mode=LINEUP_MODE_OPEN_T6H)
        adj_open_mut1 = l2_eng.evaluate(ctx_open_mut1, hist, mode=LINEUP_MODE_OPEN_T6H)
        pred_open_mut1 = l3_eng.simulate(ctx_open_mut1, snap_base, adj_open_mut1)

        # 突變 B：甚至強行手動竄改 PregameLineupInfo 內之 active_player_ids / starter_player_ids / out_player_ids
        tampered_lineup = PregameLineupInfo(
            active_player_ids=("FAKE_1", "FAKE_2"),
            starter_player_ids=("FAKE_1",),
            out_player_ids=tuple(str(p["player_id"]) for p in target_raw["home_players"]),
            doubtful_player_ids=(),
            mode=LINEUP_MODE_OPEN_T6H,
        )
        ctx_open_mut2 = PregameContext(
            game_id=ctx_open_base.game_id,
            season=ctx_open_base.season,
            season_type=ctx_open_base.season_type,
            game_utc=ctx_open_base.game_utc,
            game_date_et=ctx_open_base.game_date_et,
            home_team=ctx_open_base.home_team,
            away_team=ctx_open_base.away_team,
            home_team_id=ctx_open_base.home_team_id,
            away_team_id=ctx_open_base.away_team_id,
            neutral_site=ctx_open_base.neutral_site,
            venue_city=ctx_open_base.venue_city,
            venue_state=ctx_open_base.venue_state,
            home_lineup=tampered_lineup,
            away_lineup=tampered_lineup,
            lineup_mode=LINEUP_MODE_OPEN_T6H,
        )
        adj_open_mut2 = l2_eng.evaluate(ctx_open_mut2, hist, mode=LINEUP_MODE_OPEN_T6H)
        pred_open_mut2 = l3_eng.simulate(ctx_open_mut2, snap_base, adj_open_mut2)

        for other in (pred_open_mut1, pred_open_mut2):
            self.assertAlmostEqual(abs(pred_open_base.mu_margin_final - other.mu_margin_final), 0.0, places=12)
            self.assertAlmostEqual(abs(pred_open_base.mu_total_final - other.mu_total_final), 0.0, places=12)
            self.assertAlmostEqual(abs(pred_open_base.median_total_final - other.median_total_final), 0.0, places=12)
            self.assertAlmostEqual(abs(pred_open_base.win_prob_home - other.win_prob_home), 0.0, places=12)
            self.assertAlmostEqual(
                abs(pred_open_base.prob_home_covers(-4.5).win_prob - other.prob_home_covers(-4.5).win_prob),
                0.0,
                places=12,
            )
            self.assertAlmostEqual(
                abs(pred_open_base.prob_total_over(224.5).win_prob - other.prob_total_over(224.5).win_prob),
                0.0,
                places=12,
            )

    def test_close_t30m_excludes_deep_bench_garbage_time_players_9_to_15(self) -> None:
        """驗證 `mode='close_t30m'` 徹底剔除第 9–15 名板凳末端球員，垃圾時間派上 6 名板凳對輸出變動為 0.000000."""
        gz_path = REPO_ROOT / "data" / "historical" / "games_2025.jsonl.gz"
        sample_games = []
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx >= 180:
                    break
                sample_games.append(json.loads(line))

        target_raw = sample_games[150]
        hist = filter_strict_historical_games(
            sample_games,
            before_game_utc=target_raw["game_utc"],
            before_date_et=target_raw["game_date_et"],
            strict_date_level=True,
        )

        l1_eng = Layer1EfficiencyEngine()
        l2_eng = Layer2SituationalEngine()
        l3_eng = Layer3GaussianSimulator()
        snap = l1_eng.build_snapshot(hist, target_raw["game_utc"], target_raw["season"])

        # 查詢主客兩隊歷史 Top-8 核心輪換 ID
        _, h_top8, _, _ = l2_eng._build_team_player_profiles(target_raw["home_team"], hist, target_raw["game_utc"])
        _, a_top8, _, _ = l2_eng._build_team_player_profiles(target_raw["away_team"], hist, target_raw["game_utc"])
        h_top8_ids = {p.player_id for p in h_top8}
        a_top8_ids = {p.player_id for p in a_top8}

        tight_game = copy.deepcopy(target_raw)
        blowout_game = copy.deepcopy(target_raw)

        # 將所有非正選且不在歷史 Top-8 內之第 9–15 名球員：
        # 在 tight_game 設為完全 DNP (0 分鐘)，在 blowout_game 設為垃圾時間全部上陣 9 分鐘 + 再加 3 名雙向合約板凳上陣
        for p in tight_game["home_players"]:
            if (not p["starter"]) and (str(p["player_id"]) not in h_top8_ids):
                p["did_not_play"] = True
                p["minutes"] = 0.0
        for p in tight_game["away_players"]:
            if (not p["starter"]) and (str(p["player_id"]) not in a_top8_ids):
                p["did_not_play"] = True
                p["minutes"] = 0.0

        for p in blowout_game["home_players"]:
            if (not p["starter"]) and (str(p["player_id"]) not in h_top8_ids):
                p["did_not_play"] = False
                p["minutes"] = 9.5
        for k in range(12, 16):
            blowout_game["home_players"].append({
                "player_id": f"GARBAGE_BENCH_{k}",
                "name": f"Bench {k}",
                "starter": False,
                "did_not_play": False,
                "minutes": 6.0,
                "pts": 5,
            })

        pred_tight = l3_eng.simulate(
            to_pregame_context(tight_game, mode=LINEUP_MODE_CLOSE_T30M),
            snap,
            l2_eng.evaluate(to_pregame_context(tight_game, mode=LINEUP_MODE_CLOSE_T30M), hist),
        )
        pred_blowout = l3_eng.simulate(
            to_pregame_context(blowout_game, mode=LINEUP_MODE_CLOSE_T30M),
            snap,
            l2_eng.evaluate(to_pregame_context(blowout_game, mode=LINEUP_MODE_CLOSE_T30M), hist),
        )

        self.assertAlmostEqual(abs(pred_tight.mu_margin_final - pred_blowout.mu_margin_final), 0.0, places=12)
        self.assertAlmostEqual(abs(pred_tight.mu_total_final - pred_blowout.mu_total_final), 0.0, places=12)
        self.assertAlmostEqual(abs(pred_tight.win_prob_home - pred_blowout.win_prob_home), 0.0, places=12)

    def test_market_mutation_and_future_mutation_zero_effect_on_real_data(self) -> None:
        """於真實回填賽事上將所有 `market_*`、同場賽後比數／分鐘與未來賽事極端竄改，Layer 1–3 輸出必須 100% 零變化."""
        gz_path = REPO_ROOT / "data" / "historical" / "games_2025.jsonl.gz"
        sample_games = []
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx >= 180:
                    break
                sample_games.append(json.loads(line))

        target_idx = 140
        target_raw = sample_games[target_idx]

        l1_eng = Layer1EfficiencyEngine()
        l2_eng = Layer2SituationalEngine()
        l3_eng = Layer3GaussianSimulator()

        hist_base = filter_strict_historical_games(
            sample_games,
            before_game_utc=target_raw["game_utc"],
            before_date_et=target_raw["game_date_et"],
            strict_date_level=True,
        )
        ctx_base = to_pregame_context(target_raw, mode=LINEUP_MODE_CLOSE_T30M)
        snap_base = l1_eng.build_snapshot(hist_base, target_raw["game_utc"], target_raw["season"])
        adj_base = l2_eng.evaluate(ctx_base, hist_base)
        pred_base = l3_eng.simulate(ctx_base, snap_base, adj_base)

        corrupted_all = copy.deepcopy(sample_games)
        for g in corrupted_all:
            for k in list(g.keys()):
                if k.startswith("market_"):
                    g[k] = -999.5 if isinstance(g[k], (int, float)) else "CORRUPTED"
            if g["game_date_et"] >= target_raw["game_date_et"]:
                g["home_score"] = 250
                g["away_score"] = 30
                g["is_overtime"] = True
                g["ot_periods"] = 5
                g["home_box"]["tpm"] = 60
                g["home_box"]["fgm"] = 90

        corrupted_target = corrupted_all[target_idx]
        for plist_key in ("home_players", "away_players"):
            for p in corrupted_target[plist_key]:
                if not p["did_not_play"] and p["minutes"] > 0:
                    p["minutes"] = 47.9
                    p["pts"] = 99
                    p["plus_minus"] = 88

        hist_mut = filter_strict_historical_games(
            corrupted_all,
            before_game_utc=corrupted_target["game_utc"],
            before_date_et=corrupted_target["game_date_et"],
            strict_date_level=True,
        )
        ctx_mut = to_pregame_context(corrupted_target, mode=LINEUP_MODE_CLOSE_T30M)
        snap_mut = l1_eng.build_snapshot(hist_mut, corrupted_target["game_utc"], corrupted_target["season"])
        adj_mut = l2_eng.evaluate(ctx_mut, hist_mut)
        pred_mut = l3_eng.simulate(ctx_mut, snap_mut, adj_mut)

        self.assertEqual(pred_base.mu_margin_final, pred_mut.mu_margin_final)
        self.assertEqual(pred_base.mu_total_final, pred_mut.mu_total_final)
        self.assertEqual(pred_base.win_prob_home, pred_mut.win_prob_home)
        self.assertEqual(pred_base.ot_prob, pred_mut.ot_prob)

    def test_strip_market_fields_nested(self) -> None:
        raw = {
            "game_id": "99",
            "market_spread_home_close": -5.5,
            "nested": {"ok": 1, "market_hidden": 1.88},
            "items": [{"a": 2, "market_secret": -110}],
        }
        cleaned = strip_market_fields(raw)
        self.assertNotIn("market_spread_home_close", cleaned)
        self.assertNotIn("market_hidden", cleaned["nested"])
        self.assertNotIn("market_secret", cleaned["items"][0])
        self.assertEqual(cleaned["nested"]["ok"], 1)


if __name__ == "__main__":
    unittest.main()
