"""反時序洩漏（`< game_date`）與反莊家賠率污染（`market_` 封死流入 Layer 1–3）嚴格單元測試."""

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
    filter_strict_historical_games,
    strip_market_fields,
    to_pregame_context,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestAntiOddsAndAntiLeakage(unittest.TestCase):
    """靜態 AST 掃描 ＋ 動態突變零影響雙重防洩漏驗證."""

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
                    # 跳過模組頂層或函式 Docstring，專注檢查所有字串常數鍵值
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

    def test_market_mutation_and_future_mutation_zero_effect_on_real_data(self) -> None:
        """於真實回填賽事上將所有 `market_*`、同場賽後比數／分鐘與未來賽事極端竄改，Layer 1–3 輸出必須 100% 零變化."""
        gz_path = REPO_ROOT / "data" / "historical" / "games_2025.jsonl.gz"
        self.assertTrue(gz_path.exists(), "必須先完成 games_2025.jsonl.gz 歷史回填")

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

        # 基準推論
        hist_base = filter_strict_historical_games(
            sample_games,
            before_game_utc=target_raw["game_utc"],
            before_date_et=target_raw["game_date_et"],
            strict_date_level=True,
        )
        ctx_base = to_pregame_context(target_raw)
        snap_base = l1_eng.build_snapshot(hist_base, target_raw["game_utc"], target_raw["season"])
        adj_base = l2_eng.evaluate(ctx_base, hist_base)
        pred_base = l3_eng.simulate(ctx_base, snap_base, adj_base)

        # 構造極端污染副本：
        # 1) 竄改全部歷史與目標賽事所有 market_* 欄位
        # 2) 竄改所有 >= target_date_et 之同日與未來賽事比數至 250:30
        # 3) 竄改目標賽事本身賽後比數、加時、團隊三分與上場球員得分／分鐘／正負值（僅保留誰有出賽／正選不變）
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
        ctx_mut = to_pregame_context(corrupted_target)
        snap_mut = l1_eng.build_snapshot(hist_mut, corrupted_target["game_utc"], corrupted_target["season"])
        adj_mut = l2_eng.evaluate(ctx_mut, hist_mut)
        pred_mut = l3_eng.simulate(ctx_mut, snap_mut, adj_mut)

        self.assertEqual(pred_base.mu_margin_final, pred_mut.mu_margin_final)
        self.assertEqual(pred_base.mu_total_final, pred_mut.mu_total_final)
        self.assertEqual(pred_base.win_prob_home, pred_mut.win_prob_home)
        self.assertEqual(pred_base.ot_prob, pred_mut.ot_prob)
        self.assertEqual(
            pred_base.prob_home_covers(-4.5).win_prob,
            pred_mut.prob_home_covers(-4.5).win_prob,
        )
        self.assertEqual(
            pred_base.prob_total_over(225.5).win_prob,
            pred_mut.prob_total_over(225.5).win_prob,
        )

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
