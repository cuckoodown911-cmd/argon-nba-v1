#!/usr/bin/env python3
"""執行 Argon NBA v1.0 嚴格時序 Walk-Forward 樣本外盲測並輸出 `reports/walkforward_report.md`."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from argon_nba.safety_gate import format_protected_header
from argon_nba.walkforward import (
    WalkForwardBacktester,
    load_historical_archive,
    render_walkforward_markdown,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Argon NBA v1.0 — Walk-Forward 樣本外盲測")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "historical",
        help="歷史 .jsonl.gz 數據目錄",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=REPO_ROOT / "reports" / "walkforward_report.md",
        help="輸出 Markdown 盲測報告路徑",
    )
    args = parser.parse_args()

    t0 = time.time()
    print(format_protected_header("載入三季歷史數據並啟動嚴格時序 Walk-Forward 盲測..."), flush=True)
    games = load_historical_archive(args.data_dir, seasons=(2024, 2025, 2026))
    print(f"  共載入 {len(games)} 場正式完場 NBA 賽事。", flush=True)

    bt = WalkForwardBacktester()
    result = bt.run(
        all_games=games,
        warmup_season=2024,
        oos_seasons=(2025, 2026),
        warmup_burnin_games=250,
    )

    md = render_walkforward_markdown(result)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(md, encoding="utf-8")

    s = result["summary"]
    acc = s["accuracy_all"]
    elapsed = time.time() - t0
    print(
        format_protected_header(
            f"盲測完成（耗時 {elapsed:.2f}s，樣本外未見賽事 N={s['oos_total_games']} 場）！"
        ),
        flush=True,
    )
    print(
        f"  [OOS Accuracy] Pure Model Margin MAE={acc['model']['margin_mae']:.3f} / "
        f"Market={acc['closing_market']['margin_mae']:.3f} / Posterior={acc['posterior_l4']['margin_mae']:.3f}",
        flush=True,
    )
    print(
        f"  [OOS Accuracy] Pure Model Total MAE={acc['model']['total_mae']:.3f} / "
        f"Market={acc['closing_market']['total_mae']:.3f} / Posterior={acc['posterior_l4']['total_mae']:.3f}",
        flush=True,
    )
    print(f"  報告已寫入：{args.report_out}", flush=True)


if __name__ == "__main__":
    main()
