#!/usr/bin/env python3
"""ESPN NBA 歷史賽季與增量數據回填腳本（存為壓縮 `.jsonl.gz`）.

用法：
  # 回填最近 3 個完整 NBA 賽季（2023-24, 2024-25, 2025-26）
  python3 scripts/backfill_espn.py --seasons 2024 2025 2026 --workers 24

  # 日後 GitHub Actions 增量更新（只補抓尚未落盤之新完場賽事）
  python3 scripts/backfill_espn.py --seasons 2027 --incremental
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from argon_nba.espn_client import fetch_and_parse_game, list_season_event_ids
from argon_nba.safety_gate import format_protected_header


def load_existing_games(gz_path: Path) -> dict[str, dict[str, Any]]:
    if not gz_path.exists():
        return {}
    existing: dict[str, dict[str, Any]] = {}
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            existing[str(obj["game_id"])] = obj
    return existing


def write_sorted_games(gz_path: Path, games_map: dict[str, dict[str, Any]]) -> int:
    gz_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        games_map.values(),
        key=lambda g: (str(g["game_utc"]), str(g["game_id"])),
    )
    tmp_path = gz_path.with_suffix(".tmp.gz")
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as fh:
        for g in ordered:
            fh.write(json.dumps(g, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp_path.replace(gz_path)
    return len(ordered)


def backfill_season(
    season_year: int,
    out_dir: Path,
    workers: int = 24,
    incremental: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    gz_path = out_dir / f"games_{season_year}.jsonl.gz"
    existing = load_existing_games(gz_path) if incremental else {}

    all_events = list_season_event_ids(season_year, season_types=(2, 5, 3))
    if limit is not None:
        all_events = all_events[:limit]

    todo = [(eid, st) for eid, st in all_events if eid not in existing]
    print(
        format_protected_header(
            f"Season {season_year}: 共發現 {len(all_events)} 個事件，已快取 {len(existing)} 場，待抓取 {len(todo)} 場..."
        ),
        flush=True,
    )

    fetched = 0
    skipped = 0
    errors = 0

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(fetch_and_parse_game, eid, season_year, st): eid
                for eid, st in todo
            }
            for idx, fut in enumerate(as_completed(fut_map), start=1):
                eid = fut_map[fut]
                try:
                    rec = fut.result()
                    if rec is not None:
                        existing[eid] = rec
                        fetched += 1
                    else:
                        skipped += 1
                except Exception as err:
                    errors += 1
                    print(f"  [WARN] event {eid} error: {err}", flush=True)

                if idx % 200 == 0 or idx == len(todo):
                    elapsed = time.time() - t0
                    print(
                        f"  Season {season_year} progress: {idx}/{len(todo)} "
                        f"(valid={fetched}, skipped={skipped}, err={errors}, {elapsed:.1f}s)",
                        flush=True,
                    )

    total_saved = write_sorted_games(gz_path, existing)
    with_odds = sum(1 for g in existing.values() if g.get("market_has_odds"))
    with_both_open_close = sum(
        1
        for g in existing.values()
        if g.get("market_spread_home_open") is not None
        and g.get("market_spread_home_close") is not None
        and g.get("market_total_open") is not None
        and g.get("market_total_close") is not None
    )
    summary = {
        "season": season_year,
        "path": str(gz_path),
        "total_games": total_saved,
        "newly_fetched": fetched,
        "skipped_non_standard": skipped,
        "errors": errors,
        "with_odds": with_odds,
        "with_open_and_close": with_both_open_close,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"  -> Saved {summary}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Argon NBA v1.0 — ESPN NBA 歷史數據回填器")
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=[2024, 2025, 2026],
        help="ESPN 賽季年份（2024=2023-24, 2025=2024-25, 2026=2025-26）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "historical",
        help="輸出 .jsonl.gz 目錄",
    )
    parser.add_argument("--workers", type=int, default=24, help="並行執行緒數量")
    parser.add_argument(
        "--no-incremental",
        action="store_true",
        help="強制重抓覆寫而非增量續抓",
    )
    parser.add_argument("--limit", type=int, default=None, help="僅測試前 N 場")
    args = parser.parse_args()

    summaries = []
    for yr in args.seasons:
        s = backfill_season(
            season_year=yr,
            out_dir=args.out_dir,
            workers=args.workers,
            incremental=not args.no_incremental,
            limit=args.limit,
        )
        summaries.append(s)

    total_games = sum(x["total_games"] for x in summaries)
    total_odds = sum(x["with_odds"] for x in summaries)
    print(
        format_protected_header(
            f"回填完成：共 {total_games} 場正式 NBA 賽事（含盤口記錄 {total_odds} 場）。"
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
