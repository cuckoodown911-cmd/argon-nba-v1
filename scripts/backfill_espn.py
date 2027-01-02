#!/usr/bin/env python3
"""ESPN NBA 歷史賽季與增量數據回填腳本（存為壓縮 `.jsonl.gz`）.

用法：
  # 回填完整過去賽季
  python3 scripts/backfill_espn.py --seasons 2024 2025 2026 --workers 24

  # 快速只抓取本季指定日期範圍內之已完場賽事（適合本季開季至今日回填或每日 3 日增量更新）
  python3 scripts/backfill_espn.py --season-date-range 2027 2026-10-18 2027-01-02 --workers 24
  python3 scripts/backfill_espn.py --recent-days 4 --season 2027 --workers 12
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from argon_nba.espn_client import SITE_API_BASE, fetch_and_parse_game, fetch_json, list_season_event_ids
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


def list_completed_events_in_date_range(
    start_dt: date,
    end_dt: date,
    workers: int = 16,
) -> list[tuple[str, int]]:
    """透過 ESPN scoreboard 並行掃描指定日期區間內之已完場正式賽事 ID."""
    days: list[date] = []
    cur = start_dt
    while cur <= end_dt:
        days.append(cur)
        cur += timedelta(days=1)

    def _scan_day(d: date) -> list[tuple[str, int]]:
        ds = d.strftime("%Y%m%d")
        data = fetch_json(f"{SITE_API_BASE}/scoreboard?dates={ds}")
        out: list[tuple[str, int]] = []
        for ev in data.get("events", []) or []:
            st = int((ev.get("season", {}) or {}).get("type", 2) or 2)
            if st not in (2, 3, 5):
                continue
            completed = bool(((ev.get("status", {}) or {}).get("type", {}) or {}).get("completed", False))
            if completed:
                out.append((str(ev["id"]), st))
        return out

    seen: set[str] = set()
    results: list[tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sub in pool.map(_scan_day, days):
            for eid, st in sub:
                if eid not in seen:
                    seen.add(eid)
                    results.append((eid, st))
    return results


def backfill_events_into_season(
    season_year: int,
    events: list[tuple[str, int]],
    out_dir: Path,
    workers: int = 24,
    incremental: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    gz_path = out_dir / f"games_{season_year}.jsonl.gz"
    existing = load_existing_games(gz_path) if incremental else {}
    todo = [(eid, st) for eid, st in events if eid not in existing]
    print(
        format_protected_header(
            f"Season {season_year}: 共發現 {len(events)} 個事件，已快取 {len(existing)} 場，待抓取 {len(todo)} 場..."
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

                if idx % 150 == 0 or idx == len(todo):
                    elapsed = time.time() - t0
                    print(
                        f"  Season {season_year} progress: {idx}/{len(todo)} "
                        f"(valid={fetched}, skipped={skipped}, err={errors}, {elapsed:.1f}s)",
                        flush=True,
                    )

    total_saved = write_sorted_games(gz_path, existing)
    with_odds = sum(1 for g in existing.values() if g.get("market_has_odds"))
    summary = {
        "season": season_year,
        "path": str(gz_path),
        "total_games": total_saved,
        "newly_fetched": fetched,
        "skipped_non_standard": skipped,
        "errors": errors,
        "with_odds": with_odds,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(f"  -> Saved {summary}", flush=True)
    return summary


def backfill_season(
    season_year: int,
    out_dir: Path,
    workers: int = 24,
    incremental: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    all_events = list_season_event_ids(season_year, season_types=(2, 5, 3))
    if limit is not None:
        all_events = all_events[:limit]
    return backfill_events_into_season(
        season_year=season_year,
        events=all_events,
        out_dir=out_dir,
        workers=workers,
        incremental=incremental,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Argon NBA v1.5 — ESPN NBA 歷史與增量數據回填器")
    parser.add_argument("--seasons", type=int, nargs="+", default=None, help="完整回填之賽季年份清單")
    parser.add_argument(
        "--season-date-range",
        nargs=3,
        metavar=("SEASON", "START_YYYY_MM_DD", "END_YYYY_MM_DD"),
        default=None,
        help="快速回填指定日期範圍內之已完場賽事",
    )
    parser.add_argument("--recent-days", type=int, default=None, help="只增量補抓最近 N 日之完場賽事")
    parser.add_argument("--season", type=int, default=2027, help="配合 --recent-days 使用之目標賽季年份")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "historical")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--no-incremental", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.season_date_range:
        yr = int(args.season_date_range[0])
        s_dt = date.fromisoformat(args.season_date_range[1])
        e_dt = date.fromisoformat(args.season_date_range[2])
        evs = list_completed_events_in_date_range(s_dt, e_dt, workers=min(20, args.workers))
        backfill_events_into_season(yr, evs, args.out_dir, workers=args.workers, incremental=not args.no_incremental)
        return

    if args.recent_days is not None:
        today_utc = date.today()
        s_dt = today_utc - timedelta(days=max(1, args.recent_days))
        evs = list_completed_events_in_date_range(s_dt, today_utc + timedelta(days=1), workers=min(12, args.workers))
        backfill_events_into_season(args.season, evs, args.out_dir, workers=args.workers, incremental=True)
        return

    seasons = args.seasons or [2024, 2025, 2026]
    for yr in seasons:
        backfill_season(yr, args.out_dir, workers=args.workers, incremental=not args.no_incremental, limit=args.limit)


if __name__ == "__main__":
    main()
