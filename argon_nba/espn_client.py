"""純 Python 標準庫 ESPN NBA API 數據抓取與清洗模組.

支援抓取：
1. 賽季全部賽事 Event ID（常規賽 type=2、附加賽 type=5、季後賽 type=3；排除季前賽與明星賽）。
2. `summary?event={id}`：賽果、節數（含 OT）、場館、團隊 Boxscore、球員出場分鐘／正選／DNP／Boxscore、傷停名單。
3. `sports.core.api.espn.com/.../odds` + `pickcenter`：賽前開盤與收盤讓分（Spread）／總分（Total）／獨贏（Moneyline），
   嚴格過濾 Live 滾球盤、單節盤與交替盤（Alternate Spread/Total Ladder）異常值，並全部強制以 `market_` 前綴隔離存放。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import statistics
import time
from typing import Any
import urllib.error
import urllib.request
from zoneinfo import ZoneInfo

from argon_nba.schema import VALID_NBA_TEAM_IDS

SITE_API_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
CORE_API_BASE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) ArgonNBA/1.0"

try:
    ET_ZONE = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    ET_ZONE = timezone(timedelta(hours=-5))

# 尖端／主流盤口供應商優先序（全部必須通過非滾球與全場總分區間檢驗）
PROVIDER_PRIORITY: dict[str, int] = {
    "pinnacle": 0,
    "betfairsportsbook": 1,
    "draftkings": 2,
    "espn bet": 3,
    "mgm": 4,
    "caesars sportsbook": 5,
    "caesars sportsbook (new jersey)": 6,
    "caesars sportsbook (colorado)": 7,
    "pointsbet": 8,
    "sugarhouse": 9,
    "consensus": 10,
}


def fetch_json(url: str, retries: int = 4, timeout: float = 15.0) -> dict[str, Any]:
    """純 urllib 帶指數退避重試之 JSON 讀取器."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return {}
            last_err = err
        except Exception as err:
            last_err = err
        if attempt + 1 < retries:
            time.sleep(0.35 * (2 ** attempt))
    if last_err is not None:
        raise last_err
    return {}


def list_season_event_ids(season_year: int, season_types: tuple[int, ...] = (2, 5, 3)) -> list[tuple[str, int]]:
    """列出指定 NBA 賽季（例如 2024 代表 2023-24 賽季）所有正式賽事 `(event_id, season_type)`."""
    seen: set[str] = set()
    results: list[tuple[str, int]] = []
    for st in season_types:
        page = 1
        while True:
            url = f"{CORE_API_BASE}/seasons/{season_year}/types/{st}/events?limit=1000&page={page}"
            data = fetch_json(url)
            items = data.get("items", [])
            if not items:
                break
            for item in items:
                ref = str(item.get("$ref", ""))
                if "/events/" not in ref:
                    continue
                eid = ref.split("/events/")[1].split("?")[0].split("/")[0].strip()
                if eid and eid not in seen:
                    seen.add(eid)
                    results.append((eid, st))
            page_count = int(data.get("pageCount", 1) or 1)
            if page >= page_count:
                break
            page += 1
    return results


def _parse_made_attempted(val: str) -> tuple[int, int]:
    if not val or "-" not in val:
        return 0, 0
    parts = val.split("-")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return 0, 0


def _parse_int(val: Any) -> int:
    if val is None:
        return 0
    s = str(val).strip().lstrip("+")
    if not s or s == "--":
        return 0
    try:
        return int(float(s))
    except ValueError:
        return 0


def _parse_minutes(val: Any) -> float:
    if val is None:
        return 0.0
    s = str(val).strip()
    if not s or s == "--":
        return 0.0
    if ":" in s:
        mins, secs = s.split(":", 1)
        try:
            return float(mins) + float(secs) / 60.0
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _utc_to_et_date(iso_utc: str) -> tuple[str, str]:
    """標準化 ISO UTC 時間戳並轉為美東（America/New_York）賽程日曆日 `YYYY-MM-DD`.

    NBA 背靠背（B2B）與 3-in-4 必須以美東賽程日計算，避免美東晚場跨 UTC 零時造成假休戰日。
    """
    s = iso_utc.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)
    # 再減 4 小時緩衝確保美東深夜加時或跨午夜開賽仍歸屬當晚賽程日
    dt_et_schedule = dt_utc.astimezone(ET_ZONE) - timedelta(hours=4)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), dt_et_schedule.strftime("%Y-%m-%d")


def _parse_team_box(team_entry: dict[str, Any]) -> dict[str, int]:
    stats_map = {
        str(x.get("name", "")): str(x.get("displayValue", ""))
        for x in team_entry.get("statistics", [])
    }
    fgm, fga = _parse_made_attempted(stats_map.get("fieldGoalsMade-fieldGoalsAttempted", "0-0"))
    tpm, tpa = _parse_made_attempted(
        stats_map.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted", "0-0")
    )
    ftm, fta = _parse_made_attempted(stats_map.get("freeThrowsMade-freeThrowsAttempted", "0-0"))
    oreb = _parse_int(stats_map.get("offensiveRebounds"))
    dreb = _parse_int(stats_map.get("defensiveRebounds"))
    reb = _parse_int(stats_map.get("totalRebounds")) or (oreb + dreb)
    ast = _parse_int(stats_map.get("assists"))
    stl = _parse_int(stats_map.get("steals"))
    blk = _parse_int(stats_map.get("blocks"))
    # totalTurnovers 包含團隊違例失誤，計算回合數更精確
    tov = _parse_int(stats_map.get("totalTurnovers")) or _parse_int(stats_map.get("turnovers"))
    pf = _parse_int(stats_map.get("fouls"))
    pts_in_paint = _parse_int(stats_map.get("pointsInPaint"))
    fast_break_pts = _parse_int(stats_map.get("fastBreakPoints"))
    return {
        "fgm": fgm,
        "fga": fga,
        "tpm": tpm,
        "tpa": tpa,
        "ftm": ftm,
        "fta": fta,
        "oreb": oreb,
        "dreb": dreb,
        "reb": reb,
        "ast": ast,
        "stl": stl,
        "blk": blk,
        "tov": tov,
        "pf": pf,
        "pts_in_paint": pts_in_paint,
        "fast_break_pts": fast_break_pts,
    }


def _parse_players_box(player_entry: dict[str, Any]) -> list[dict[str, Any]]:
    stat_blocks = player_entry.get("statistics", [])
    if not stat_blocks:
        return []
    block = stat_blocks[0]
    labels = [str(lbl).upper() for lbl in block.get("labels", [])]
    idx_map = {lbl: i for i, lbl in enumerate(labels)}

    players: list[dict[str, Any]] = []
    for ath in block.get("athletes", []):
        info = ath.get("athlete", {})
        pid = str(info.get("id", "")).strip()
        if not pid:
            continue
        name = str(info.get("displayName", info.get("shortName", "")))
        pos = str(info.get("position", {}).get("abbreviation", ""))
        dnp = bool(ath.get("didNotPlay", False))
        starter = bool(ath.get("starter", False))
        reason = str(ath.get("reason", ""))
        raw_stats = ath.get("stats", [])

        def _get_raw(key: str) -> str:
            idx = idx_map.get(key)
            if idx is None or idx >= len(raw_stats):
                return ""
            return str(raw_stats[idx])

        if dnp or not raw_stats:
            players.append({
                "player_id": pid,
                "name": name,
                "pos": pos,
                "starter": False,
                "did_not_play": True,
                "dnp_reason": reason,
                "minutes": 0.0,
                "pts": 0,
                "fgm": 0,
                "fga": 0,
                "tpm": 0,
                "tpa": 0,
                "ftm": 0,
                "fta": 0,
                "oreb": 0,
                "dreb": 0,
                "reb": 0,
                "ast": 0,
                "stl": 0,
                "blk": 0,
                "tov": 0,
                "pf": 0,
                "plus_minus": 0,
            })
            continue

        mins = _parse_minutes(_get_raw("MIN"))
        fgm, fga = _parse_made_attempted(_get_raw("FG"))
        tpm, tpa = _parse_made_attempted(_get_raw("3PT"))
        ftm, fta = _parse_made_attempted(_get_raw("FT"))
        players.append({
            "player_id": pid,
            "name": name,
            "pos": pos,
            "starter": starter,
            "did_not_play": mins <= 0.0,
            "dnp_reason": reason if mins <= 0.0 else "",
            "minutes": round(mins, 2),
            "pts": _parse_int(_get_raw("PTS")),
            "fgm": fgm,
            "fga": fga,
            "tpm": tpm,
            "tpa": tpa,
            "ftm": ftm,
            "fta": fta,
            "oreb": _parse_int(_get_raw("OREB")),
            "dreb": _parse_int(_get_raw("DREB")),
            "reb": _parse_int(_get_raw("REB")),
            "ast": _parse_int(_get_raw("AST")),
            "stl": _parse_int(_get_raw("STL")),
            "blk": _parse_int(_get_raw("BLK")),
            "tov": _parse_int(_get_raw("TO")),
            "pf": _parse_int(_get_raw("PF")),
            "plus_minus": _parse_int(_get_raw("+/-")),
        })
    return players


def _parse_american_odds(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip().upper()
    if not s or s in ("NONE", "--", "N/A"):
        return None
    if s in ("EVEN", "EV"):
        return 100
    try:
        num = int(round(float(s)))
    except ValueError:
        return None
    if abs(num) < 100 or abs(num) > 10000:
        return None
    return num


def american_to_decimal(american: int | None, default: float = 1.909091) -> float:
    if american is None:
        return default
    if american >= 100:
        return 1.0 + american / 100.0
    if american <= -100:
        return 1.0 + 100.0 / abs(american)
    return default


def _parse_spread_line(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().upper()
    if not s or s in ("NONE", "--", "N/A"):
        return None
    if s in ("EVEN", "PK", "PICK", "0"):
        return 0.0
    try:
        num = float(s)
    except ValueError:
        return None
    # NBA 單場正常讓分線必介乎 [-35, +35]；大於 35 者（如 -110）屬美式賠率誤植欄位
    if abs(num) > 35.0:
        return None
    # 必須為 0.5 倍數
    if abs(round(num * 2) - num * 2) > 1e-6:
        return None
    return round(num * 2) / 2.0


def _parse_total_line(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().lower().lstrip("ou").strip()
    if not s or s in ("none", "--", "n/a"):
        return None
    try:
        num = float(s)
    except ValueError:
        return None
    # NBA 全場大小分必介乎 [170, 295]；排除單節盤（~58.5）或賠率誤植（-110）
    if num < 170.0 or num > 295.0:
        return None
    return round(num * 2) / 2.0


def _is_standard_main_juice(american_odds: int | None) -> bool:
    """檢查該盤口賠率是否屬於標準主盤（約 -155 至 +130，即十進制 [1.64, 2.30]）.

    用於過濾 ESPN BET 偶發將開盤交替盤（例如 +20.5 @ -475）誤記為 open 主盤之情況。
    """
    if american_odds is None:
        return True
    dec = american_to_decimal(american_odds)
    return 1.64 <= dec <= 2.30


def extract_isolated_market_fields(
    core_odds_data: dict[str, Any],
    summary_pickcenter: list[dict[str, Any]],
) -> dict[str, Any]:
    """清洗並提取賽前開盤與收盤盤口，所有鍵名強制冠以 `market_` 前綴."""
    candidates: list[dict[str, Any]] = []

    for item in core_odds_data.get("items", []):
        prov_name = str(item.get("provider", {}).get("name", "")).strip()
        if not prov_name or "live" in prov_name.lower():
            continue

        top_spread = _parse_spread_line(item.get("spread"))
        top_total = _parse_total_line(item.get("overUnder"))
        # 若有 overUnder 但不在全場範圍（例如 59.5 第一節盤），直接剔除該供應商
        if item.get("overUnder") is not None and top_total is None:
            continue

        ho = item.get("homeTeamOdds", {}) or {}
        ao = item.get("awayTeamOdds", {}) or {}

        # 收盤主讓分線（以主隊讓分符號為準：主讓 6.5 為 -6.5，主受讓 4.5 為 +4.5）
        sp_close = _parse_spread_line(
            (ho.get("close", {}) or {}).get("pointSpread", {}).get("american")
            or (ho.get("close", {}) or {}).get("pointSpread", {}).get("alternateDisplayValue")
        )
        if sp_close is None:
            sp_close = top_spread

        sp_home_odds_close = _parse_american_odds(
            (ho.get("close", {}) or {}).get("spread", {}).get("american") or ho.get("spreadOdds")
        )
        sp_away_odds_close = _parse_american_odds(
            (ao.get("close", {}) or {}).get("spread", {}).get("american") or ao.get("spreadOdds")
        )
        if not (_is_standard_main_juice(sp_home_odds_close) and _is_standard_main_juice(sp_away_odds_close)):
            sp_close = None

        # 開盤讓分線（嚴格驗證對應開盤水錢非 -475 等交替盤）
        sp_open = _parse_spread_line(
            (ho.get("open", {}) or {}).get("pointSpread", {}).get("american")
            or (ho.get("open", {}) or {}).get("pointSpread", {}).get("alternateDisplayValue")
        )
        sp_home_odds_open = _parse_american_odds(
            (ho.get("open", {}) or {}).get("spread", {}).get("american")
        )
        sp_away_odds_open = _parse_american_odds(
            (ao.get("open", {}) or {}).get("spread", {}).get("american")
        )
        if sp_open is not None:
            if not (_is_standard_main_juice(sp_home_odds_open) and _is_standard_main_juice(sp_away_odds_open)):
                sp_open = None
            elif sp_close is not None and abs(sp_open - sp_close) > 14.0:
                # 超過 14 分之極端跳線通常為錯盤記錄，拒絕污染 Steam
                sp_open = None

        # 收盤與開盤大小分
        tot_close = _parse_total_line(
            (item.get("close", {}) or {}).get("total", {}).get("american")
            or (item.get("close", {}) or {}).get("total", {}).get("alternateDisplayValue")
        )
        if tot_close is None:
            tot_close = top_total
        over_odds_close = _parse_american_odds(
            (item.get("close", {}) or {}).get("over", {}).get("american") or item.get("overOdds")
        )
        under_odds_close = _parse_american_odds(
            (item.get("close", {}) or {}).get("under", {}).get("american") or item.get("underOdds")
        )
        if not (_is_standard_main_juice(over_odds_close) and _is_standard_main_juice(under_odds_close)):
            tot_close = None

        tot_open = _parse_total_line(
            (item.get("open", {}) or {}).get("total", {}).get("american")
            or (item.get("open", {}) or {}).get("total", {}).get("alternateDisplayValue")
        )
        over_odds_open = _parse_american_odds(
            (item.get("open", {}) or {}).get("over", {}).get("american")
        )
        under_odds_open = _parse_american_odds(
            (item.get("open", {}) or {}).get("under", {}).get("american")
        )
        if tot_open is not None:
            if not (_is_standard_main_juice(over_odds_open) and _is_standard_main_juice(under_odds_open)):
                tot_open = None
            elif tot_close is not None and abs(tot_open - tot_close) > 22.0:
                tot_open = None

        ml_home_close = _parse_american_odds(
            (ho.get("close", {}) or {}).get("moneyLine", {}).get("american") or ho.get("moneyLine")
        )
        ml_away_close = _parse_american_odds(
            (ao.get("close", {}) or {}).get("moneyLine", {}).get("american") or ao.get("moneyLine")
        )
        ml_home_open = _parse_american_odds(
            (ho.get("open", {}) or {}).get("moneyLine", {}).get("american")
        )
        ml_away_open = _parse_american_odds(
            (ao.get("open", {}) or {}).get("moneyLine", {}).get("american")
        )

        if sp_close is None and tot_close is None:
            continue

        prio = PROVIDER_PRIORITY.get(prov_name.lower(), 50)
        candidates.append({
            "prio": prio,
            "provider": prov_name,
            "sp_open": sp_open,
            "sp_close": sp_close,
            "sp_home_odds_open": sp_home_odds_open,
            "sp_away_odds_open": sp_away_odds_open,
            "sp_home_odds_close": sp_home_odds_close,
            "sp_away_odds_close": sp_away_odds_close,
            "tot_open": tot_open,
            "tot_close": tot_close,
            "over_odds_open": over_odds_open,
            "under_odds_open": under_odds_open,
            "over_odds_close": over_odds_close,
            "under_odds_close": under_odds_close,
            "ml_home_open": ml_home_open,
            "ml_away_open": ml_away_open,
            "ml_home_close": ml_home_close,
            "ml_away_close": ml_away_close,
        })

    # 若 core odds 無資料，退回 summary.pickcenter
    if not candidates and summary_pickcenter:
        for pc in summary_pickcenter:
            prov_name = str(pc.get("provider", {}).get("name", "pickcenter")).strip()
            if "live" in prov_name.lower():
                continue
            ps = pc.get("pointSpread", {}) or {}
            tot = pc.get("total", {}) or {}
            sp_close = _parse_spread_line((ps.get("home", {}).get("close") or {}).get("line")) or _parse_spread_line(pc.get("spread"))
            sp_open = _parse_spread_line((ps.get("home", {}).get("open") or {}).get("line"))
            tot_close = _parse_total_line((tot.get("over", {}).get("close") or {}).get("line")) or _parse_total_line(pc.get("overUnder"))
            tot_open = _parse_total_line((tot.get("over", {}).get("open") or {}).get("line"))
            if sp_close is None and tot_close is None:
                continue
            candidates.append({
                "prio": PROVIDER_PRIORITY.get(prov_name.lower(), 40),
                "provider": prov_name,
                "sp_open": sp_open,
                "sp_close": sp_close,
                "sp_home_odds_open": _parse_american_odds((ps.get("home", {}).get("open") or {}).get("odds")),
                "sp_away_odds_open": _parse_american_odds((ps.get("away", {}).get("open") or {}).get("odds")),
                "sp_home_odds_close": _parse_american_odds((ps.get("home", {}).get("close") or {}).get("odds")) or _parse_american_odds(pc.get("homeTeamOdds", {}).get("spreadOdds")),
                "sp_away_odds_close": _parse_american_odds((ps.get("away", {}).get("close") or {}).get("odds")) or _parse_american_odds(pc.get("awayTeamOdds", {}).get("spreadOdds")),
                "tot_open": tot_open,
                "tot_close": tot_close,
                "over_odds_open": _parse_american_odds((tot.get("over", {}).get("open") or {}).get("odds")),
                "under_odds_open": _parse_american_odds((tot.get("under", {}).get("open") or {}).get("odds")),
                "over_odds_close": _parse_american_odds((tot.get("over", {}).get("close") or {}).get("odds")) or _parse_american_odds(pc.get("overOdds")),
                "under_odds_close": _parse_american_odds((tot.get("under", {}).get("close") or {}).get("odds")) or _parse_american_odds(pc.get("underOdds")),
                "ml_home_open": None,
                "ml_away_open": None,
                "ml_home_close": _parse_american_odds(pc.get("homeTeamOdds", {}).get("moneyLine")),
                "ml_away_close": _parse_american_odds(pc.get("awayTeamOdds", {}).get("moneyLine")),
            })

    if not candidates:
        return {
            "market_has_odds": False,
            "market_provider": None,
            "market_books_count": 0,
            "market_spread_home_open": None,
            "market_spread_home_close": None,
            "market_spread_consensus_close": None,
            "market_spread_home_odds_open": None,
            "market_spread_away_odds_open": None,
            "market_spread_home_odds_close": None,
            "market_spread_away_odds_close": None,
            "market_total_open": None,
            "market_total_close": None,
            "market_total_consensus_close": None,
            "market_over_odds_open": None,
            "market_under_odds_open": None,
            "market_over_odds_close": None,
            "market_under_odds_close": None,
            "market_ml_home_open": None,
            "market_ml_away_open": None,
            "market_ml_home_close": None,
            "market_ml_away_close": None,
        }

    # 優先選擇同時具備開盤與收盤之高優先級主流莊家
    candidates.sort(
        key=lambda c: (
            0 if (c["sp_open"] is not None and c["tot_open"] is not None) else 1,
            c["prio"],
        )
    )
    primary = candidates[0]

    all_sp_close = [c["sp_close"] for c in candidates if c["sp_close"] is not None]
    all_tot_close = [c["tot_close"] for c in candidates if c["tot_close"] is not None]
    all_sp_open = [c["sp_open"] for c in candidates if c["sp_open"] is not None]
    all_tot_open = [c["tot_open"] for c in candidates if c["tot_open"] is not None]

    sp_close = primary["sp_close"] if primary["sp_close"] is not None else (
        round(statistics.median(all_sp_close) * 2) / 2.0 if all_sp_close else None
    )
    tot_close = primary["tot_close"] if primary["tot_close"] is not None else (
        round(statistics.median(all_tot_close) * 2) / 2.0 if all_tot_close else None
    )
    sp_open = primary["sp_open"] if primary["sp_open"] is not None else (
        round(statistics.median(all_sp_open) * 2) / 2.0 if all_sp_open else sp_close
    )
    tot_open = primary["tot_open"] if primary["tot_open"] is not None else (
        round(statistics.median(all_tot_open) * 2) / 2.0 if all_tot_open else tot_close
    )

    return {
        "market_has_odds": sp_close is not None or tot_close is not None,
        "market_provider": primary["provider"],
        "market_books_count": len(candidates),
        "market_spread_home_open": sp_open,
        "market_spread_home_close": sp_close,
        "market_spread_consensus_close": round(statistics.median(all_sp_close) * 2) / 2.0 if all_sp_close else sp_close,
        "market_spread_home_odds_open": primary["sp_home_odds_open"],
        "market_spread_away_odds_open": primary["sp_away_odds_open"],
        "market_spread_home_odds_close": primary["sp_home_odds_close"],
        "market_spread_away_odds_close": primary["sp_away_odds_close"],
        "market_total_open": tot_open,
        "market_total_close": tot_close,
        "market_total_consensus_close": round(statistics.median(all_tot_close) * 2) / 2.0 if all_tot_close else tot_close,
        "market_over_odds_open": primary["over_odds_open"],
        "market_under_odds_open": primary["under_odds_open"],
        "market_over_odds_close": primary["over_odds_close"],
        "market_under_odds_close": primary["under_odds_close"],
        "market_ml_home_open": primary["ml_home_open"],
        "market_ml_away_open": primary["ml_away_open"],
        "market_ml_home_close": primary["ml_home_close"],
        "market_ml_away_close": primary["ml_away_close"],
    }


def fetch_and_parse_game(event_id: str, season_year: int, fallback_season_type: int = 2) -> dict[str, Any] | None:
    """抓取單場 ESPN NBA 完整賽事並回傳標準化字典；若非 30 隊正式完場賽事則回傳 None."""
    summary = fetch_json(f"{SITE_API_BASE}/summary?event={event_id}")
    if not summary:
        return None
    header = summary.get("header", {}) or {}
    comps = header.get("competitions", []) or []
    if not comps:
        return None
    comp = comps[0]
    status_type = (comp.get("status", {}) or {}).get("type", {}) or {}
    if not bool(status_type.get("completed", False)):
        return None

    season_info = header.get("season", {}) or {}
    season_type = int(season_info.get("type", fallback_season_type) or fallback_season_type)
    if season_type not in (2, 3, 5):
        return None

    competitors = comp.get("competitors", []) or []
    if len(competitors) != 2:
        return None

    home_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
    away_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
    if home_comp is None or away_comp is None:
        return None

    home_tid = str(home_comp.get("id") or home_comp.get("team", {}).get("id", "")).strip()
    away_tid = str(away_comp.get("id") or away_comp.get("team", {}).get("id", "")).strip()
    if home_tid not in VALID_NBA_TEAM_IDS or away_tid not in VALID_NBA_TEAM_IDS:
        return None

    home_abbr = str(home_comp.get("team", {}).get("abbreviation", "")).strip()
    away_abbr = str(away_comp.get("team", {}).get("abbreviation", "")).strip()
    home_score = _parse_int(home_comp.get("score"))
    away_score = _parse_int(away_comp.get("score"))
    if home_score <= 0 or away_score <= 0:
        return None

    home_ls = [_parse_int(x.get("displayValue")) for x in home_comp.get("linescores", []) or []]
    away_ls = [_parse_int(x.get("displayValue")) for x in away_comp.get("linescores", []) or []]
    n_periods = max(len(home_ls), len(away_ls), 4)
    ot_periods = max(0, n_periods - 4)
    detail_str = str(status_type.get("detail", "")).upper()
    if ot_periods == 0 and "/OT" in detail_str:
        ot_periods = 1

    game_utc, game_date_et = _utc_to_et_date(str(comp.get("date", "")))
    venue = (summary.get("gameInfo", {}) or {}).get("venue", {}) or {}
    addr = venue.get("address", {}) or {}

    # 解析團隊 Boxscore
    box_teams = (summary.get("boxscore", {}) or {}).get("teams", []) or []
    home_box: dict[str, int] = {}
    away_box: dict[str, int] = {}
    for tb in box_teams:
        tid = str((tb.get("team", {}) or {}).get("id", "")).strip()
        if tid == home_tid:
            home_box = _parse_team_box(tb)
        elif tid == away_tid:
            away_box = _parse_team_box(tb)
    if not home_box or not away_box or home_box.get("fga", 0) <= 0 or away_box.get("fga", 0) <= 0:
        return None

    # 解析球員 Boxscore
    box_players = (summary.get("boxscore", {}) or {}).get("players", []) or []
    home_players: list[dict[str, Any]] = []
    away_players: list[dict[str, Any]] = []
    for pb in box_players:
        tid = str((pb.get("team", {}) or {}).get("id", "")).strip()
        if tid == home_tid:
            home_players = _parse_players_box(pb)
        elif tid == away_tid:
            away_players = _parse_players_box(pb)

    # 解析賽前傷停紀錄
    home_injuries: list[dict[str, str]] = []
    away_injuries: list[dict[str, str]] = []
    for inj_block in summary.get("injuries", []) or []:
        tid = str((inj_block.get("team", {}) or {}).get("id", "")).strip()
        parsed_inj = []
        for item in inj_block.get("injuries", []) or []:
            ath = item.get("athlete", {}) or {}
            pid = str(ath.get("id", "")).strip()
            if pid:
                parsed_inj.append({
                    "player_id": pid,
                    "name": str(ath.get("displayName", "")),
                    "status": str(item.get("status", "")),
                })
        if tid == home_tid:
            home_injuries = parsed_inj
        elif tid == away_tid:
            away_injuries = parsed_inj

    # 抓取歷史開盤／收盤盤口（隔離於 market_* 欄位）
    core_odds = fetch_json(f"{CORE_API_BASE}/events/{event_id}/competitions/{event_id}/odds")
    market_fields = extract_isolated_market_fields(
        core_odds,
        summary.get("pickcenter", []) or [],
    )

    record: dict[str, Any] = {
        "game_id": str(event_id),
        "season": int(season_year),
        "season_type": season_type,
        "game_utc": game_utc,
        "game_date_et": game_date_et,
        "neutral_site": bool(comp.get("neutralSite", False)),
        "venue_city": str(addr.get("city", "")),
        "venue_state": str(addr.get("state", "")),
        "is_overtime": ot_periods > 0,
        "ot_periods": ot_periods,
        "home_team": home_abbr,
        "away_team": away_abbr,
        "home_team_id": home_tid,
        "away_team_id": away_tid,
        "home_score": home_score,
        "away_score": away_score,
        "home_quarters": home_ls,
        "away_quarters": away_ls,
        "home_box": home_box,
        "away_box": away_box,
        "home_players": home_players,
        "away_players": away_players,
        "home_injuries": home_injuries,
        "away_injuries": away_injuries,
    }
    record.update(market_fields)
    return record
