"""Phase 2 即時數據源：Pinnacle 全球尖端盤 ＋ ESPN 賽程／傷停／臨場正選 ＋ 馬會籃球預置介面.

設計重點（100% 純 Python 標準庫、零第三方 API Key）：
1. **全球尖端盤先驗（Pinnacle Guest API）**：
   即時抓取 `https://guest.api.arcadia.pinnacle.com/0.1/leagues/487/` 賽前全場讓分（Spread）、大小分（Total）及獨贏（Moneyline），
   約 2.4% 低抽水去水共識線作為全系統之全球尖端錨點（`sharp_line`, `sharp_novig_prob`）。
2. **零售／滯後比價盤（Target Retail / HKJC Lag Book）**：
   - 香港特區政府已於 2026 年 4 月煞停馬會籃球博彩推出（現時 `bet.hkjc.com` 尚未提供籃球 GraphQL 接口）。
   - 本模組預置 `data/hkjc_live_override.json` 即插即用介面（日後馬會正式復推籃球開盤或人工填入馬會盤口時自動無縫切換）；
   - 在馬會籃球尚未開售期間，以 ESPN 即時 **DraftKings 開收盤線**（配合模擬馬會 ~6.8% 抽水賠率 `1.88 / 1.88`）與 Pinnacle 尖端去水共識線計算真實 **Sharp vs Retail/HKJC Line Lag EV**。
3. **臨場傷停與 T-30m 正選 5 人（ESPN Summary）**：
   即時拉取官方 `injuries`（`Out / Suspension / Doubtful / Day-To-Day`）及賽前 30 分鐘公佈之正選 5 人名單。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request

from argon_nba.espn_client import (
    CORE_API_BASE,
    SITE_API_BASE,
    _parse_american_odds,
    _parse_spread_line,
    _parse_total_line,
    _utc_to_et_date,
    extract_isolated_market_fields,
    fetch_json,
)
from argon_nba.layer4_decision import devig_two_way_american
from argon_nba.safety_gate import BRISBANE_TZ, format_brisbane
from argon_nba.schema import (
    LINEUP_MODE_CLOSE_T30M,
    LINEUP_MODE_OPEN_T6H,
    VALID_NBA_TEAM_IDS,
    PregameContext,
    PregameLineupInfo,
)

PINNACLE_MATCHUPS_URL = "https://guest.api.arcadia.pinnacle.com/0.1/leagues/487/matchups"
PINNACLE_MARKETS_URL = "https://guest.api.arcadia.pinnacle.com/0.1/leagues/487/markets/straight"

# 30 支 NBA 球隊完整名稱（含常見別名）-> ESPN 標準隊碼
NBA_TEAM_NAME_TO_ABBR: dict[str, str] = {
    "atlanta hawks": "ATL",
    "boston celtics": "BOS",
    "brooklyn nets": "BKN",
    "charlotte hornets": "CHA",
    "chicago bulls": "CHI",
    "cleveland cavaliers": "CLE",
    "dallas mavericks": "DAL",
    "denver nuggets": "DEN",
    "detroit pistons": "DET",
    "golden state warriors": "GS",
    "houston rockets": "HOU",
    "indiana pacers": "IND",
    "la clippers": "LAC",
    "los angeles clippers": "LAC",
    "los angeles lakers": "LAL",
    "la lakers": "LAL",
    "memphis grizzlies": "MEM",
    "miami heat": "MIA",
    "milwaukee bucks": "MIL",
    "minnesota timberwolves": "MIN",
    "new orleans pelicans": "NO",
    "new york knicks": "NY",
    "oklahoma city thunder": "OKC",
    "orlando magic": "ORL",
    "philadelphia 76ers": "PHI",
    "phoenix suns": "PHX",
    "portland trail blazers": "POR",
    "sacramento kings": "SAC",
    "san antonio spurs": "SA",
    "toronto raptors": "TOR",
    "utah jazz": "UTAH",
    "washington wizards": "WSH",
}

NBA_ABBR_TO_ZH: dict[str, str] = {
    "ATL": "鷹隊",
    "BOS": "塞爾特人",
    "BKN": "籃網",
    "CHA": "黃蜂",
    "CHI": "公牛",
    "CLE": "騎士",
    "DAL": "獨行俠",
    "DEN": "金塊",
    "DET": "活塞",
    "GS": "勇士",
    "HOU": "火箭",
    "IND": "溜馬",
    "LAC": "快艇",
    "LAL": "湖人",
    "MEM": "灰熊",
    "MIA": "熱火",
    "MIL": "公鹿",
    "MIN": "木狼",
    "NO": "塘鵝",
    "NY": "紐約人",
    "OKC": "雷霆",
    "ORL": "魔術",
    "PHI": "76人",
    "PHX": "太陽",
    "POR": "拓荒者",
    "SAC": "帝王",
    "SA": "馬刺",
    "TOR": "速龍",
    "UTAH": "爵士",
    "WSH": "巫師",
}


def normalize_team_abbr(name_or_abbr: str) -> str:
    raw = str(name_or_abbr or "").strip()
    if not raw:
        return ""
    up = raw.upper()
    if up in NBA_ABBR_TO_ZH:
        return up
    aliases = {"GSW": "GS", "NOP": "NO", "NYK": "NY", "SAS": "SA", "UTA": "UTAH", "WAS": "WSH", "PHX": "PHX"}
    if up in aliases:
        return aliases[up]
    return NBA_TEAM_NAME_TO_ABBR.get(raw.lower(), up)


@dataclass(frozen=True)
class PinnacleQuote:
    """Pinnacle 全球尖端盤即時賽前報價（全場 Period 0 非交替主盤）."""

    matchup_id: int
    start_time_utc: str
    home_team: str
    away_team: str
    spread_home: float | None
    spread_home_american: int | None
    spread_away_american: int | None
    spread_home_novig_prob: float | None
    total_line: float | None
    over_american: int | None
    under_american: int | None
    over_novig_prob: float | None
    ml_home_american: int | None
    ml_away_american: int | None


@dataclass(frozen=True)
class LiveUpcomingGame:
    """單場未來 48 小時 NBA 賽事之即時純籃球上下文 ＋ 隔離市場報價（尖端 Pinnacle ＋ 零售/馬會）."""

    game_id: str
    season: int
    season_type: int
    game_utc: str
    game_date_et: str
    tipoff_brisbane_str: str
    minutes_to_tipoff: float
    home_team: str
    away_team: str
    home_team_id: str
    away_team_id: str
    neutral_site: bool
    venue_city: str
    venue_state: str
    home_injuries: tuple[dict[str, str], ...]
    away_injuries: tuple[dict[str, str], ...]
    home_confirmed_starters: tuple[str, ...]
    away_confirmed_starters: tuple[str, ...]
    starters_confirmed: bool
    # 全部市場欄位隔離於單獨 dict，嚴格保留 market_* 前綴命名
    market_snapshot: dict[str, Any]


def fetch_pinnacle_live_nba(timeout: float = 15.0) -> dict[tuple[str, str, str], PinnacleQuote]:
    """拉取 Pinnacle 免費公開 Guest API 全部賽前 NBA 主盤報價.

    回傳鍵值：`(home_abbr, away_abbr, game_date_et)` -> `PinnacleQuote`。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) ArgonNBA/1.5",
        "Accept": "application/json",
    }

    def _get(url: str) -> Any:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        matchups = _get(PINNACLE_MATCHUPS_URL)
        markets = _get(PINNACLE_MARKETS_URL)
    except Exception:
        return {}

    if not isinstance(matchups, list) or not isinstance(markets, list):
        return {}

    # 依 matchupId 分組 Period=0 非交替主盤
    mkts_by_mid: dict[int, list[dict[str, Any]]] = {}
    for mk in markets:
        if not isinstance(mk, dict):
            continue
        if mk.get("period") != 0 or mk.get("isAlternate"):
            continue
        if mk.get("status") not in ("open", None):
            continue
        mid = mk.get("matchupId")
        if mid is not None:
            mkts_by_mid.setdefault(int(mid), []).append(mk)

    quotes: dict[tuple[str, str, str], PinnacleQuote] = {}
    for m in matchups:
        if not isinstance(m, dict):
            continue
        if m.get("type") != "matchup" or m.get("isLive") or m.get("parentId") is not None:
            continue
        parts = m.get("participants") or []
        home_raw = next((p.get("name", "") for p in parts if p.get("alignment") == "home"), "")
        away_raw = next((p.get("name", "") for p in parts if p.get("alignment") == "away"), "")
        home_abbr = normalize_team_abbr(home_raw)
        away_abbr = normalize_team_abbr(away_raw)
        if not home_abbr or not away_abbr:
            continue

        start_raw = str(m.get("startTime") or "")
        if not start_raw:
            continue
        start_utc, date_et = _utc_to_et_date(start_raw)
        mid = int(m["id"])
        m_mkts = mkts_by_mid.get(mid, [])

        sp_home: float | None = None
        sp_h_am: int | None = None
        sp_a_am: int | None = None
        tot_line: float | None = None
        ov_am: int | None = None
        un_am: int | None = None
        ml_h_am: int | None = None
        ml_a_am: int | None = None

        for mk in m_mkts:
            mtype = mk.get("type")
            prices = mk.get("prices") or []
            if mtype == "spread":
                hp = next((p for p in prices if p.get("designation") == "home"), None)
                ap = next((p for p in prices if p.get("designation") == "away"), None)
                if hp and ap and hp.get("points") is not None:
                    sp_home = _parse_spread_line(hp.get("points"))
                    sp_h_am = _parse_american_odds(hp.get("price"))
                    sp_a_am = _parse_american_odds(ap.get("price"))
            elif mtype == "total":
                op = next((p for p in prices if p.get("designation") == "over"), None)
                up = next((p for p in prices if p.get("designation") == "under"), None)
                if op and up and op.get("points") is not None:
                    tot_line = _parse_total_line(op.get("points"))
                    ov_am = _parse_american_odds(op.get("price"))
                    un_am = _parse_american_odds(up.get("price"))
            elif mtype == "moneyline":
                hp = next((p for p in prices if p.get("designation") == "home"), None)
                ap = next((p for p in prices if p.get("designation") == "away"), None)
                if hp and ap:
                    ml_h_am = _parse_american_odds(hp.get("price"))
                    ml_a_am = _parse_american_odds(ap.get("price"))

        sp_novig: float | None = None
        if sp_home is not None and sp_h_am is not None and sp_a_am is not None:
            sp_novig, _ = devig_two_way_american(sp_h_am, sp_a_am)

        ov_novig: float | None = None
        if tot_line is not None and ov_am is not None and un_am is not None:
            ov_novig, _ = devig_two_way_american(ov_am, un_am)

        quotes[(home_abbr, away_abbr, date_et)] = PinnacleQuote(
            matchup_id=mid,
            start_time_utc=start_utc,
            home_team=home_abbr,
            away_team=away_abbr,
            spread_home=sp_home,
            spread_home_american=sp_h_am,
            spread_away_american=sp_a_am,
            spread_home_novig_prob=round(sp_novig, 6) if sp_novig is not None else None,
            total_line=tot_line,
            over_american=ov_am,
            under_american=un_am,
            over_novig_prob=round(ov_novig, 6) if ov_novig is not None else None,
            ml_home_american=ml_h_am,
            ml_away_american=ml_a_am,
        )
    return quotes


def load_hkjc_override(override_path: Path | None) -> dict[str, dict[str, Any]]:
    """讀取可選 `data/hkjc_live_override.json`（馬會日後開售籃球或人工輸入馬會即時盤口時自動優先採用）."""
    if override_path is None or not override_path.exists():
        return {}
    try:
        raw = json.loads(override_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        pass
    return {}


def fetch_upcoming_nba_slate(
    now_utc: datetime | None = None,
    horizon_hours: float = 44.0,
    hkjc_override_path: Path | None = None,
) -> tuple[list[LiveUpcomingGame], dict[str, Any]]:
    """抓取未來 `horizon_hours` 小時內全部待開賽 NBA 賽事、即時傷停、臨場正選及 Pinnacle＋零售/馬會盤口."""
    now = now_utc or datetime.now(timezone.utc)
    pinnacle_map = fetch_pinnacle_live_nba()
    hkjc_overrides = load_hkjc_override(hkjc_override_path)

    # 覆蓋今日前一日（防時差）至未來兩日美東賽程
    base_d = now.date()
    query_dates = [
        (base_d + timedelta(days=offset)).strftime("%Y%m%d")
        for offset in (-1, 0, 1, 2)
    ]

    seen_eids: set[str] = set()
    upcoming: list[LiveUpcomingGame] = []

    for ds in query_dates:
        sb = fetch_json(f"{SITE_API_BASE}/scoreboard?dates={ds}")
        for ev in sb.get("events", []) or []:
            eid = str(ev.get("id", "")).strip()
            if not eid or eid in seen_eids:
                continue
            seen_eids.add(eid)

            st_type = int((ev.get("season", {}) or {}).get("type", 2) or 2)
            season_yr = int((ev.get("season", {}) or {}).get("year", now.year) or now.year)
            if st_type not in (2, 3, 5):
                continue

            comps = ev.get("competitions", []) or []
            if not comps:
                continue
            comp = comps[0]
            status_info = (comp.get("status", {}) or {}).get("type", {}) or {}
            state = str(status_info.get("state", "")).lower()
            if state != "pre":
                continue

            game_utc_str, game_date_et = _utc_to_et_date(str(comp.get("date", ev.get("date", ""))))
            tip_dt = datetime.fromisoformat(game_utc_str.replace("Z", "+00:00"))
            mins_to_tip = (tip_dt - now).total_seconds() / 60.0
            if mins_to_tip < -10.0 or mins_to_tip > horizon_hours * 60.0:
                continue

            competitors = comp.get("competitors", []) or []
            home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue
            home_tid = str(home_c.get("id") or home_c.get("team", {}).get("id", "")).strip()
            away_tid = str(away_c.get("id") or away_c.get("team", {}).get("id", "")).strip()
            if home_tid not in VALID_NBA_TEAM_IDS or away_tid not in VALID_NBA_TEAM_IDS:
                continue

            home_abbr = normalize_team_abbr(str(home_c.get("team", {}).get("abbreviation", "")))
            away_abbr = normalize_team_abbr(str(away_c.get("team", {}).get("abbreviation", "")))

            # 拉取單場 ESPN Summary（傷停名單 + T-30m 正選名單 + pickcenter）及 Core Odds（開盤/現盤）
            summary = fetch_json(f"{SITE_API_BASE}/summary?event={eid}")
            core_odds = fetch_json(f"{CORE_API_BASE}/events/{eid}/competitions/{eid}/odds")
            espn_mkt = extract_isolated_market_fields(core_odds, summary.get("pickcenter", []) or [])

            # 解析 ESPN 即時傷停
            home_inj: list[dict[str, str]] = []
            away_inj: list[dict[str, str]] = []
            for ib in summary.get("injuries", []) or []:
                tid = str((ib.get("team", {}) or {}).get("id", "")).strip()
                parsed = []
                for item in ib.get("injuries", []) or []:
                    ath = item.get("athlete", {}) or {}
                    pid = str(ath.get("id", "")).strip()
                    if pid:
                        parsed.append({
                            "player_id": pid,
                            "name": str(ath.get("displayName", "")),
                            "status": str(item.get("status", "")),
                            "detail": str(item.get("shortComment", "") or item.get("longComment", ""))[:120],
                        })
                if tid == home_tid:
                    home_inj = parsed
                elif tid == away_tid:
                    away_inj = parsed

            # 檢查 ESPN 是否已公佈臨場正選 5 人（通常於開波前 25–35 分鐘寫入 boxscore.players 或 rosters）
            home_starters: list[str] = []
            away_starters: list[str] = []
            for pb in (summary.get("boxscore", {}) or {}).get("players", []) or []:
                tid = str((pb.get("team", {}) or {}).get("id", "")).strip()
                blocks = pb.get("statistics", []) or []
                if not blocks:
                    continue
                st_ids = [
                    str((a.get("athlete", {}) or {}).get("id", "")).strip()
                    for a in blocks[0].get("athletes", []) or []
                    if a.get("starter")
                ]
                if tid == home_tid:
                    home_starters = [x for x in st_ids if x][:5]
                elif tid == away_tid:
                    away_starters = [x for x in st_ids if x][:5]

            starters_ok = len(home_starters) == 5 and len(away_starters) == 5

            # 匹配 Pinnacle 尖端盤報價（容許美東跨日 +-1 日模糊對齊）
            pin_q = pinnacle_map.get((home_abbr, away_abbr, game_date_et))
            if pin_q is None:
                for alt_key, qval in pinnacle_map.items():
                    if alt_key[0] == home_abbr and alt_key[1] == away_abbr:
                        pin_dt = datetime.fromisoformat(qval.start_time_utc.replace("Z", "+00:00"))
                        if abs((pin_dt - tip_dt).total_seconds()) <= 6 * 3600:
                            pin_q = qval
                            break

            # 檢查是否有馬會人工／實盤覆寫盤口
            hkjc_key = f"{away_abbr}@{home_abbr}"
            hkjc_ov = hkjc_overrides.get(eid) or hkjc_overrides.get(hkjc_key) or {}

            # 組合隔離 `market_*` 報價字典
            retail_sp = hkjc_ov.get("spread_home") if hkjc_ov.get("spread_home") is not None else espn_mkt.get("market_spread_home_close")
            retail_tot = hkjc_ov.get("total_line") if hkjc_ov.get("total_line") is not None else espn_mkt.get("market_total_close")
            retail_source = "HKJC_LIVE" if hkjc_ov else f"{espn_mkt.get('market_provider') or 'DraftKings'} (模擬馬會 1.88)"
            hkjc_sp_odds_h = float(hkjc_ov.get("spread_home_odds", 1.88))
            hkjc_sp_odds_a = float(hkjc_ov.get("spread_away_odds", 1.88))
            hkjc_tot_odds_o = float(hkjc_ov.get("over_odds", 1.88))
            hkjc_tot_odds_u = float(hkjc_ov.get("under_odds", 1.88))

            sharp_sp = pin_q.spread_home if (pin_q and pin_q.spread_home is not None) else espn_mkt.get("market_spread_home_close")
            sharp_sp_novig_h = (
                pin_q.spread_home_novig_prob
                if (pin_q and pin_q.spread_home_novig_prob is not None)
                else devig_two_way_american(
                    espn_mkt.get("market_spread_home_odds_close"),
                    espn_mkt.get("market_spread_away_odds_close"),
                )[0]
            )
            sharp_tot = pin_q.total_line if (pin_q and pin_q.total_line is not None) else espn_mkt.get("market_total_close")
            sharp_ov_novig = (
                pin_q.over_novig_prob
                if (pin_q and pin_q.over_novig_prob is not None)
                else devig_two_way_american(
                    espn_mkt.get("market_over_odds_close"),
                    espn_mkt.get("market_under_odds_close"),
                )[0]
            )

            mkt_snap: dict[str, Any] = dict(espn_mkt)
            mkt_snap.update({
                "market_sharp_provider": "Pinnacle" if pin_q is not None else (espn_mkt.get("market_provider") or "ESPN"),
                "market_sharp_spread_home": sharp_sp,
                "market_sharp_spread_home_novig": round(sharp_sp_novig_h, 6) if sharp_sp is not None else None,
                "market_sharp_spread_home_odds": pin_q.spread_home_american if pin_q else espn_mkt.get("market_spread_home_odds_close"),
                "market_sharp_spread_away_odds": pin_q.spread_away_american if pin_q else espn_mkt.get("market_spread_away_odds_close"),
                "market_sharp_total": sharp_tot,
                "market_sharp_over_novig": round(sharp_ov_novig, 6) if sharp_tot is not None else None,
                "market_sharp_over_odds": pin_q.over_american if pin_q else espn_mkt.get("market_over_odds_close"),
                "market_sharp_under_odds": pin_q.under_american if pin_q else espn_mkt.get("market_under_odds_close"),
                "market_retail_source": retail_source,
                "market_hkjc_is_live": bool(hkjc_ov),
                "market_retail_spread_home": retail_sp,
                "market_retail_total": retail_tot,
                "market_hkjc_spread_home_odds": hkjc_sp_odds_h,
                "market_hkjc_spread_away_odds": hkjc_sp_odds_a,
                "market_hkjc_over_odds": hkjc_tot_odds_o,
                "market_hkjc_under_odds": hkjc_tot_odds_u,
            })

            venue = (summary.get("gameInfo", {}) or {}).get("venue", {}) or {}
            addr = venue.get("address", {}) or {}

            upcoming.append(
                LiveUpcomingGame(
                    game_id=eid,
                    season=season_yr,
                    season_type=st_type,
                    game_utc=game_utc_str,
                    game_date_et=game_date_et,
                    tipoff_brisbane_str=format_brisbane(tip_dt, "%m-%d %H:%M AEST"),
                    minutes_to_tipoff=round(mins_to_tip, 1),
                    home_team=home_abbr,
                    away_team=away_abbr,
                    home_team_id=home_tid,
                    away_team_id=away_tid,
                    neutral_site=bool(comp.get("neutralSite", False)),
                    venue_city=str(addr.get("city", "")),
                    venue_state=str(addr.get("state", "")),
                    home_injuries=tuple(home_inj),
                    away_injuries=tuple(away_inj),
                    home_confirmed_starters=tuple(home_starters),
                    away_confirmed_starters=tuple(away_starters),
                    starters_confirmed=starters_ok,
                    market_snapshot=mkt_snap,
                )
            )

    upcoming.sort(key=lambda g: (g.game_utc, g.game_id))
    meta = {
        "fetched_at_brisbane": format_brisbane(now, "%Y-%m-%d %H:%M AEST"),
        "pinnacle_live_count": len(pinnacle_map),
        "upcoming_games_count": len(upcoming),
        "hkjc_basketball_status": (
            "LIVE_OVERRIDE_ACTIVE"
            if hkjc_overrides
            else "SUSPENDED_BY_HKSAR_GOV_APR2026_USING_PINNACLE_VS_RETAIL_SIM188"
        ),
    }
    return upcoming, meta


def live_game_to_pregame_context(game: LiveUpcomingGame, mode: str) -> PregameContext:
    """將即時未開賽賽事轉為嚴格零賠率 `PregameContext`（`open_t6h` 或 `close_t30m`）."""
    if mode == LINEUP_MODE_OPEN_T6H:
        empty = PregameLineupInfo(mode=LINEUP_MODE_OPEN_T6H)
        return PregameContext(
            game_id=game.game_id,
            season=game.season,
            season_type=game.season_type,
            game_utc=game.game_utc,
            game_date_et=game.game_date_et,
            home_team=game.home_team,
            away_team=game.away_team,
            home_team_id=game.home_team_id,
            away_team_id=game.away_team_id,
            neutral_site=game.neutral_site,
            venue_city=game.venue_city,
            venue_state=game.venue_state,
            home_lineup=empty,
            away_lineup=empty,
            lineup_mode=LINEUP_MODE_OPEN_T6H,
        )

    def _build_lineup(injuries: tuple[dict[str, str], ...], starters: tuple[str, ...]) -> PregameLineupInfo:
        out_ids: set[str] = set()
        doubtful_ids: set[str] = set()
        for inj in injuries:
            pid = str(inj.get("player_id", "")).strip()
            st = str(inj.get("status", "")).upper()
            if not pid:
                continue
            if any(tok in st for tok in ("OUT", "SUSP", "INACTIVE")):
                out_ids.add(pid)
            elif any(tok in st for tok in ("DOUBT", "QUEST", "DAY-TO-DAY")):
                # 賽前 Day-To-Day / Questionable 保守歸入 doubtful（僅作輕微折減，直至正選確認）
                if "DOUBT" in st:
                    doubtful_ids.add(pid)
        return PregameLineupInfo(
            active_player_ids=(),  # 賽前只有官方正選 5 人與傷停名單，絕不偽造板凳名單
            starter_player_ids=tuple(starters[:5]),
            out_player_ids=tuple(sorted(out_ids)),
            doubtful_player_ids=tuple(sorted(doubtful_ids)),
            mode=LINEUP_MODE_CLOSE_T30M,
        )

    return PregameContext(
        game_id=game.game_id,
        season=game.season,
        season_type=game.season_type,
        game_utc=game.game_utc,
        game_date_et=game.game_date_et,
        home_team=game.home_team,
        away_team=game.away_team,
        home_team_id=game.home_team_id,
        away_team_id=game.away_team_id,
        neutral_site=game.neutral_site,
        venue_city=game.venue_city,
        venue_state=game.venue_state,
        home_lineup=_build_lineup(game.home_injuries, game.home_confirmed_starters),
        away_lineup=_build_lineup(game.away_injuries, game.away_confirmed_starters),
        lineup_mode=LINEUP_MODE_CLOSE_T30M,
    )
