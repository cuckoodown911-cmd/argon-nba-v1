"""數據結構與嚴格反洩漏／反賠率脫敏隔離器（Schema & Anti-Leakage Sanitizers）.

Phase 1.5 升級規範：
1. 所有莊家盤口與賠率欄位一律強制以 `market_` 前綴命名；進入 Layer 1–3 前必須經過 `strip_market_fields()`。
2. 嚴格拆開兩種賽前陣容時間軸模式，徹底消除陣容前視與垃圾時間板凳人數洩漏：
   - `mode="open_t6h"`（對應 Benchmark B 早盤開盤線測試）：
     嚴禁讀取目標賽事 Boxscore 任何球員欄位（包括 `minutes`、`starter`、`did_not_play`、`injuries`），
     `PregameLineupInfo` 所有名單強制為空 tuple，只允許 Layer 2 使用 `< target_game_utc` 歷史滾動輪換與賽程疲勞。
   - `mode="close_t30m"`（對應 Benchmark A 臨場 T-30m 測試與實戰臨場巡邏）：
     只允許 Layer 2 讀取「官方正選 5 人（`starter_player_ids`）」及判定「歷史 Top-8 核心輪換中明確缺陣者」，
     第 9–15 名板凳末端球員是否於垃圾時間上陣在數學上被 100% 剔除。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MARKET_PREFIX = "market_"

LINEUP_MODE_OPEN_T6H = "open_t6h"
LINEUP_MODE_CLOSE_T30M = "close_t30m"
VALID_LINEUP_MODES: frozenset[str] = frozenset({
    LINEUP_MODE_OPEN_T6H,
    LINEUP_MODE_CLOSE_T30M,
})

# 30 支官方 NBA 球隊 ESPN Team ID（1..30），用於排除明星賽或海外表演賽
VALID_NBA_TEAM_IDS: frozenset[str] = frozenset(str(i) for i in range(1, 31))

# 高原主場（海拔 > 4,000 英尺）：Denver Nuggets (ID=7, 5280ft), Utah Jazz (ID=26, 4226ft)
ALTITUDE_HOME_TEAMS: dict[str, float] = {
    "DEN": 1.0,   # ~5,280 ft (Mile High)
    "UTAH": 0.55, # ~4,226 ft (Salt Lake City)
    "UTA": 0.55,
}

# 禁止流入賽前目標賽事 Context 的賽後結果欄位
POSTGAME_OUTCOME_KEYS: frozenset[str] = frozenset({
    "home_score",
    "away_score",
    "home_box",
    "away_box",
    "is_overtime",
    "ot_periods",
    "home_quarters",
    "away_quarters",
})


def strip_market_fields(record: dict[str, Any]) -> dict[str, Any]:
    """徹底剝離字典（含巢狀結構）內所有以 `market_` 開頭之盤口與賠率欄位."""
    cleaned: dict[str, Any] = {}
    for k, v in record.items():
        if k.startswith(MARKET_PREFIX):
            continue
        if isinstance(v, dict):
            cleaned[k] = strip_market_fields(v)
        elif isinstance(v, list):
            cleaned[k] = [
                strip_market_fields(item) if isinstance(item, dict) else item
                for item in v
            ]
        else:
            cleaned[k] = v
    return cleaned


def assert_no_market_fields(obj: Any, path: str = "root") -> None:
    """執行期防衛斷言：遞迴檢查所有巢狀 dict/list，若發現任何 `market_` 欄位殘留即刻拋出 AssertionError."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.startswith(MARKET_PREFIX):
                raise AssertionError(f"反賠率隔離違規：於 {path}.{k} 偵測到莊家欄位！")
            elif not isinstance(k, str) and str(k).startswith(MARKET_PREFIX):
                raise AssertionError(f"反賠率隔離違規：於 {path}.{k} 偵測到莊家欄位！")
            if isinstance(v, (dict, list)):
                assert_no_market_fields(v, path)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                assert_no_market_fields(item, path)


@dataclass(frozen=True)
class PregameLineupInfo:
    """賽前已知陣容狀態（絕不包含該場實際上場分鐘或賽後統計數據）."""

    active_player_ids: tuple[str, ...] = ()
    starter_player_ids: tuple[str, ...] = ()
    out_player_ids: tuple[str, ...] = ()
    doubtful_player_ids: tuple[str, ...] = ()
    mode: str = LINEUP_MODE_CLOSE_T30M


@dataclass(frozen=True)
class PregameContext:
    """待預測目標賽事的純賽前已知資訊（100% 零賠率、100% 零賽果）."""

    game_id: str
    season: int
    season_type: int
    game_utc: str
    game_date_et: str
    home_team: str
    away_team: str
    home_team_id: str
    away_team_id: str
    neutral_site: bool
    venue_city: str
    venue_state: str
    home_lineup: PregameLineupInfo
    away_lineup: PregameLineupInfo
    lineup_mode: str = LINEUP_MODE_CLOSE_T30M


def extract_pregame_lineup(
    players_list: list[dict[str, Any]],
    injuries_list: list[dict[str, Any]] | None = None,
    mode: str = LINEUP_MODE_CLOSE_T30M,
) -> PregameLineupInfo:
    """按指定時間軸模式提取賽前陣容資訊.

    - `open_t6h`：嚴禁讀取目標場任何球員／傷停欄位，直接回傳全空 tuple。
    - `close_t30m`：提取官方正選 5 人（`starter_player_ids`）與出賽／缺陣 ID 供 Layer 2 比對歷史 Top-8 核心缺陣
      （第 9–15 名板凳末端球員於 Layer 2 會被硬性過濾剔除）。
    """
    if mode not in VALID_LINEUP_MODES:
        raise ValueError(f"不支援之陣容模式 {mode!r}，必須為 {sorted(VALID_LINEUP_MODES)}")

    if mode == LINEUP_MODE_OPEN_T6H:
        return PregameLineupInfo(
            active_player_ids=(),
            starter_player_ids=(),
            out_player_ids=(),
            doubtful_player_ids=(),
            mode=LINEUP_MODE_OPEN_T6H,
        )

    active_ids: list[str] = []
    starter_ids: list[str] = []
    out_ids: set[str] = set()
    doubtful_ids: set[str] = set()

    for p in players_list:
        pid = str(p.get("player_id", "")).strip()
        if not pid:
            continue
        dnp = bool(p.get("did_not_play", False))
        mins = float(p.get("minutes", 0.0) or 0.0)
        is_starter = bool(p.get("starter", False))
        if not dnp and mins > 0.0:
            active_ids.append(pid)
            if is_starter:
                starter_ids.append(pid)
        else:
            reason = str(p.get("dnp_reason", "")).upper()
            if "COACH" not in reason:
                out_ids.add(pid)

    if injuries_list:
        for inj in injuries_list:
            pid = str(inj.get("player_id", "")).strip()
            status = str(inj.get("status", "")).upper()
            if not pid:
                continue
            if "OUT" in status and pid not in active_ids:
                out_ids.add(pid)
            elif "DOUBT" in status and pid not in active_ids:
                doubtful_ids.add(pid)

    return PregameLineupInfo(
        active_player_ids=tuple(active_ids),
        starter_player_ids=tuple(starter_ids[:5]),
        out_player_ids=tuple(sorted(out_ids)),
        doubtful_player_ids=tuple(sorted(doubtful_ids)),
        mode=LINEUP_MODE_CLOSE_T30M,
    )


def to_pregame_context(
    raw_record: dict[str, Any],
    mode: str = LINEUP_MODE_CLOSE_T30M,
) -> PregameContext:
    """將原始賽事記錄轉換為嚴格賽前 PregameContext（完全剝離賽後分數、Boxscore 與盤口）."""
    if mode not in VALID_LINEUP_MODES:
        raise ValueError(f"不支援之陣容模式 {mode!r}，必須為 {sorted(VALID_LINEUP_MODES)}")

    sanitized = strip_market_fields(raw_record)
    assert_no_market_fields(sanitized)

    if mode == LINEUP_MODE_OPEN_T6H:
        # 物理隔絕：完全不存取 sanitized["home_players"] / ["away_players"] / ["*_injuries"]
        empty_lineup = PregameLineupInfo(
            active_player_ids=(),
            starter_player_ids=(),
            out_player_ids=(),
            doubtful_player_ids=(),
            mode=LINEUP_MODE_OPEN_T6H,
        )
        home_lineup = empty_lineup
        away_lineup = empty_lineup
    else:
        home_lineup = extract_pregame_lineup(
            sanitized.get("home_players", []),
            sanitized.get("home_injuries", []),
            mode=LINEUP_MODE_CLOSE_T30M,
        )
        away_lineup = extract_pregame_lineup(
            sanitized.get("away_players", []),
            sanitized.get("away_injuries", []),
            mode=LINEUP_MODE_CLOSE_T30M,
        )

    return PregameContext(
        game_id=str(sanitized["game_id"]),
        season=int(sanitized["season"]),
        season_type=int(sanitized.get("season_type", 2)),
        game_utc=str(sanitized["game_utc"]),
        game_date_et=str(sanitized["game_date_et"]),
        home_team=str(sanitized["home_team"]),
        away_team=str(sanitized["away_team"]),
        home_team_id=str(sanitized.get("home_team_id", "")),
        away_team_id=str(sanitized.get("away_team_id", "")),
        neutral_site=bool(sanitized.get("neutral_site", False)),
        venue_city=str(sanitized.get("venue_city", "")),
        venue_state=str(sanitized.get("venue_state", "")),
        home_lineup=home_lineup,
        away_lineup=away_lineup,
        lineup_mode=mode,
    )


def filter_strict_historical_games(
    all_games: list[dict[str, Any]],
    before_game_utc: str,
    before_date_et: str | None = None,
    strict_date_level: bool = False,
) -> list[dict[str, Any]]:
    """嚴格時序過濾器：只返回早於目標賽事時間（`< game_utc` 或 `< game_date_et`）且已剝離 `market_*` 之歷史比賽."""
    history: list[dict[str, Any]] = []
    for g in all_games:
        if strict_date_level and before_date_et is not None:
            if str(g["game_date_et"]) >= before_date_et:
                continue
        else:
            if str(g["game_utc"]) >= before_game_utc:
                continue
        clean_g = strip_market_fields(g)
        assert_no_market_fields(clean_g)
        history.append(clean_g)
    return history
