"""本金保護硬閘口與 Brisbane 時區規範（Bankroll Protection Hard Gate & Brisbane AEST）.

Phase 2 紙上模擬觀察期紀律：
- `PHASE2_LIVE_UNLOCKED = False`（真錢落注永久硬鎖，直至紙上巡邏累積足夠真實滯後價差樣本並獲人工審批解鎖）。
- `PHASE2_PAPER_PATROL_ENABLED = True`（允許 Phase 2 自動巡邏、紙上記帳及附帶 `[🧪 模擬進化驗證中・勿落真錢]` 水印之 Telegram / Muse 模擬快報）。
- 全部排程、日結與展示時間統一採用 **澳洲布里斯本時間（Australia/Brisbane, AEST = UTC+10，全年無夏令時間）**。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

SIMULATION_BANNER = "[🧪 模擬進化驗證中・勿落真錢]"

# 真錢落注硬鎖：嚴禁未經人工審批改為 True
PHASE2_LIVE_UNLOCKED: bool = False

# Phase 2 紙上模擬雙盲巡邏開關（所有推送強制加上 SIMULATION_BANNER 水印）
PHASE2_PAPER_PATROL_ENABLED: bool = True

# 澳洲布里斯本時區（AEST = UTC+10，全年不實施夏令時間）
BRISBANE_TZ = timezone(timedelta(hours=10), name="AEST")
BRISBANE_TZ_LABEL = "Brisbane AEST (UTC+10)"

ALLOWED_LOW_VIG_POOLS: frozenset[str] = frozenset({"SPREAD", "TOTAL"})
FORBIDDEN_POOLS: frozenset[str] = frozenset({"PARLAY", "ALL_UP", "MONEYLINE", "FIRST_HALF", "PROPS"})


class LiveTradingLockedError(RuntimeError):
    """當系統仍處於紙上驗證期而嘗試呼叫真錢落注接口時拋出."""


class ForbiddenPoolError(ValueError):
    """當嘗試評估串關或高抽水獨贏池時拋出."""


def format_protected_header(title: str) -> str:
    """為所有報告、終端輸出、Telegram 或 Muse 訊息強制加上本金保護水印."""
    clean = title.strip()
    if SIMULATION_BANNER in clean:
        return clean
    return f"{SIMULATION_BANNER} {clean}"


def assert_live_push_allowed() -> None:
    """真錢落注硬閘口：封鎖一切無水印真錢下單指令."""
    if not PHASE2_LIVE_UNLOCKED:
        raise LiveTradingLockedError(
            f"{SIMULATION_BANNER} 系統目前處於紙上模擬驗證期，真錢落注已被硬閘口封鎖！"
        )


def assert_allowed_pool(pool: str) -> str:
    """嚴格只允許單場讓分盤（SPREAD）與單場大小分（TOTAL），永不買串關或高抽水獨贏."""
    normalized = pool.strip().upper()
    if normalized in FORBIDDEN_POOLS or normalized not in ALLOWED_LOW_VIG_POOLS:
        raise ForbiddenPoolError(
            f"禁止投注池 {pool!r}：系統嚴格只評估單場 SPREAD 與 TOTAL，永不買串關或高抽水獨贏。"
        )
    return normalized


def now_brisbane() -> datetime:
    """回傳當前澳洲布里斯本時間（UTC+10 AEST）."""
    return datetime.now(timezone.utc).astimezone(BRISBANE_TZ)


def to_brisbane(dt_or_iso: datetime | str) -> datetime:
    """將 UTC datetime 或 ISO 字串轉為布里斯本時間（UTC+10 AEST）."""
    if isinstance(dt_or_iso, datetime):
        dt = dt_or_iso
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(BRISBANE_TZ)
    s = str(dt_or_iso).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(BRISBANE_TZ)


def format_brisbane(dt_or_iso: datetime | str, fmt: str = "%Y-%m-%d %H:%M AEST") -> str:
    """將時間格式化為標準布里斯本時間字串."""
    return to_brisbane(dt_or_iso).strftime(fmt)
