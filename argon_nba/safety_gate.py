"""本金保護硬閘口（Bankroll Protection Hard Gate）.

Phase 1 嚴格紀律：
- 預設所有輸出強制掛上 `[🧪 模擬進化驗證中・勿落真錢]` 標籤。
- 未經樣本外 Walk-Forward 盲測證實具備真實正向優勢並獲人工審閱解鎖前，
  任何實盤推送或真實下單接口一律硬性攔截（Raise LiveTradingLockedError）。
"""

from __future__ import annotations

SIMULATION_BANNER = "[🧪 模擬進化驗證中・勿落真錢]"

# Phase 1 硬鎖：必須維持 False，未經人工審閱拍板嚴禁改為 True
PHASE2_LIVE_UNLOCKED: bool = False

ALLOWED_LOW_VIG_POOLS: frozenset[str] = frozenset({"SPREAD", "TOTAL"})
FORBIDDEN_POOLS: frozenset[str] = frozenset({"PARLAY", "ALL_UP", "MONEYLINE", "FIRST_HALF", "PROPS"})


class LiveTradingLockedError(RuntimeError):
    """當系統仍處於 Phase 1 盲測驗證期而嘗試呼叫實盤推送時拋出."""


class ForbiddenPoolError(ValueError):
    """當嘗試評估串關或高抽水獨贏池時拋出."""


def format_protected_header(title: str) -> str:
    """為所有報告、終端輸出或訊息強制加上本金保護水印."""
    clean = title.strip()
    if SIMULATION_BANNER in clean:
        return clean
    return f"{SIMULATION_BANNER} {clean}"


def assert_live_push_allowed() -> None:
    """Phase 1 硬閘口：封鎖一切實盤推送（Telegram / Muse / 自動巡邏落注）."""
    if not PHASE2_LIVE_UNLOCKED:
        raise LiveTradingLockedError(
            f"{SIMULATION_BANNER} 系統目前處於 Phase 1 盲測驗貨階段，實盤推送已被硬閘口封鎖！"
        )


def assert_allowed_pool(pool: str) -> str:
    """嚴格只允許單場讓分盤（SPREAD）與單場大小分（TOTAL），永不買串關或高抽水獨贏."""
    normalized = pool.strip().upper()
    if normalized in FORBIDDEN_POOLS or normalized not in ALLOWED_LOW_VIG_POOLS:
        raise ForbiddenPoolError(
            f"禁止投注池 {pool!r}：系統嚴格只評估單場 SPREAD 與 TOTAL，永不買串關或高抽水獨贏。"
        )
    return normalized
