"""Argon NBA v1.5 — Phase 2 紙上模擬戰績圖表（純標準庫 SVG）與 CLV 看板生成器.

輸出：
- `docs/results_chart.svg`：深色高解析度純向量 SVG（4 張 KPI 卡 ＋ 累積淨盈虧走勢曲線 ＋ 分池／分階段表現條）。
- `docs/results.md`：公開透明核銷戰績頁（嚴格掛上 `[🧪 模擬進化驗證中・勿落真錢]` 水印，全部時間採用 Brisbane AEST）。
"""

from __future__ import annotations

from datetime import datetime
import html
import json
from pathlib import Path
from typing import Any

from argon_nba.safety_gate import BRISBANE_TZ_LABEL, SIMULATION_BANNER, format_brisbane, format_protected_header


def load_paper_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rows.append(json.loads(s))
        except Exception:
            continue
    return rows


def compute_paper_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    settled = [r for r in rows if r.get("status") == "SETTLED"]
    pending = [r for r in rows if r.get("status") != "SETTLED"]

    wins = sum(1 for r in settled if r.get("result") == "WIN")
    losses = sum(1 for r in settled if r.get("result") == "LOSS")
    pushes = sum(1 for r in settled if r.get("result") == "PUSH")
    decided = wins + losses
    win_rate = (100.0 * wins / decided) if decided > 0 else 0.0

    net_u_hkjc = round(sum(float(r.get("pnl_hkjc_u", 0.0)) for r in settled), 2)
    net_u_us = round(sum(float(r.get("pnl_us_u", 0.0)) for r in settled), 2)
    roi_hkjc = round(100.0 * net_u_hkjc / len(settled), 2) if settled else 0.0
    roi_us = round(100.0 * net_u_us / len(settled), 2) if settled else 0.0

    clv_pcts = [float(r["clv_pct"]) for r in settled if r.get("clv_pct") is not None]
    avg_clv = round(sum(clv_pcts) / len(clv_pcts), 2) if clv_pcts else None

    lags = [float(r["line_lag_pts"]) for r in rows if r.get("line_lag_pts") is not None]
    avg_lag = round(sum(lags) / len(lags), 3) if lags else 0.0

    return {
        "total_logged": len(rows),
        "pending_count": len(pending),
        "settled_count": len(settled),
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate_pct": round(win_rate, 1),
        "net_u_hkjc": net_u_hkjc,
        "net_u_us": net_u_us,
        "roi_hkjc_pct": roi_hkjc,
        "roi_us_pct": roi_us,
        "avg_clv_pct": avg_clv,
        "avg_lag_pts": avg_lag,
    }


def render_results_svg(
    rows: list[dict[str, Any]],
    now_utc: datetime,
    svg_path: Path,
) -> str:
    """生成深色向量 SVG 戰績與累積盈虧走勢圖（純 Python 標準庫字串組裝）."""
    stats = compute_paper_stats(rows)
    settled = [r for r in rows if r.get("status") == "SETTLED"]
    sp_stats = compute_paper_stats([r for r in rows if r.get("pool") == "SPREAD"])
    tot_stats = compute_paper_stats([r for r in rows if r.get("pool") == "TOTAL"])

    w, h = 920, 480
    updated_str = format_brisbane(now_utc, "%Y-%m-%d %H:%M AEST")

    # 計算累積曲線點
    cum_points: list[tuple[int, float, str]] = [(0, 0.0, "Start")]
    running = 0.0
    for idx, r in enumerate(settled, start=1):
        running += float(r.get("pnl_hkjc_u", 0.0))
        cum_points.append((idx, round(running, 3), str(r.get("matchup", f"#{idx}"))))

    chart_x0, chart_y0 = 64, 215
    chart_w, chart_h = 540, 210

    ys = [p[1] for p in cum_points]
    y_min = min(-1.5, min(ys) - 0.8)
    y_max = max(1.5, max(ys) + 0.8)
    y_span = max(0.5, y_max - y_min)
    x_max = max(1, len(cum_points) - 1)

    def _px(i: int) -> float:
        return chart_x0 + (i / x_max) * chart_w

    def _py(val: float) -> float:
        return chart_y0 + chart_h - ((val - y_min) / y_span) * chart_h

    zero_y = _py(0.0)
    poly_pts = " ".join(f"{_px(i):.1f},{_py(v):.1f}" for i, v, _ in cum_points)
    line_color = "#22c55e" if stats["net_u_hkjc"] >= 0 else "#ef4444"

    clv_display = f"{stats['avg_clv_pct']:+.2f}%" if stats["avg_clv_pct"] is not None else "待收盤核銷"
    net_color = "#22c55e" if stats["net_u_hkjc"] >= 0 else "#f87171"

    dots_svg: list[str] = []
    for i, v, _lbl in cum_points[1:]:
        dot_c = "#22c55e" if v >= cum_points[i - 1][1] else "#ef4444"
        dots_svg.append(f'<circle cx="{_px(i):.1f}" cy="{_py(v):.1f}" r="4" fill="{dot_c}" stroke="#0f172a" stroke-width="1.5"/>')

    # 右側池別與狀態摘要卡
    def _bar_width(rate_pct: float) -> float:
        return max(4.0, min(200.0, (rate_pct / 100.0) * 200.0))

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<defs>',
        '  <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '    <stop offset="0%" stop-color="#0b1120"/>',
        '    <stop offset="100%" stop-color="#111827"/>',
        '  </linearGradient>',
        '</defs>',
        f'<rect width="{w}" height="{h}" rx="14" fill="url(#bgGrad)"/>',
        # Header banner
        f'<text x="28" y="34" fill="#f59e0b" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="700">{html.escape(SIMULATION_BANNER)} PHASE 2 紙上模擬戰績追蹤</text>',
        '<text x="28" y="60" fill="#f8fafc" font-family="ui-sans-serif, system-ui, sans-serif" font-size="22" font-weight="700">Argon NBA v1.5 — 模擬馬會 1.88 滯後價差戰績與 CLV 曲線</text>',
        f'<text x="{w - 28}" y="34" text-anchor="end" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="12">Updated: {html.escape(updated_str)}</text>',
        f'<text x="{w - 28}" y="54" text-anchor="end" fill="#64748b" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">僅限單場 Spread / Total ｜ 盈虧平衡線 53.19%</text>',
        # 4 KPI Cards
        # Card 1: Settled / Pending
        '<rect x="28" y="80" width="206" height="88" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1"/>',
        '<text x="44" y="103" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">紙上核銷戰績 (勝-負-走)</text>',
        f'<text x="44" y="135" fill="#f8fafc" font-family="ui-monospace, monospace" font-size="23" font-weight="700">{stats["wins"]}-{stats["losses"]}-{stats["pushes"]}</text>',
        f'<text x="44" y="156" fill="#38bdf8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">待完場核銷：{stats["pending_count"]} 注 ｜ 勝率 {stats["win_rate_pct"]:.1f}%</text>',
        # Card 2: HKJC 1.88 Net Units & ROI
        '<rect x="248" y="80" width="206" height="88" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1"/>',
        '<text x="264" y="103" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">模擬馬會 1.88 淨盈虧 / ROI</text>',
        f'<text x="264" y="135" fill="{net_color}" font-family="ui-monospace, monospace" font-size="23" font-weight="700">{stats["net_u_hkjc"]:+.2f} u</text>',
        f'<text x="264" y="156" fill="#cbd5e1" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">馬會 ROI {stats["roi_hkjc_pct"]:+.1f}% ｜ 美盤 -110 {stats["roi_us_pct"]:+.1f}%</text>',
        # Card 3: CLV %
        '<rect x="468" y="80" width="206" height="88" rx="10" fill="#1e293b" stroke="#334155" stroke-width="1"/>',
        '<text x="484" y="103" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">平均收盤價值 (CLV%)</text>',
        f'<text x="484" y="135" fill="#a78bfa" font-family="ui-monospace, monospace" font-size="23" font-weight="700">{html.escape(clv_display)}</text>',
        f'<text x="484" y="156" fill="#cbd5e1" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12">平均線位滯後：{stats["avg_lag_pts"]:+.2f} 分</text>',
        # Card 4: Hard Gate Status
        '<rect x="688" y="80" width="204" height="88" rx="10" fill="#1e293b" stroke="#f59e0b" stroke-width="1"/>',
        '<text x="704" y="103" fill="#fbbf24" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="700">本金保護硬閘口</text>',
        '<text x="704" y="135" fill="#fde68a" font-family="ui-monospace, monospace" font-size="19" font-weight="700">PAPER ONLY</text>',
        '<text x="704" y="156" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">PHASE2_LIVE_UNLOCKED=False</text>',
        # Left panel: Cumulative PnL Curve
        '<rect x="28" y="186" width="598" height="266" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>',
        '<text x="46" y="208" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="600">累積紙上淨盈虧曲線（模擬馬會 1.88 平注單位）</text>',
        f'<line x1="{chart_x0}" y1="{zero_y:.1f}" x2="{chart_x0 + chart_w}" y2="{zero_y:.1f}" stroke="#475569" stroke-dasharray="4,4" stroke-width="1"/>',
        f'<text x="{chart_x0 - 8}" y="{zero_y + 4:.1f}" text-anchor="end" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="11">0.0u</text>',
        f'<text x="{chart_x0 - 8}" y="{chart_y0 + 10}" text-anchor="end" fill="#64748b" font-family="ui-monospace, monospace" font-size="10">{y_max:+.1f}u</text>',
        f'<text x="{chart_x0 - 8}" y="{chart_y0 + chart_h}" text-anchor="end" fill="#64748b" font-family="ui-monospace, monospace" font-size="10">{y_min:+.1f}u</text>',
    ]

    if len(cum_points) >= 2:
        svg_parts.append(f'<polyline fill="none" stroke="{line_color}" stroke-width="2.5" points="{poly_pts}"/>')
        svg_parts.extend(dots_svg)
    else:
        svg_parts.append(
            f'<text x="{chart_x0 + chart_w / 2:.1f}" y="{chart_y0 + chart_h / 2:.1f}" text-anchor="middle" fill="#64748b" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14">等待首場紙上模擬單完場自動核銷後繪製曲線…</text>'
        )

    # Right panel: Pool breakdown
    svg_parts.extend([
        '<rect x="642" y="186" width="250" height="266" rx="10" fill="#0f172a" stroke="#1e293b" stroke-width="1"/>',
        '<text x="660" y="210" fill="#e2e8f0" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="600">低抽水池分項表現</text>',
        # Spread bar
        '<text x="660" y="244" fill="#38bdf8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="600">單場讓分盤 (SPREAD)</text>',
        f'<text x="872" y="244" text-anchor="end" fill="#cbd5e1" font-family="ui-monospace, monospace" font-size="12">{sp_stats["wins"]}-{sp_stats["losses"]}-{sp_stats["pushes"]} ({sp_stats["win_rate_pct"]:.1f}%)</text>',
        '<rect x="660" y="254" width="200" height="12" rx="6" fill="#1e293b"/>',
        f'<rect x="660" y="254" width="{_bar_width(sp_stats["win_rate_pct"]):.1f}" height="12" rx="6" fill="#38bdf8"/>',
        '<line x1="766.4" y1="250" x2="766.4" y2="270" stroke="#f59e0b" stroke-width="1.5"/>',
        f'<text x="660" y="284" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="11">馬會 1.88: {sp_stats["net_u_hkjc"]:+.2f}u (ROI {sp_stats["roi_hkjc_pct"]:+.1f}%)</text>',
        # Total bar
        '<text x="660" y="324" fill="#a855f7" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="600">單場大小分 (TOTAL)</text>',
        f'<text x="872" y="324" text-anchor="end" fill="#cbd5e1" font-family="ui-monospace, monospace" font-size="12">{tot_stats["wins"]}-{tot_stats["losses"]}-{tot_stats["pushes"]} ({tot_stats["win_rate_pct"]:.1f}%)</text>',
        '<rect x="660" y="334" width="200" height="12" rx="6" fill="#1e293b"/>',
        f'<rect x="660" y="334" width="{_bar_width(tot_stats["win_rate_pct"]):.1f}" height="12" rx="6" fill="#a855f7"/>',
        '<line x1="766.4" y1="330" x2="766.4" y2="350" stroke="#f59e0b" stroke-width="1.5"/>',
        f'<text x="660" y="364" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="11">馬會 1.88: {tot_stats["net_u_hkjc"]:+.2f}u (ROI {tot_stats["roi_hkjc_pct"]:+.1f}%)</text>',
        # Legend for break-even line
        '<line x1="660" y1="398" x2="678" y2="398" stroke="#f59e0b" stroke-width="2"/>',
        '<text x="686" y="402" fill="#fbbf24" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">黃線 = 馬會 1.88 盈虧平衡 (53.2%)</text>',
        f'<text x="660" y="432" fill="#64748b" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">時區：{html.escape(BRISBANE_TZ_LABEL)}</text>',
        '</svg>',
    ])

    svg_text = "\n".join(svg_parts) + "\n"
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg_text, encoding="utf-8")
    return svg_text


def render_results_markdown(
    rows: list[dict[str, Any]],
    now_utc: datetime,
    md_path: Path,
    svg_filename: str = "results_chart.svg",
) -> str:
    """生成公開透明之 `docs/results.md`（內嵌 SVG 圖表與逐場紙上模擬核銷紀錄）."""
    stats = compute_paper_stats(rows)
    now_str = format_brisbane(now_utc, "%Y-%m-%d %H:%M AEST")

    avg_clv_str = f"{stats['avg_clv_pct']:+.2f}%" if stats["avg_clv_pct"] is not None else "待收盤核銷"

    lines: list[str] = [
        f"# {format_protected_header('Argon NBA v1.5 — Phase 2 紙上模擬戰績與 CLV 帳本')}",
        "",
        f"> **更新時間**：`{now_str}`（`{BRISBANE_TZ_LABEL}`） ｜ **硬閘口**：`PHASE2_LIVE_UNLOCKED = False`（純紙上觀察，勿落真錢）",
        "",
        f"![Argon NBA Paper Results Chart](./{svg_filename})",
        "",
        "## 一、紙上累計總覽（100% 誠實公開，絕不刪單）",
        "",
        "| 統計項目 | 數值 |",
        "| :--- | :---: |",
        f"| 累計記錄注數（已核銷 / 待完場） | `{stats['total_logged']}`（`{stats['settled_count']}` 已核銷 / `{stats['pending_count']}` 待完場） |",
        f"| 已核銷戰績（勝-負-走 / 勝率） | **`{stats['wins']}-{stats['losses']}-{stats['pushes']}`**（`{stats['win_rate_pct']:.1f}%`，馬會 1.88 盈虧線 `53.2%`） |",
        f"| 模擬馬會 1.88 平注淨盈虧 / ROI | **`{stats['net_u_hkjc']:+.2f} u`** / **`{stats['roi_hkjc_pct']:+.2f}%`** |",
        f"| 美盤 -110 (1.909) 平注淨盈虧 / ROI | `{stats['net_u_us']:+.2f} u` / `{stats['roi_us_pct']:+.2f}%` |",
        f"| 平均收盤價值 CLV% | `{avg_clv_str}` |",
        f"| 平均尖端 vs 零售線位滯後 | `{stats['avg_lag_pts']:+.3f} 分` |",
        "",
        "## 二、逐場紙上模擬明細（最新在最頂）",
        "",
        "| 開賽時間 (Brisbane AEST) | 階段 | 對陣 | 池別與方向 | 鎖定盤線 (尖端線 / 滯後) | 預測 EV (1.88) | 實戰比分 | 核銷結果 | 模擬 1.88 損益 | CLV% |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    if not rows:
        lines.append("| — | — | 尚無紙上模擬注項（系統剛啟動 Phase 2 巡邏） | — | — | — | — | — | — | — |")
    else:
        for r in reversed(rows[-80:]):
            score_str = (
                f"{r.get('final_away_score')}-{r.get('final_home_score')}"
                if r.get("status") == "SETTLED"
                else "待完場"
            )
            res_str = str(r.get("result") or "PENDING")
            pnl_str = f"{float(r['pnl_hkjc_u']):+.2f}u" if r.get("status") == "SETTLED" else "—"
            clv_str = f"{float(r['clv_pct']):+.2f}%" if r.get("clv_pct") is not None else "—"
            lines.append(
                f"| `{r.get('tipoff_brisbane', '')}` | `{r.get('stage', '')}` | {r.get('matchup', '')} | "
                f"**{r.get('pool')} {r.get('side')}** | `{r.get('taken_line')}` (`{r.get('sharp_line')}` / `{float(r.get('line_lag_pts', 0.0)):+.1f}分`) | "
                f"`{float(r.get('ev_hkjc_pct', 0.0)):+.2f}%` | {score_str} | **{res_str}** | `{pnl_str}` | `{clv_str}` |"
            )

    lines.append("")
    md = "\n".join(lines) + "\n"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md, encoding="utf-8")
    return md
