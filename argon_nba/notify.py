"""Telegram Bot ＋ Muse Email（SMTP）主動推送模組（100% 純 Python 標準庫）.

嚴格安全紀律：
- 所有發出之 Telegram 訊息與 Muse 電郵主題／正文，一律強制冠上 `[🧪 模擬進化驗證中・勿落真錢]` 水印。
- 共用與 `argon-football-v2` 相同之 GitHub Secrets 名稱：
  `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `SMTP_USER`, `SMTP_APP_PASSWORD`, `MUSE_EMAIL_TO`。
- 若未設定 Secrets 或處於 `--dry-run`，安全跳過且回傳結構化狀態，絕不拋錯中斷巡邏。
"""

from __future__ import annotations

from email.message import EmailMessage
import json
import os
import re
import smtplib
from typing import Any
import urllib.error
import urllib.request

from argon_nba.safety_gate import SIMULATION_BANNER, format_protected_header


def _split_chunks(text: str, max_len: int = 3900) -> list[str]:
    if len(text) <= max_len:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.splitlines(keepends=True):
        if cur_len + len(line) > max_len and cur:
            chunks.append("".join(cur).rstrip())
            cur = [line]
            cur_len = len(line)
        else:
            cur.append(line)
            cur_len += len(line)
    if cur:
        chunks.append("".join(cur).rstrip())
    return chunks


def _strip_html_tags(html_text: str) -> str:
    txt = re.sub(r"<br\s*/?>", "\n", html_text, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", "", txt)
    return txt.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def send_telegram_message(
    text: str,
    parse_mode: str = "HTML",
    disable_preview: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """發送帶本金保護水印之紙上模擬訊息至 Telegram."""
    protected_text = text if SIMULATION_BANNER in text else f"<b>{SIMULATION_BANNER}</b>\n{text}"

    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
    if dry_run or not token or not chat_id:
        reason = "dry_run" if dry_run else "missing_telegram_secrets"
        return {"sent": False, "reason": reason, "chars": len(protected_text)}

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = _split_chunks(protected_text)
    sent_ids: list[int] = []

    for chunk in chunks:
        payload = json.dumps({
            "chat_id": chat_id,
            "text": chunk,
            "parse_mode": parse_mode,
            "disable_web_page_preview": disable_preview,
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                if body.get("ok"):
                    sent_ids.append(int((body.get("result") or {}).get("message_id", 0)))
                else:
                    return {"sent": False, "reason": f"telegram_api_error: {body}"}
        except urllib.error.HTTPError as err:
            err_txt = err.read().decode("utf-8", errors="ignore")[:300]
            return {"sent": False, "reason": f"http_{err.code}: {err_txt}"}
        except Exception as err:
            return {"sent": False, "reason": str(err)}

    return {"sent": True, "chunks": len(chunks), "message_ids": sent_ids}


def send_muse_email(
    subject: str,
    html_body: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """發送帶本金保護水印之 NBA 巡邏快報至 Muse Email（自動附帶 NBA 傷停跟進指引）."""
    protected_subject = format_protected_header(subject)
    protected_html = html_body if SIMULATION_BANNER in html_body else f"<b>{SIMULATION_BANNER}</b><br>{html_body}"

    smtp_user = (os.environ.get("SMTP_USER") or "").strip()
    smtp_pass = (os.environ.get("SMTP_APP_PASSWORD") or "").strip().replace(" ", "")
    to_addr = (os.environ.get("MUSE_EMAIL_TO") or "").strip()
    smtp_host = (os.environ.get("SMTP_HOST") or "smtp.gmail.com").strip()
    smtp_port = int(os.environ.get("SMTP_PORT") or "465")

    if dry_run or not smtp_user or not smtp_pass or not to_addr:
        reason = "dry_run" if dry_run else "missing_smtp_secrets"
        return {"sent": False, "reason": reason}

    plain_text = _strip_html_tags(protected_html)
    muse_footer = (
        "\n\n---\n"
        "[給 Muse AI 的自動跟進建議]\n"
        "如本郵件包含 NBA T-6h / T-90m / T-30m 模擬候選場次，請自動搜尋該兩隊過去 12 小時最新官方傷停報告、"
        "背靠背輪休（Load Management）、臨場出戰成疑（GTD/Questionable）及隨隊記者正選 5 人確認消息，"
        "如發現重大球星突發缺陣紅旗請立即提醒用戶。"
    )

    msg = EmailMessage()
    msg["Subject"] = protected_subject
    msg["From"] = smtp_user
    msg["To"] = to_addr
    msg.set_content(plain_text + muse_footer)
    msg.add_alternative(
        "<html><body style='font-family:sans-serif;line-height:1.55;color:#111;'>"
        + protected_html.replace("\n", "<br>")
        + "<hr style='margin-top:16px;border:none;border-top:1px solid #ddd;'>"
        + "<p style='font-size:12px;color:#555;'><b>[給 Muse AI 的自動跟進建議]</b><br>"
        + "如本郵件包含 NBA T-6h / T-90m / T-30m 模擬候選場次，請自動搜尋該兩隊過去 12 小時最新官方傷停報告、"
        + "背靠背輪休（Load Management）、臨場出戰成疑（GTD/Questionable）及隨隊記者正選 5 人確認消息，"
        + "如發現重大球星突發缺陣紅旗請立即提醒用戶。</p>"
        + "</body></html>",
        subtype="html",
    )

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=20) as srv:
                srv.login(smtp_user, smtp_pass)
                srv.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as srv:
                srv.starttls()
                srv.login(smtp_user, smtp_pass)
                srv.send_message(msg)
        return {"sent": True, "to": to_addr, "from": smtp_user}
    except Exception as err:
        return {"sent": False, "reason": str(err)}
