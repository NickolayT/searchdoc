"""Почта: исходящие письма в службу качества (SMTP либо файловый «ящик»), входящие ответы (IMAP либо ручной ввод в демо)."""
from __future__ import annotations

import email
import email.policy
import imaplib
import re
import smtplib
import threading
import time
from email.message import EmailMessage
from email.utils import formatdate, make_msgid

from . import config, store

SUBJECT_TAG = re.compile(r"\[QB-(\d+)\]")


def send(sender: str, to: list[str], cc: list[str], subject: str, body: str, ticket_id: int | None) -> dict:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = ", ".join(to)
    if cc:
        msg["Cc"] = ", ".join(cc)
    msg["Subject"] = subject
    msg["Date"] = formatdate(localtime=True)
    msg["Message-ID"] = make_msgid(domain="regbot.local")
    msg.set_content(body)

    delivered = "outbox"
    if config.SMTP_HOST:
        try:
            if config.SMTP_TLS:
                s = smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=20)
                s.starttls()
            else:
                s = smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=20)
            if config.SMTP_USER:
                s.login(config.SMTP_USER, config.SMTP_PASSWORD)
            s.send_message(msg, to_addrs=to + cc)
            s.quit()
            delivered = "smtp"
        except Exception as e:
            delivered = f"outbox (smtp error: {e})"
    config.OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
    fname = config.OUTBOX_DIR / f"{int(time.time())}_{ticket_id or 0}.eml"
    fname.write_bytes(bytes(msg))
    mid = store.execute(
        "INSERT INTO mails(ts,direction,sender,recipients,cc,subject,body,ticket_id,delivered) VALUES(?,?,?,?,?,?,?,?,?)",
        (time.time(), "out", sender, ", ".join(to), ", ".join(cc), subject, body, ticket_id, delivered))
    return {"mail_id": mid, "delivered": delivered}


def clean_reply(text: str) -> str:
    """Убирает цитирование и подпись из ответа."""
    out = []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith(">"):
            continue
        if re.match(r"^(-{2,}|_{2,}).*(исходное|original|сообщение)", s, re.I):
            break
        if re.match(r"^(От|From|Sent|Отправлено|Кому|To):\s", s) and out:
            break
        if re.match(r"^(On|\d{1,2}[./]\d{1,2}[./]\d{2,4}).*(wrote|написал)", s, re.I):
            break
        out.append(ln)
    return "\n".join(out).strip()


def register_inbound(sender: str, subject: str, body: str, ticket_id: int | None) -> int:
    if ticket_id is None:
        m = SUBJECT_TAG.search(subject or "")
        ticket_id = int(m.group(1)) if m else None
    return store.execute(
        "INSERT INTO mails(ts,direction,sender,recipients,cc,subject,body,ticket_id,delivered) VALUES(?,?,?,?,?,?,?,?,?)",
        (time.time(), "in", sender, config.BOT_EMAIL, "", subject, body, ticket_id, "imap"))


# ---------- IMAP-опрос (если настроен) ----------
def poll_imap_once(on_reply) -> int:
    if not config.IMAP_HOST:
        return 0
    n = 0
    M = imaplib.IMAP4_SSL(config.IMAP_HOST)
    try:
        M.login(config.IMAP_USER, config.IMAP_PASSWORD)
        M.select("INBOX")
        typ, data = M.search(None, "UNSEEN")
        for num in data[0].split():
            typ, msgdata = M.fetch(num, "(RFC822)")
            msg = email.message_from_bytes(msgdata[0][1], policy=email.policy.default)
            subj = str(msg.get("Subject", ""))
            m = SUBJECT_TAG.search(subj)
            if not m:
                continue
            body_part = msg.get_body(preferencelist=("plain",))
            body = body_part.get_content() if body_part else ""
            sender = str(msg.get("From", ""))
            if sender and config.BOT_EMAIL in sender:
                continue
            tid = int(m.group(1))
            register_inbound(sender, subj, body, tid)
            on_reply(tid, body, sender)
            n += 1
    finally:
        try:
            M.logout()
        except Exception:
            pass
    return n


def start_poller(on_reply) -> None:
    if not config.IMAP_HOST:
        return

    def loop():
        while True:
            try:
                poll_imap_once(on_reply)
            except Exception as e:
                print("[imap] ошибка:", e)
            time.sleep(config.IMAP_POLL_SECONDS)

    threading.Thread(target=loop, daemon=True).start()
