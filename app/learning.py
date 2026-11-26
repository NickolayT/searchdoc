"""Обращения в службу качества и пополнение базы знаний ответами экспертов («дообучение»).

Дообучение здесь — это пополнение проверенной базы знаний (а не переобучение весов), как и просил заказчик:
  вопрос без ответа в регламенте -> письмо в службу качества -> эксперт отвечает -> бот разбирает ответ,
  сохраняет его как подтверждённое разъяснение (с привязкой к версиям регламентов) -> следующие сотрудники
  получают этот ответ сразу, со ссылкой на источник. Если регламент изменился — разъяснение уходит на переподтверждение.
"""
from __future__ import annotations

import json
import time
from datetime import datetime

from . import config, llm, mailer, store
from .index import get_index

EXTRACT_SYSTEM = """Из письма службы качества нужно извлечь итоговый ответ на вопрос сотрудника, чтобы сохранить его в базе знаний.
Верни JSON: {"final": true|false, "answer": "...", "unit": "..."}.
final=false, если в письме нет ответа по существу (уточняют детали, переадресуют, просят подождать).
answer — ответ по существу, 1–5 предложений, самостоятельный (без приветствий, подписи, обращений), максимально близко к тексту письма; НЕ добавляй фактов, которых нет в письме.
unit — подразделение (ДБРЦТ, Дирекция ИБ или Техническая дирекция), к которому относится ответ, если оно явно названо в письме или в вопросе; иначе пустая строка."""


def estimate_cost(llm_seconds: float) -> float:
    """Стоимость вычислений на один запрос: электроэнергия + амортизация сервера (по времени работы модели)."""
    energy = config.SERVER_POWER_W / 1000.0 * config.ELECTRICITY_RUB_KWH / 3600.0
    amort = (config.SERVER_PRICE_RUB / config.SERVER_LIFETIME_MONTHS) / (config.SERVER_DUTY_HOURS_MONTH * 3600.0)
    return llm_seconds * (energy + amort)


def _now_str(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or time.time()).strftime("%d.%m.%Y")


# ---------------------------------------------------------------- обращения
def _similar_open_ticket(standalone: str) -> dict | None:
    open_t = store.query("SELECT id, standalone FROM tickets WHERE status='open' ORDER BY id DESC LIMIT 30")
    if not open_t:
        return None
    try:
        vecs = llm.embed([standalone] + [t["standalone"] for t in open_t])
        sims = vecs[1:] @ vecs[0]
        i = int(sims.argmax())
        if sims[i] >= 0.88:
            return open_t[i]
    except Exception:
        pass
    return None


def create_ticket(sid: str, user: dict, question: str, standalone: str, reason: str, units: list[str],
                  context: str, evidence_cites: list[str] | None = None) -> dict:
    dup = _similar_open_ticket(standalone)
    if dup:
        store.execute("INSERT INTO ticket_watchers(ticket_id,user,session_id,ts) VALUES(?,?,?,?)",
                      (dup["id"], user["login"], sid, time.time()))
        t = store.one("SELECT * FROM tickets WHERE id=?", (dup["id"],))
        body = (f"Тот же вопрос задал ещё один сотрудник: {user['name']} <{user['email']}>.\n"
                f"Его формулировка: {question}\nПросим ответить на исходное письмо, добавив его в копию.")
        mailer.send(config.BOT_EMAIL, [config.QUALITY_EMAIL], [user["email"]], t["subject"], body, t["id"])
        return {"id": t["id"], "subject": t["subject"], "duplicate": True}

    tid = store.execute(
        "INSERT INTO tickets(ts,session_id,user,user_email,question,standalone,reason,context,units,status) VALUES(?,?,?,?,?,?,?,?,?,'open')",
        (time.time(), sid, user["login"], user["email"], question, standalone, reason, context, ",".join(units)))
    subject = f"[QB-{tid}] Вопрос по регламентам: {standalone[:90]}"
    store.execute("UPDATE tickets SET subject=? WHERE id=?", (subject, tid))
    store.execute("INSERT INTO ticket_watchers(ticket_id,user,session_id,ts) VALUES(?,?,?,?)",
                  (tid, user["login"], sid, time.time()))
    body = [
        "Здравствуйте!",
        "",
        f"Сотрудник {user['name']} <{user['email']}> задал вопрос корпоративному помощнику по регламентам. "
        "Однозначного ответа в регламентах бот не нашёл и не стал его придумывать.",
        "",
        "ВОПРОС:",
        question,
    ]
    if standalone.strip() and standalone.strip().lower() != question.strip().lower():
        body += ["", f"Уточнённая формулировка: {standalone}"]
    body += ["", f"Причина обращения: {reason}"]
    if units:
        body.append(f"Подразделения: {', '.join(units)}")
    if evidence_cites:
        body += ["", "Что проверил бот (ближайшие пункты регламентов):"] + [f" - {c}" for c in evidence_cites]
    if context:
        body += ["", "Контекст диалога:", context]
    body += ["", "Просим ответить на это письмо (сотрудник в копии). Ответ будет сохранён в базе знаний помощника "
                 "и использован для ответов другим сотрудникам.", "", "— Корпоративный помощник по регламентам"]
    res = mailer.send(config.BOT_EMAIL, [config.QUALITY_EMAIL], [user["email"]], subject, "\n".join(body), tid)
    note = ""
    if res["delivered"] != "smtp":
        note = "Демо-режим: письмо сохранено в папке data/outbox и в «Почте службы качества»"
    return {"id": tid, "subject": subject, "duplicate": False, "delivered": res["delivered"], "delivered_note": note}


# ---------------------------------------------------------------- ответ эксперта -> база знаний
def process_reply(ticket_id: int, body: str, author: str) -> dict:
    t = store.one("SELECT * FROM tickets WHERE id=?", (ticket_id,))
    if not t:
        return {"ok": False, "error": "обращение не найдено"}
    cleaned = mailer.clean_reply(body)
    answer, final, unit = cleaned, len(cleaned) > 15, ""
    try:
        out, _ = llm.chat([{"role": "system", "content": EXTRACT_SYSTEM},
                           {"role": "user", "content": f"Вопрос сотрудника: {t['standalone']}\n\nПисьмо службы качества:\n{cleaned}"}],
                          json_mode=True, max_tokens=400)
        d = llm.parse_json(out)
        if d:
            final = bool(d.get("final", True))
            answer = (d.get("answer") or cleaned).strip() or cleaned
            unit = (d.get("unit") or "").strip()
    except Exception as e:
        print("[learning] extract error:", e)
    idx = get_index()
    if unit not in idx.units:
        unit = ""
    if not final:
        store.execute("UPDATE tickets SET answer=?, answered_by=?, answered_ts=? WHERE id=?",
                      (cleaned, author, time.time(), ticket_id))
        return {"ok": True, "final": False, "message": "Ответ неокончательный, обращение остаётся открытым"}

    fp = {d["doc_id"]: d["sha256"] for d in idx.doc_summary()}
    emb = None
    try:
        emb = llm.embed([t["standalone"]])[0]
    except Exception:
        pass
    fid = store.execute(
        "INSERT INTO faq(ts,question,answer,unit,ticket_id,author,docs_fp,status,emb) VALUES(?,?,?,?,?,?,?,'active',?)",
        (time.time(), t["standalone"], answer, unit, ticket_id, author, json.dumps(fp), store.pack_emb(emb)))
    store.execute("UPDATE tickets SET status='answered', answer=?, answered_by=?, answered_ts=?, faq_id=? WHERE id=?",
                  (answer, author, time.time(), fid, ticket_id))
    for w in store.query("SELECT DISTINCT user, session_id FROM ticket_watchers WHERE ticket_id=?", (ticket_id,)):
        store.execute("INSERT INTO notifications(ts,user,session_id,text,ticket_id) VALUES(?,?,?,?,?)",
                      (time.time(), w["user"], w["session_id"],
                       f"Служба качества ответила на ваш вопрос «{t['standalone'][:120]}»:\n{answer}", ticket_id))
    reload_faq()
    return {"ok": True, "final": True, "faq_id": fid, "answer": answer, "unit": unit}


# ---------------------------------------------------------------- база разъяснений в индексе
def reload_faq() -> int:
    idx = get_index()
    rows = store.faq_all(active_only=False)
    items = []
    for r in rows:
        if r["status"] != "active":
            continue
        items.append({"id": r["id"], "question": r["question"], "answer": r["answer"], "unit": r["unit"],
                      "emb": r["emb"], "cite": f"Разъяснение службы качества от {_now_str(r['ts'])}",
                      "meta": {"status": "active", "date": _now_str(r["ts"]), "ticket": r["ticket_id"]}})
    idx.set_faq(items)
    return len(items)


def check_staleness() -> int:
    """Если регламент изменился после появления разъяснения — отправляем разъяснение на переподтверждение."""
    idx = get_index()
    cur = {d["doc_id"]: (d["sha256"], d["unit"]) for d in idx.doc_summary()}
    n = 0
    for r in store.faq_all():
        if r["status"] != "active":
            continue
        for doc_id, (sha, unit) in cur.items():
            old = r["docs_fp"].get(doc_id)
            if old and old != sha and (not r["unit"] or r["unit"] == unit):
                store.execute("UPDATE faq SET status='needs_review', note=? WHERE id=?",
                              (f"изменился регламент «{doc_id}» ({time.strftime('%d.%m.%Y')})", r["id"]))
                n += 1
                break
    if n:
        reload_faq()
    return n


def faq_used(chunk_id: str) -> None:
    if chunk_id.startswith("faq:"):
        store.execute("UPDATE faq SET uses=uses+1 WHERE id=?", (int(chunk_id.split(":")[1]),))


def propose_regulation_update(faq_id: int) -> dict:
    r = store.one("SELECT * FROM faq WHERE id=?", (faq_id,))
    if not r:
        return {"ok": False}
    body = (f"Здравствуйте!\n\nЭтот вопрос задавали сотрудникам повторно (использований разъяснения: {r['uses']}), "
            f"а в регламентах ответа нет.\n\nВопрос: {r['question']}\nТекущее разъяснение: {r['answer']}\n"
            f"Подразделение: {r['unit'] or 'не указано'}\n\n"
            "Предлагаем рассмотреть внесение этого положения в регламент (процедура нормоконтроля).\n\n— Корпоративный помощник по регламентам")
    mailer.send(config.BOT_EMAIL, [config.QUALITY_EMAIL], [], f"Предложение по обновлению регламента: {r['question'][:80]}", body, r["ticket_id"])
    store.execute("UPDATE faq SET note=? WHERE id=?", ("предложено обновить регламент " + _now_str(), faq_id))
    return {"ok": True}
