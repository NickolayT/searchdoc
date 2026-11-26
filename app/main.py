"""HTTP-сервер: чат (SSE), кабинет службы качества, аналитика."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

from fastapi import Cookie, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import agent, analytics, config, learning, llm, mailer, store
from .index import get_index

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="RegBot — поиск ответов по корпоративным регламентам")


# ---------------------------------------------------------------- пользователи (имитация корпоративной авторизации)
def _users() -> dict:
    f = config.DATA_DIR / "users.json"
    return {u["login"]: u for u in json.loads(f.read_text(encoding="utf-8"))}


def _secret() -> bytes:
    f = config.DATA_DIR / ".secret"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().encode()


def _sign(login: str) -> str:
    return login + "." + hmac.new(_secret(), login.encode(), hashlib.sha256).hexdigest()[:24]


def current_user(rb: str | None = Cookie(default=None)) -> dict:
    if not rb or "." not in rb:
        raise HTTPException(401, "Требуется вход")
    login, sig = rb.rsplit(".", 1)
    if not hmac.compare_digest(_sign(login), rb):
        raise HTTPException(401, "Неверная подпись")
    u = _users().get(login)
    if not u:
        raise HTTPException(401, "Пользователь не найден")
    return u


def quality_user(u: dict = Depends(current_user)) -> dict:
    if u["role"] != "quality":
        raise HTTPException(403, "Доступно только службе качества")
    return u


def public(u: dict) -> dict:
    return {k: u[k] for k in ("login", "name", "email", "role", "position") if k in u}


class LoginIn(BaseModel):
    login: str
    password: str = ""


@app.get("/api/users")
def list_users():
    """Список демо-пользователей для экрана входа."""
    return [{"login": u["login"], "name": u["name"], "role": u["role"], "position": u.get("position", "")}
            for u in _users().values()]


@app.post("/api/login")
def login(body: LoginIn, response: Response):
    u = _users().get(body.login)
    if not u or u.get("password", "") != body.password:
        raise HTTPException(401, "Неверный логин или пароль")
    response.set_cookie("rb", _sign(u["login"]), httponly=True, samesite="lax", max_age=86400 * 7)
    return public(u)


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie("rb")
    return {"ok": True}


@app.get("/api/me")
def me(u: dict = Depends(current_user)):
    return public(u)


# ---------------------------------------------------------------- чат
class ChatIn(BaseModel):
    session_id: str
    text: str


@app.post("/api/chat")
def chat(body: ChatIn, u: dict = Depends(current_user)):
    text = body.text.strip()
    if not text:
        raise HTTPException(400, "Пустое сообщение")
    sid = f"{u['login']}:{body.session_id}"

    def gen():
        try:
            for ev in agent.run(sid, u, text[:2000]):
                yield "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
        except Exception as e:  # pragma: no cover
            yield "data: " + json.dumps({"type": "error", "text": str(e)}, ensure_ascii=False) + "\n\n"
        yield "data: " + json.dumps({"type": "end"}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/history")
def history(session_id: str, u: dict = Depends(current_user)):
    return store.history(f"{u['login']}:{session_id}", 60)


@app.get("/api/notifications")
def notifications(u: dict = Depends(current_user)):
    rows = store.query("SELECT * FROM notifications WHERE user=? AND read=0 ORDER BY id", (u["login"],))
    if rows:
        store.execute("UPDATE notifications SET read=1 WHERE user=? AND read=0", (u["login"],))
    return rows


class FeedbackIn(BaseModel):
    query_id: int
    value: int  # 1 / -1


@app.post("/api/feedback")
def feedback(body: FeedbackIn, u: dict = Depends(current_user)):
    store.execute("UPDATE queries SET feedback=? WHERE id=? AND user=?", (1 if body.value > 0 else -1, body.query_id, u["login"]))
    return {"ok": True}


class EscalateIn(BaseModel):
    session_id: str
    query_id: int | None = None


@app.post("/api/escalate")
def escalate(body: EscalateIn, u: dict = Depends(current_user)):
    return agent.user_escalate(f"{u['login']}:{body.session_id}", u, body.query_id)


@app.get("/api/chunk")
def chunk(id: str, u: dict = Depends(current_user)):
    c = get_index().get(id)
    if not c or not (set(c.access) & {u["role"]}):
        raise HTTPException(404, "Фрагмент не найден")
    return c.to_dict()


@app.get("/api/docs")
def docs(u: dict = Depends(current_user)):
    idx = get_index()
    return {"docs": [d for d in idx.doc_summary()], "units": idx.meta["units"]}


@app.get("/api/health")
def health():
    idx = get_index()
    mode = config.llm_mode()
    return {"ok": True, "llm": llm.is_up(), "model": llm.active_name(), "provider": mode["provider"],
            "embed_model": config.EMBED_MODEL,
            "chunks": len(idx.chunks), "dense": idx.dense_ok, "docs": len(idx.doc_summary()),
            "faq": len([c for c in idx.chunks if c.kind == "faq"])}


class LlmIn(BaseModel):
    provider: str
    model: str | None = None


@app.get("/api/llm")
def llm_settings(u: dict = Depends(current_user)):
    mode = config.llm_mode()
    models, err = ([], "")
    external_model = mode["cursor_model"]
    if mode["provider"] == "cursor":
        models, err = llm.cursor_models()
        external_model = mode["cursor_model"]
    elif mode["provider"] == "openai":
        models, err = llm.openai_models()
        external_model = mode["openai_model"]
    if external_model and not any(m["id"] == external_model for m in models):
        models = [{"id": external_model, "name": external_model}] + models
    return {
        "provider": mode["provider"],
        "local_model": config.LLM_MODEL,
        "cursor_model": mode["cursor_model"],
        "openai_model": mode["openai_model"],
        "external_model": external_model,
        "cursor_models": models,
        "cursor_key": bool(config.CURSOR_API_KEY.strip()),
        "openai_key": bool(config.OPENAI_API_KEY.strip()),
        "cursor_error": err,
        "note": ("Внешний режим отправляет фрагменты регламента наружу. "
                 "Эмбеддинги и поиск остаются локальными. Для сдачи жюри нужен локальный режим."),
    }


@app.post("/api/llm")
def llm_settings_set(body: LlmIn, u: dict = Depends(current_user)):
    try:
        mode = config.set_llm_mode(body.provider, body.model)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if body.provider == "cursor":
        llm._models_cache["ts"] = 0.0
    return {"ok": True, **mode}


# ---------------------------------------------------------------- кабинет службы качества
@app.get("/api/quality/tickets")
def tickets(u: dict = Depends(quality_user)):
    rows = store.query("SELECT * FROM tickets ORDER BY id DESC LIMIT 200")
    for r in rows:
        r["watchers"] = [w["user"] for w in store.query("SELECT DISTINCT user FROM ticket_watchers WHERE ticket_id=?", (r["id"],))]
    return rows


@app.get("/api/quality/mails")
def mails(u: dict = Depends(quality_user)):
    return store.query("SELECT * FROM mails ORDER BY id DESC LIMIT 200")


class ReplyIn(BaseModel):
    ticket_id: int
    body: str


@app.post("/api/quality/reply")
def reply(body: ReplyIn, u: dict = Depends(quality_user)):
    """Имитация ответного письма службы качества (в проде ответ приходит по почте и разбирается через IMAP)."""
    t = store.one("SELECT * FROM tickets WHERE id=?", (body.ticket_id,))
    if not t:
        raise HTTPException(404, "Обращение не найдено")
    sender = f"{u['name']} <{u['email']}>"
    mailer.register_inbound(sender, "Re: " + (t["subject"] or ""), body.body, body.ticket_id)
    return learning.process_reply(body.ticket_id, body.body, u["name"])


@app.get("/api/quality/faq")
def faq(u: dict = Depends(quality_user)):
    rows = store.faq_all()
    for r in rows:
        r.pop("emb", None)
        r["date"] = time.strftime("%d.%m.%Y", time.localtime(r["ts"]))
    return rows[::-1]


class FaqEdit(BaseModel):
    id: int
    answer: str | None = None
    status: str | None = None  # active | disabled


@app.post("/api/quality/faq")
def faq_edit(body: FaqEdit, u: dict = Depends(quality_user)):
    if body.answer is not None:
        store.execute("UPDATE faq SET answer=? WHERE id=?", (body.answer, body.id))
    if body.status in ("active", "disabled"):
        if body.status == "active":
            fp = {d["doc_id"]: d["sha256"] for d in get_index().doc_summary()}
            store.execute("UPDATE faq SET status='active', docs_fp=? WHERE id=?", (json.dumps(fp), body.id))
        else:
            store.execute("UPDATE faq SET status=? WHERE id=?", (body.status, body.id))
    learning.reload_faq()
    return {"ok": True}


@app.post("/api/quality/propose")
def propose(body: FaqEdit, u: dict = Depends(quality_user)):
    return learning.propose_regulation_update(body.id)


@app.get("/api/quality/analytics")
def analytics_api(days: int = 30, u: dict = Depends(quality_user)):
    return analytics.summary(days)


@app.post("/api/quality/reindex")
def reindex(u: dict = Depends(quality_user)):
    idx = get_index()
    idx.build()
    n = learning.check_staleness()
    learning.reload_faq()
    return {"ok": True, "chunks": len(idx.chunks), "faq_to_review": n}


# ---------------------------------------------------------------- статика
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
def index_page():
    return FileResponse(STATIC / "index.html")


@app.on_event("startup")
def _startup():
    store.conn()
    idx = get_index()
    learning.check_staleness()
    learning.reload_faq()
    mailer.start_poller(lambda tid, body, author: learning.process_reply(tid, body, author))
    print(f"[startup] документов: {len(idx.doc_summary())}, фрагментов: {len(idx.chunks)}, dense: {idx.dense_ok}")
