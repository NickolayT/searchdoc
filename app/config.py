"""Конфигурация приложения. Всё переопределяется переменными окружения (.env)."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _get(name: str, default: str) -> str:
    return os.environ.get(name, default)


DATA_DIR = Path(_get("DATA_DIR", str(ROOT / "data")))
DOCS_DIR = Path(_get("DOCS_DIR", str(DATA_DIR / "docs")))
STATE_DIR = Path(_get("STATE_DIR", str(DATA_DIR)))  # изменяемое состояние: БД, индекс, исходящие письма
INDEX_DIR = STATE_DIR / "index"
DB_PATH = Path(_get("DB_PATH", str(STATE_DIR / "app.db")))
OUTBOX_DIR = STATE_DIR / "outbox"

# --- Локальная LLM (Ollama, внутренний контур) ---
OLLAMA_URL = _get("OLLAMA_URL", "http://127.0.0.1:11434")
LLM_MODEL = _get("LLM_MODEL", "qwen2.5:7b-instruct")
EMBED_MODEL = _get("EMBED_MODEL", "bge-m3")
LLM_TIMEOUT = float(_get("LLM_TIMEOUT", "600"))
LLM_NUM_CTX = int(_get("LLM_NUM_CTX", "6144"))
LLM_KEEP_ALIVE = _get("LLM_KEEP_ALIVE", "30m")
# Проверка ответа вторым проходом LLM (медленнее, но надёжнее против галлюцинаций)
LLM_JUDGE = _get("LLM_JUDGE", "1") == "1"
LLM_VERIFY = _get("LLM_VERIFY", "1") == "1"

# Внешние модели Cursor (только генерация ответа; эмбеддинги всегда локальные).
# Ключ: Cursor Dashboard → Integrations. Пустой ключ — переключатель есть, вызов не уйдёт.
CURSOR_API_KEY = _get("CURSOR_API_KEY", "")
CURSOR_MODEL = _get("CURSOR_MODEL", "composer-2.5")

# Open API (OpenAI-совместимый /chat/completions). Эмбеддинги остаются локальными.
OPENAI_API_KEY = _get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = _get("OPENAI_BASE_URL", "https://api.x.ai/v1").rstrip("/")
OPENAI_MODEL = _get("OPENAI_MODEL", "grok-3")

_mode_lock = threading.Lock()
_mode = {
    "provider": _get("LLM_PROVIDER", "local"),
    "cursor_model": CURSOR_MODEL,
    "openai_model": OPENAI_MODEL,
}


def _mode_path() -> Path:
    return STATE_DIR / "llm_mode.json"


def _load_mode() -> None:
    path = _mode_path()
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    if data.get("provider") in ("local", "cursor", "openai"):
        _mode["provider"] = data["provider"]
    if data.get("cursor_model"):
        _mode["cursor_model"] = str(data["cursor_model"])
    if data.get("openai_model"):
        _mode["openai_model"] = str(data["openai_model"])


def llm_mode() -> dict:
    with _mode_lock:
        return dict(_mode)


def set_llm_mode(provider: str, model: str | None = None) -> dict:
    if provider not in ("local", "cursor", "openai"):
        raise ValueError("provider должен быть local, cursor или openai")
    with _mode_lock:
        _mode["provider"] = provider
        if model:
            key = "openai_model" if provider == "openai" else "cursor_model"
            if provider != "local":
                _mode[key] = model.strip()
        snap = dict(_mode)
    path = _mode_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    return snap


_load_mode()

# --- Поведение агента ---
MAX_CLARIFY_TURNS = int(_get("MAX_CLARIFY_TURNS", "3"))  # заказчик: максимум 2-3 уточнения
TOP_K = int(_get("TOP_K", "3"))
# если эмбеддинги недоступны, работает только BM25
USE_DENSE = _get("USE_DENSE", "1") == "1"
# порог «вопрос не про регламенты» по косинусной близости лучшего фрагмента (bge-m3)
OFFTOPIC_DENSE_MAX = float(_get("OFFTOPIC_DENSE_MAX", "0.42"))
FAQ_MIN_SIM = float(_get("FAQ_MIN_SIM", "0.72"))
FAQ_FREQ_THRESHOLD = int(_get("FAQ_FREQ_THRESHOLD", "3"))  # сколько раз спросили -> предложить обновить регламент

# --- Служба качества / почта ---
QUALITY_EMAIL = _get("QUALITY_EMAIL", "quality@company.local")
BOT_EMAIL = _get("BOT_EMAIL", "regbot@company.local")
SMTP_HOST = _get("SMTP_HOST", "")  # пусто -> письма складываются в data/outbox и в «демо-почту»
SMTP_PORT = int(_get("SMTP_PORT", "25"))
SMTP_USER = _get("SMTP_USER", "")
SMTP_PASSWORD = _get("SMTP_PASSWORD", "")
SMTP_TLS = _get("SMTP_TLS", "0") == "1"
IMAP_HOST = _get("IMAP_HOST", "")  # если задан — бот опрашивает ящик и разбирает ответы
IMAP_USER = _get("IMAP_USER", "")
IMAP_PASSWORD = _get("IMAP_PASSWORD", "")
IMAP_POLL_SECONDS = int(_get("IMAP_POLL_SECONDS", "60"))

# --- Стоимость запроса (для расчёта экономики) ---
SERVER_POWER_W = float(_get("SERVER_POWER_W", "120"))  # потребление сервера под нагрузкой
ELECTRICITY_RUB_KWH = float(_get("ELECTRICITY_RUB_KWH", "7.0"))
SERVER_PRICE_RUB = float(_get("SERVER_PRICE_RUB", "250000"))  # стоимость сервера
SERVER_LIFETIME_MONTHS = float(_get("SERVER_LIFETIME_MONTHS", "36"))
SERVER_DUTY_HOURS_MONTH = float(_get("SERVER_DUTY_HOURS_MONTH", "720"))

# --- пороги поиска (подбираются на eval/) ---
UNIT_DELTA = float(_get('UNIT_DELTA', '0.12'))      # насколько близко к лучшему подразделению считаем «тоже применимым»
REL_DENSE_MIN = float(_get('REL_DENSE_MIN', '0.55'))  # ниже — в регламентах нет ничего по теме
FAQ_DIRECT_SIM = float(_get('FAQ_DIRECT_SIM', '0.82'))

