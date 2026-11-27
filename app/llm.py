"""Клиент LLM: локальная Ollama или внешние модели Cursor.

Эмбеддинги всегда считаются локально (bge-m3): тексты регламентов в облако
эмбеддингов не уходят. Внешний режим включается переключателем и затрагивает
только генерацию (разбор вопроса, проверка фрагментов, ответ).
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.request
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from . import config


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    calls: int = 0

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.seconds += other.seconds
        self.calls += other.calls


_lock = threading.Lock()  # CPU-инференс последовательный: одна генерация за раз


def _fix_windows_bridge_select() -> None:
    """На Windows select() не ждёт канал stderr моста Cursor и падает с WinError 10038."""
    if os.name != "nt":
        return
    import selectors

    original = selectors.SelectSelector.select

    def select(self, timeout=None):  # type: ignore[no-untyped-def]
        try:
            return original(self, timeout)
        except OSError as e:
            if getattr(e, "winerror", None) != 10038:
                raise
            time.sleep(0.05 if timeout is None else min(0.05, max(0.0, timeout)))
            return [], [], []

    selectors.SelectSelector.select = select  # type: ignore[method-assign]


_fix_windows_bridge_select()


def _no_think(payload: dict) -> dict:
    """Для «думающих» моделей (Qwen3, DeepSeek-R1) отключаем рассуждения: нужен быстрый и строгий ответ."""
    model = str(payload.get("model", ""))
    if model.startswith(("qwen3", "deepseek-r1")):
        payload["think"] = False
    if model.startswith("qwen3"):  # мягкий переключатель Qwen3 в тексте промпта
        msgs = [dict(m) for m in payload["messages"]]
        for m in reversed(msgs):
            if m["role"] == "user":
                m["content"] = m["content"] + "\n/no_think"
                break
        payload["messages"] = msgs
    return payload


def _post(path: str, payload: dict, stream: bool = False):
    req = urllib.request.Request(
        config.OLLAMA_URL + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        return urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT)
    except urllib.error.URLError as e:  # pragma: no cover
        raise LLMError(f"Ollama недоступна ({config.OLLAMA_URL}): {e}") from e


def active_name() -> str:
    mode = config.llm_mode()
    if mode["provider"] == "cursor":
        return "Cursor/" + mode["cursor_model"]
    if mode["provider"] == "openai":
        return "Open API/" + mode["openai_model"]
    return config.LLM_MODEL


def _provider() -> str:
    return config.llm_mode()["provider"]


def _cursor_prompt(messages: list[dict], *, json_mode: bool) -> str:
    parts = []
    for m in messages:
        if m.get("role") == "system":
            parts.append("ИНСТРУКЦИЯ:\n" + m.get("content", ""))
        else:
            parts.append(m.get("content", ""))
    tail = ("Ответь сразу текстом, без инструментов, без файлов и без пояснений вне заданного формата. "
            "Рабочая папка пустая и к вопросу не относится.")
    if json_mode:
        tail += " Верни только один JSON-объект, без markdown."
    parts.append(tail)
    return "\n\n".join(parts)


def _cursor_options():
    from cursor_sdk import AgentOptions, LocalAgentOptions

    key = config.CURSOR_API_KEY.strip()
    if not key:
        raise LLMError(
            "Внешние модели выключены: задайте CURSOR_API_KEY в .env "
            "(Cursor Dashboard → Integrations) и перезапустите сервер. "
            "Поиск по регламентам остаётся локальным."
        )
    cwd = Path(tempfile.gettempdir()) / "regbot_cursor"
    cwd.mkdir(parents=True, exist_ok=True)
    return AgentOptions(
        api_key=key,
        model=config.llm_mode()["cursor_model"],
        tools=[],
        local=LocalAgentOptions(cwd=str(cwd)),
    )


def _usage_from(result, started: float) -> Usage:
    usage = getattr(result, "usage", None)
    prompt = int(getattr(usage, "input_tokens", 0) or 0) if usage else 0
    completion = int(getattr(usage, "output_tokens", 0) or 0) if usage else 0
    return Usage(prompt, completion, time.time() - started, 1)


def _cursor_chat(messages: list[dict], *, json_mode: bool) -> tuple[str, Usage]:
    from cursor_sdk import Agent, CursorAgentError

    prompt = _cursor_prompt(messages, json_mode=json_mode)
    t0 = time.time()
    try:
        with _lock:
            result = Agent.prompt(prompt, _cursor_options())
    except CursorAgentError as e:
        raise LLMError(f"Cursor: {e}") from e
    except LLMError:
        raise
    except Exception as e:
        raise LLMError(f"Cursor недоступен: {e}") from e
    if getattr(result, "status", "") != "finished":
        raise LLMError(f"Модель Cursor не ответила ({getattr(result, 'status', '?')})")
    return (result.result or "").strip(), _usage_from(result, t0)


def _cursor_stream(messages: list[dict], usage: Usage | None) -> Iterator[str]:
    from cursor_sdk import Agent, CursorAgentError

    prompt = _cursor_prompt(messages, json_mode=False)
    t0 = time.time()
    sent = False
    try:
        with _lock:
            with Agent.create(_cursor_options()) as agent:
                run = agent.send(prompt)
                if hasattr(run, "iter_text"):
                    for chunk in run.iter_text():
                        if chunk:
                            sent = True
                            yield chunk
                result = run.wait()
    except CursorAgentError as e:
        raise LLMError(f"Cursor: {e}") from e
    except LLMError:
        raise
    except Exception as e:
        raise LLMError(f"Cursor недоступен: {e}") from e
    if getattr(result, "status", "") != "finished":
        raise LLMError(f"Модель Cursor не ответила ({getattr(result, 'status', '?')})")
    if not sent and result.result:
        yield result.result
    if usage is not None:
        usage.add(_usage_from(result, t0))


_models_cache: dict = {"ts": 0.0, "models": [], "error": ""}


def cursor_models() -> tuple[list[dict], str]:
    """Каталог моделей аккаунта Cursor. Пустой ключ или ошибка не роняют сервер."""
    if not config.CURSOR_API_KEY.strip():
        return [], "нет CURSOR_API_KEY"
    now = time.time()
    if now - _models_cache["ts"] < 600 and (_models_cache["models"] or _models_cache["error"]):
        return list(_models_cache["models"]), _models_cache["error"]
    models: list[dict] = []
    error = ""
    try:
        from cursor_sdk import Cursor

        listed = Cursor.models.list(api_key=config.CURSOR_API_KEY.strip())
        for m in listed:
            mid = getattr(m, "id", None) or (m.get("id") if isinstance(m, dict) else None)
            if not mid:
                continue
            name = getattr(m, "display_name", None) or getattr(m, "name", None) or mid
            models.append({"id": str(mid), "name": str(name)})
    except Exception as e:
        error = str(e)
    _models_cache.update(ts=now, models=models, error=error)
    return models, error


def _openai_request(payload: dict, stream: bool = False):
    key = config.OPENAI_API_KEY.strip()
    if not key:
        raise LLMError("Для Open API задайте OPENAI_API_KEY в .env и перезапустите сервер.")
    req = urllib.request.Request(
        config.OPENAI_BASE_URL + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        return urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:300]
        raise LLMError(f"Open API ответил {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"Open API недоступен ({config.OPENAI_BASE_URL}): {e}") from e


def _openai_payload(messages: list[dict], *, max_tokens: int, temperature: float, json_mode: bool, stream: bool,
                  disable_thinking: bool = False) -> dict:
    payload = {
        "model": config.llm_mode()["openai_model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if disable_thinking:
        payload["thinking"] = {"enable": False}
    return payload


def _strip_thinking(text: str) -> str:
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _openai_chat(messages: list[dict], *, json_mode: bool, max_tokens: int, temperature: float,
               disable_thinking: bool = False) -> tuple[str, Usage]:
    t0 = time.time()
    with _lock:
        with _openai_request(_openai_payload(messages, max_tokens=max_tokens, temperature=temperature,
                                         json_mode=json_mode, stream=False,
                                         disable_thinking=disable_thinking)) as r:
            data = json.loads(r.read().decode("utf-8"))
    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    if disable_thinking:
        text = _strip_thinking(text)
    usage = data.get("usage") or {}
    return text, Usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), time.time() - t0, 1)


def _openai_stream(messages: list[dict], usage: Usage | None, *, max_tokens: int, temperature: float) -> Iterator[str]:
    t0 = time.time()
    prompt_tokens = completion_tokens = 0
    with _lock:
        with _openai_request(_openai_payload(messages, max_tokens=max_tokens, temperature=temperature,
                                         json_mode=False, stream=True), stream=True) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                if delta:
                    yield delta
                u = chunk.get("usage") or {}
                prompt_tokens = int(u.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(u.get("completion_tokens") or completion_tokens)
    if usage is not None:
        usage.add(Usage(prompt_tokens, completion_tokens, time.time() - t0, 1))


def openai_models() -> tuple[list[dict], str]:
    key = config.OPENAI_API_KEY.strip()
    if not key:
        return [], "нет ключа Open API"
    req = urllib.request.Request(
        config.OPENAI_BASE_URL + "/models",
        headers={"Authorization": "Bearer " + key},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        return [{"id": config.llm_mode()["openai_model"], "name": config.llm_mode()["openai_model"]}], str(e)
    models = []
    for m in data.get("data") or data.get("models") or []:
        mid = m.get("id") if isinstance(m, dict) else None
        if mid:
            models.append({"id": mid, "name": mid})
    if not models:
        models = [{"id": config.OPENAI_MODEL, "name": config.OPENAI_MODEL}]
    return models, ""


def chat(messages: list[dict], *, json_mode: bool = False, max_tokens: int = 512,
         temperature: float = 0.0, model: str | None = None,
         disable_thinking: bool = False) -> tuple[str, Usage]:
    if _provider() == "cursor":
        return _cursor_chat(messages, json_mode=json_mode)
    if _provider() == "openai":
        return _openai_chat(messages, json_mode=json_mode, max_tokens=max_tokens, temperature=temperature,
                            disable_thinking=disable_thinking)
    payload = {
        "model": model or config.LLM_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": config.LLM_KEEP_ALIVE,
        "options": {"temperature": temperature, "num_predict": max_tokens,
                    "num_ctx": config.LLM_NUM_CTX, "seed": 7},
    }
    if json_mode:
        payload["format"] = "json"
    _no_think(payload)
    t0 = time.time()
    with _lock:
        with _post("/api/chat", payload) as r:
            data = json.loads(r.read().decode("utf-8"))
    u = Usage(data.get("prompt_eval_count", 0), data.get("eval_count", 0), time.time() - t0, 1)
    return data.get("message", {}).get("content", ""), u


def chat_stream(messages: list[dict], *, max_tokens: int = 700, temperature: float = 0.0,
                usage: Usage | None = None, model: str | None = None) -> Iterator[str]:
    if _provider() == "cursor":
        yield from _cursor_stream(messages, usage)
        return
    if _provider() == "openai":
        yield from _openai_stream(messages, usage, max_tokens=max_tokens, temperature=temperature)
        return
    payload = {
        "model": model or config.LLM_MODEL,
        "messages": messages,
        "stream": True,
        "keep_alive": config.LLM_KEEP_ALIVE,
        "options": {"temperature": temperature, "num_predict": max_tokens,
                    "num_ctx": config.LLM_NUM_CTX, "seed": 7},
    }
    _no_think(payload)
    t0 = time.time()
    with _lock:
        with _post("/api/chat", payload) as r:
            for line in r:
                if not line.strip():
                    continue
                d = json.loads(line.decode("utf-8"))
                if d.get("message", {}).get("content"):
                    yield d["message"]["content"]
                if d.get("done"):
                    if usage is not None:
                        usage.prompt_tokens += d.get("prompt_eval_count", 0)
                        usage.completion_tokens += d.get("eval_count", 0)
                        usage.seconds += time.time() - t0
                        usage.calls += 1
                    break


def embed(texts: list[str]) -> np.ndarray:
    """Эмбеддинги (локальная модель bge-m3), нормализованные."""
    out: list[list[float]] = []
    B = 16
    for i in range(0, len(texts), B):
        batch = texts[i:i + B]
        with _post("/api/embed", {"model": config.EMBED_MODEL, "input": batch,
                                  "keep_alive": config.LLM_KEEP_ALIVE}) as r:
            data = json.loads(r.read().decode("utf-8"))
        out.extend(data["embeddings"])
    arr = np.asarray(out, dtype=np.float32)
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    n[n == 0] = 1
    return arr / n


def is_up() -> dict:
    try:
        with urllib.request.urlopen(config.OLLAMA_URL + "/api/tags", timeout=3) as r:
            tags = json.loads(r.read().decode("utf-8"))
        names = [m["name"] for m in tags.get("models", [])]
        return {"up": True, "models": names,
                "llm_ok": any(n.startswith(config.LLM_MODEL.split(":")[0]) for n in names),
                "embed_ok": any(n.startswith(config.EMBED_MODEL) for n in names)}
    except Exception as e:
        return {"up": False, "error": str(e), "models": []}


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except Exception:
        s, e = text.find("{"), text.rfind("}")
        if s >= 0 and e > s:
            try:
                return json.loads(text[s:e + 1])
            except Exception:
                pass
    return {}
