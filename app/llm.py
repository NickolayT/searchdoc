"""Клиент LLM: OpenAI API.

Эмбеддинги через OpenAI API (text-embedding-3-small).
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from dataclasses import dataclass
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


def active_name() -> str:
    mode = config.llm_mode()
    return "Open API/" + mode["openai_model"]


def _provider() -> str:
    return config.llm_mode()["provider"]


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
                  disable_thinking: bool = True) -> dict:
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
        # разные шлюзы (LiteLLM / vLLM / MiniMax) понимают разные флаги
        payload["thinking"] = {"enable": False}
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["enable_thinking"] = False
    return payload


def _strip_thinking(text: str) -> str:
    import re
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL)
    return text.strip()


def _openai_chat(messages: list[dict], *, json_mode: bool, max_tokens: int, temperature: float,
               disable_thinking: bool = True) -> tuple[str, Usage]:
    t0 = time.time()
    with _lock:
        with _openai_request(_openai_payload(messages, max_tokens=max_tokens, temperature=temperature,
                                         json_mode=json_mode, stream=False,
                                         disable_thinking=disable_thinking)) as r:
            data = json.loads(r.read().decode("utf-8"))
    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    # MiniMax часто всё равно пишет <think>…</think> — всегда вырезаем
    text = _strip_thinking(text)
    usage = data.get("usage") or {}
    return text, Usage(int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0), time.time() - t0, 1)


def _filter_thinking_stream(chunks: Iterator[str]) -> Iterator[str]:
    """Убирает <think>…</think> из потокового ответа по мере прихода кусков."""
    buf = ""
    in_think = False
    start, end = "<think>", "</think>"
    for piece in chunks:
        buf += piece
        while True:
            if not in_think:
                i = buf.find(start)
                if i < 0:
                    # возможный незакрытый префикс тега в хвосте
                    keep = 0
                    for k in range(1, min(len(start), len(buf)) + 1):
                        if buf.endswith(start[:k]):
                            keep = k
                    emit, buf = buf[: len(buf) - keep], buf[len(buf) - keep:]
                    if emit:
                        yield emit
                    break
                if i:
                    yield buf[:i]
                buf = buf[i + len(start):]
                in_think = True
            else:
                j = buf.find(end)
                if j < 0:
                    # держим хвост, который может быть началом </think>
                    keep = 0
                    for k in range(1, min(len(end), len(buf)) + 1):
                        if buf.endswith(end[:k]):
                            keep = k
                    buf = buf[len(buf) - keep:] if keep else ""
                    break
                buf = buf[j + len(end):]
                in_think = False


def _openai_stream(messages: list[dict], usage: Usage | None, *, max_tokens: int, temperature: float) -> Iterator[str]:
    t0 = time.time()
    prompt_tokens = completion_tokens = 0

    def _raw() -> Iterator[str]:
        nonlocal prompt_tokens, completion_tokens
        with _openai_request(_openai_payload(messages, max_tokens=max_tokens, temperature=temperature,
                                             json_mode=False, stream=True, disable_thinking=True), stream=True) as r:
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

    with _lock:
        yield from _filter_thinking_stream(_raw())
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
         disable_thinking: bool = True) -> tuple[str, Usage]:
    return _openai_chat(messages, json_mode=json_mode, max_tokens=max_tokens, temperature=temperature,
                        disable_thinking=disable_thinking)


def chat_stream(messages: list[dict], *, max_tokens: int = 700, temperature: float = 0.0,
                usage: Usage | None = None, model: str | None = None) -> Iterator[str]:
    yield from _openai_stream(messages, usage, max_tokens=max_tokens, temperature=temperature)
    return


def embed(texts: list[str]) -> np.ndarray:
    """Эмбеддинги через OpenAI API, нормализованные."""
    if not config.OPENAI_API_KEY.strip():
        raise LLMError("Для эмбеддингов задайте OPENAI_API_KEY в .env")
    out: list[list[float]] = []
    B = 16
    for i in range(0, len(texts), B):
        batch = texts[i:i + B]
        payload = {"model": config.OPENAI_EMBED_MODEL, "input": batch}
        req = urllib.request.Request(
            config.OPENAI_BASE_URL + "/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": "Bearer " + config.OPENAI_API_KEY, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT) as r:
            data = json.loads(r.read().decode("utf-8"))
        out.extend(d["embedding"] for d in data["data"])
    arr = np.asarray(out, dtype=np.float32)
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    n[n == 0] = 1
    return arr / n


def is_up() -> dict:
    try:
        req = urllib.request.Request(
            config.OPENAI_BASE_URL + "/models",
            headers={"Authorization": "Bearer " + config.OPENAI_API_KEY},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        models = [m.get("id", "") for m in data.get("data", [])]
        return {
            "up": True,
            "models": models,
            "llm_ok": config.OPENAI_MODEL in models,
            "embed_ok": config.OPENAI_EMBED_MODEL in models,
        }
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
