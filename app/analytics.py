"""Аналитика для службы качества: что спрашивают, чего нет в регламентах, какие документы востребованы."""
from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

from . import config, llm, store
from .index import get_index

_emb_cache: dict[str, np.ndarray] = {}


def _embed(texts: list[str]) -> np.ndarray | None:
    try:
        need = [t for t in texts if t not in _emb_cache]
        if need:
            arr = llm.embed(need)
            for t, v in zip(need, arr):
                _emb_cache[t] = v
        return np.vstack([_emb_cache[t] for t in texts])
    except Exception:
        return None


def clusters(rows: list[dict], threshold: float = 0.84) -> list[dict]:
    """Группировка повторяющихся вопросов (жадно, по косинусной близости эмбеддингов)."""
    texts = [r["standalone"] for r in rows]
    if not texts:
        return []
    E = _embed(texts)
    groups: list[dict] = []
    for i, r in enumerate(rows):
        placed = False
        for g in groups:
            if E is not None:
                sim = float(E[i] @ g["centroid"])
            else:
                sim = 1.0 if r["standalone"].lower() == g["title"].lower() else 0.0
            if sim >= threshold:
                g["items"].append(r)
                if E is not None:
                    g["centroid"] = (g["centroid"] * (len(g["items"]) - 1) + E[i]) / len(g["items"])
                    g["centroid"] /= np.linalg.norm(g["centroid"]) or 1
                placed = True
                break
        if not placed:
            groups.append({"title": r["standalone"], "items": [r], "centroid": E[i] if E is not None else None})
    out = []
    for g in groups:
        st = Counter(i["status"] for i in g["items"])
        out.append({"question": g["title"], "count": len(g["items"]), "statuses": dict(st),
                    "users": len({i["user"] for i in g["items"]}),
                    "escalated": st.get("escalated", 0)})
    out.sort(key=lambda x: (-x["count"], -x["escalated"]))
    return out


def summary(days: int = 30) -> dict:
    since = time.time() - days * 86400
    rows = store.query("SELECT * FROM queries WHERE ts>=? ORDER BY id", (since,))
    idx = get_index()
    total = len(rows)
    by_status = Counter(r["status"] for r in rows)
    qrows = [r for r in rows if r["status"] not in ("smalltalk",)]
    lat = [r["latency"] for r in rows if r["status"] in ("answer", "partial", "escalated", "clarify")]
    cost = [r["cost_rub"] for r in rows if r["cost_rub"]]
    fb = Counter(r["feedback"] for r in rows)

    cited = Counter()
    problem = Counter()
    for r in rows:
        ids = json.loads(r["sources"] or "[]")
        for sid in ids:
            (problem if r["status"] == "escalated" else cited)[sid] += 1
    def lab(cid):
        c = idx.get(cid)
        return c.citation if c else cid

    docs_all = {d["doc_id"]: d for d in idx.doc_summary()}
    doc_cnt = Counter()
    for cid, n in cited.items():
        c = idx.get(cid)
        if c and c.kind == "regulation":
            doc_cnt[c.doc_id] += n
    unit_cnt = Counter()
    for r in rows:
        for u in (r["units"] or "").split(","):
            if u:
                unit_cnt[u] += 1

    unanswered = [r for r in qrows if r["status"] == "escalated"]
    rep = [c for c in clusters(qrows) if c["count"] >= 2][:12]
    ua_clusters = clusters(unanswered)[:12]

    faq = store.faq_all()
    tickets = store.query("SELECT status, COUNT(*) n FROM tickets GROUP BY status")
    cand = [{"id": f["id"], "question": f["question"], "uses": f["uses"], "unit": f["unit"]}
            for f in faq if f["uses"] >= config.FAQ_FREQ_THRESHOLD and f["status"] == "active"]
    by_day: dict[str, Counter] = {}
    for r in rows:
        d = time.strftime("%d.%m", time.localtime(r["ts"]))
        by_day.setdefault(d, Counter())[r["status"]] += 1

    answered = by_status.get("answer", 0) + by_status.get("partial", 0)
    return {
        "days": days,
        "total": total,
        "by_status": dict(by_status),
        "answered_share": round(answered / total, 3) if total else 0,
        "escalated_share": round(by_status.get("escalated", 0) / total, 3) if total else 0,
        "avg_latency": round(sum(lat) / len(lat), 1) if lat else 0,
        "avg_cost_rub": round(sum(cost) / len(cost), 3) if cost else 0,
        "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
        "completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
        "feedback": {"up": fb.get(1, 0), "down": fb.get(-1, 0)},
        "top_sections": [{"id": k, "citation": lab(k), "count": v} for k, v in cited.most_common(10)],
        "problem_sections": [{"id": k, "citation": lab(k), "count": v} for k, v in problem.most_common(10)],
        "docs": [{"doc_id": d, "title": docs_all[d]["title"], "unit": docs_all[d]["unit"],
                  "modified": docs_all[d]["modified"], "revision": docs_all[d]["revision"],
                  "requests": doc_cnt.get(d, 0)} for d in docs_all],
        "units": dict(unit_cnt),
        "repeated": rep,
        "unanswered_clusters": ua_clusters,
        "unanswered_recent": [{"question": r["standalone"], "reason": r["reason"], "user": r["user"],
                               "ts": time.strftime("%d.%m %H:%M", time.localtime(r["ts"]))} for r in unanswered[-10:]][::-1],
        "faq_total": len(faq),
        "faq_active": sum(1 for f in faq if f["status"] == "active"),
        "faq_review": sum(1 for f in faq if f["status"] == "needs_review"),
        "faq_candidates_for_regulation": cand,
        "tickets": {t["status"]: t["n"] for t in tickets},
        "by_day": {d: dict(c) for d, c in by_day.items()},
    }
