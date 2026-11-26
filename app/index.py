"""Гибридный поиск: BM25 (лексический) + эмбеддинги bge-m3 (семантический), всё локально."""
from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import config, ingest, llm

try:  # pragma: no cover
    import snowballstemmer

    _stemmer = snowballstemmer.stemmer("russian")
    _stem = _stemmer.stemWord
except Exception:  # запасной вариант без зависимостей
    def _stem(w: str) -> str:
        return w[:6] if len(w) > 6 else w

STOP = set("""а без более бы был была были было быть в вам вас весь во вот все всего всех вы где да даже для до его ее ей ему если есть еще же за здесь и из или им их к как ко когда кто ли либо мне может мы на надо наш не него нее нет ни них но ну о об однако он она они оно от очень по под после потому при про с со так также такой там те тем то того тоже той только том ты у уже хотя чего чей чем что чтобы чье чья эта эти это я нужно можно ли ля ль подскажите скажите расскажите пожалуйста""".split())

TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.I)


@lru_cache(maxsize=20000)
def stem(w: str) -> str:
    return _stem(w)


def tokenize(text: str) -> list[str]:
    out = []
    for w in TOKEN_RE.findall(text.lower().replace("ё", "е")):
        if w in STOP:
            continue
        if len(w) == 1 and not w.isdigit():
            continue
        out.append(stem(w) if len(w) > 3 else w)
    return out


@dataclass
class Hit:
    chunk: ingest.Chunk
    score: float
    dense: float
    bm25: float  # нормированный к лучшему в выдаче (0..1)

    def to_dict(self) -> dict:
        d = self.chunk.to_dict()
        d.update(score=round(self.score, 3), dense=round(self.dense, 3), bm25=round(self.bm25, 3))
        return d


class BM25:
    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs_tokens)
        self.doclen = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        self.avg = float(self.doclen.mean()) if self.N else 1.0
        self.tf: list[Counter] = [Counter(d) for d in docs_tokens]
        df: Counter = Counter()
        for d in self.tf:
            df.update(d.keys())
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.inv: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(self.tf):
            for t in d:
                self.inv[t].append(i)

    def scores(self, q_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.N, dtype=np.float32)
        for t in set(q_tokens):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.inv[t]:
                tf = self.tf[i][t]
                s[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.doclen[i] / self.avg))
        return s


class Index:
    def __init__(self):
        self.lock = threading.RLock()
        self.meta = ingest.load_meta()
        self.chunks: list[ingest.Chunk] = []
        self.docs: list[dict] = []
        self.emb: np.ndarray | None = None
        self.bm25: BM25 | None = None
        self.dense_ok = False
        self.units = list(self.meta["units"].keys())
        self.glossary = self.meta.get("glossary", {})
        self._gloss_exp = {stem(k.lower()): tokenize(v) for k, v in self.glossary.items()}
        self._gloss_rev = {tuple(tokenize(v)): stem(k.lower()) for k, v in self.glossary.items()}
        self.by_id: dict[str, ingest.Chunk] = {}

    # ---------- построение ----------
    def build(self, force: bool = False) -> None:
        with self.lock:
            reg_chunks, infos = ingest.load_all()
            self.docs = infos
            faq_chunks = [c for c in self.chunks if c.kind == "faq"]
            faq_emb = None
            if faq_chunks and self.emb is not None:
                idx = [i for i, c in enumerate(self.chunks) if c.kind == "faq"]
                faq_emb = self.emb[idx]
            self.chunks = reg_chunks + faq_chunks
            self._rebuild_lexical()
            reg_emb = self._load_or_embed(reg_chunks, force)
            if reg_emb is not None:
                parts = [reg_emb]
                if faq_emb is not None:
                    parts.append(faq_emb)
                self.emb = np.vstack(parts)
                self.dense_ok = True
            else:
                self.emb = None
                self.dense_ok = False

    def _rebuild_lexical(self) -> None:
        toks = [tokenize(c.search_text) for c in self.chunks]
        self.bm25 = BM25(toks)
        self.by_id = {c.id: c for c in self.chunks}

    def _load_or_embed(self, chunks: list[ingest.Chunk], force: bool):
        if not config.USE_DENSE:
            return None
        config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256((config.EMBED_MODEL + "\n" + "\n".join(c.search_text for c in chunks)).encode()).hexdigest()[:16]
        f = config.INDEX_DIR / f"emb_{h}.npy"
        if f.exists() and not force:
            return np.load(f)
        try:
            print(f"[index] считаю эмбеддинги ({len(chunks)} фрагментов, модель {config.EMBED_MODEL})...")
            arr = llm.embed([c.search_text[:3000] for c in chunks])
            np.save(f, arr)
            return arr
        except Exception as e:
            print(f"[index] эмбеддинги недоступны, работает только BM25: {e}")
            return None

    # ---------- разъяснения службы качества (дообучение) ----------
    def set_faq(self, items: list[dict]) -> None:
        """items: {id, question, answer, unit, cite, emb(np.array|None), meta}"""
        with self.lock:
            reg = [c for c in self.chunks if c.kind != "faq"]
            reg_n = len(reg)
            reg_emb = self.emb[:reg_n] if self.emb is not None else None
            faq_chunks, faq_embs = [], []
            for it in items:
                faq_chunks.append(ingest.Chunk(
                    id=f"faq:{it['id']}", doc_id="faq", doc_title="Разъяснения службы качества",
                    unit=it.get("unit") or "", section="", clause="",
                    text=f"Вопрос: {it['question']}\nОтвет службы качества: {it['answer']}",
                    kind="faq", cite=it.get("cite", "Разъяснение службы качества"),
                    meta=it.get("meta", {})))
                faq_embs.append(it.get("emb"))
            self.chunks = reg + faq_chunks
            self._rebuild_lexical()
            if reg_emb is not None:
                if faq_chunks:
                    dim = reg_emb.shape[1]
                    rows = [np.asarray(e, dtype=np.float32) if e is not None else np.zeros(dim, dtype=np.float32)
                            for e in faq_embs]
                    self.emb = np.vstack([reg_emb, np.vstack(rows)])
                else:
                    self.emb = reg_emb

    # ---------- поиск ----------
    def expand_query(self, q: str) -> list[str]:
        toks = tokenize(q)
        extra = []
        for t in list(toks):
            if t in self._gloss_exp:
                extra.extend(self._gloss_exp[t])
        qs = " ".join(toks)
        for phrase, abbr in self._gloss_rev.items():
            if phrase and " ".join(phrase) in qs:
                extra.append(abbr)
        return toks + extra

    @lru_cache(maxsize=512)
    def _q_emb(self, q: str):
        return llm.embed([q])[0]

    def search(self, query: str, roles: list[str] | None = None, k: int | None = None,
               units: list[str] | None = None, kinds: tuple[str, ...] = ("regulation", "faq")) -> list[Hit]:
        k = k or config.TOP_K
        with self.lock:
            if not self.chunks or self.bm25 is None:
                return []
            n = len(self.chunks)
            b = self.bm25.scores(self.expand_query(query))
            bmax = float(b.max()) if b.size and b.max() > 0 else 1.0
            bn = b / bmax
            d = np.zeros(n, dtype=np.float32)
            have_dense = False
            if self.emb is not None and config.USE_DENSE and self.emb.shape[0] == n:
                try:
                    qe = self._q_emb(query)
                    d = self.emb @ qe
                    have_dense = True
                except Exception as e:
                    print("[index] dense search failed:", e)
            score = (0.6 * d + 0.4 * bn * 0.8) if have_dense else bn
            order = np.argsort(-score)
            hits: list[Hit] = []
            for i in order:
                c = self.chunks[i]
                if c.kind not in kinds:
                    continue
                if roles is not None and not (set(c.access) & set(roles)):
                    continue
                if units and c.unit and c.unit not in units:
                    continue
                hits.append(Hit(c, float(score[i]), float(d[i]), float(bn[i])))
                if len(hits) >= k:
                    break
            return hits

    def get(self, cid: str) -> ingest.Chunk | None:
        return self.by_id.get(cid)

    def doc_summary(self) -> list[dict]:
        return self.docs


_index: Index | None = None


def get_index() -> Index:
    global _index
    if _index is None:
        _index = Index()
        _index.build()
    return _index
