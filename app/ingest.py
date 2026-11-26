"""Разбор регламентов (DOCX) на смысловые фрагменты по пунктам.

Каждый фрагмент = пункт регламента (например «8.4.») вместе с его подпунктами-списками.
К фрагменту прикрепляются: документ, подразделение, раздел, версия/дата документа.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, asdict
from datetime import timezone
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

from . import config

CLAUSE_RE = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+(.*)$", re.S)
SECTION_RE = re.compile(r"^(\d+)\.\s+(\S.*)$", re.S)
MAX_CHUNK_CHARS = 1800


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    unit: str
    section: str  # «8. Аудит ТКП, расчёта и драфта договора»
    clause: str  # «8.4» или "" (вводный текст раздела)
    text: str  # текст пункта целиком (для показа и для LLM)
    parent_text: str = ""  # заголовок родительского пункта (контекст)
    kind: str = "regulation"  # regulation | faq
    access: list[str] = field(default_factory=lambda: ["employee", "quality"])
    cite: str = ""  # готовая подпись источника (для разъяснений службы качества)
    meta: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        if self.cite:
            return self.cite
        if self.clause:
            return f"«{self.doc_title}», п. {self.clause}"
        sec_no = self.section.split(".")[0] if self.section else ""
        return f"«{self.doc_title}», раздел {sec_no}" if sec_no.isdigit() else f"«{self.doc_title}»"

    @property
    def search_text(self) -> str:
        parts = [self.doc_title, self.unit, self.section, self.parent_text, self.text]
        return "\n".join(p for p in parts if p)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citation"] = self.citation
        return d


def load_meta() -> dict:
    return json.loads((config.DATA_DIR / "docs_meta.json").read_text(encoding="utf-8"))


def _iter_blocks(document):
    """Параграфы и таблицы в порядке следования в документе."""
    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, document)
        elif tag == "tbl":
            yield Table(child, document)


def _table_to_text(table: Table) -> str:
    rows = []
    for r in table.rows:
        cells = []
        seen = set()
        for c in r.cells:
            t = " ".join(x.strip() for x in c.text.split("\n") if x.strip())
            if t and t not in seen:
                seen.add(t)
                cells.append(t)
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def file_info(path: Path) -> dict:
    d = docx.Document(str(path))
    cp = d.core_properties

    def iso(x):
        return x.astimezone(timezone.utc).strftime("%Y-%m-%d") if x else None

    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
        "created": iso(cp.created),
        "modified": iso(cp.modified),
        "revision": cp.revision,
        "author": cp.author or "",
    }


def parse_document(path: Path, meta: dict) -> tuple[list[Chunk], dict]:
    document = docx.Document(str(path))
    doc_id = meta["doc_id"]
    title = meta["title"]
    unit = meta["unit"]
    access = meta.get("access", ["employee", "quality"])

    chunks: list[Chunk] = []
    section = ""
    cur: dict | None = None  # {"clause","lines","parent"}
    parents: dict[str, str] = {}  # clause no -> first line

    def flush():
        nonlocal cur
        if not cur:
            return
        text = "\n".join(cur["lines"]).strip()
        if text:
            for i, part in enumerate(_split_long(text)):
                cid = f"{doc_id}:{cur['clause'] or 's' + _sec_no(section)}" + (f"#{i + 1}" if i else "")
                chunks.append(
                    Chunk(
                        id=cid, doc_id=doc_id, doc_title=title, unit=unit, section=section,
                        clause=cur["clause"], text=part, parent_text=cur["parent"], access=access,
                    )
                )
        cur = None

    first_para = True
    for block in _iter_blocks(document):
        if isinstance(block, Table):
            t = _table_to_text(block)
            if t:
                if cur is None:
                    cur = {"clause": "", "lines": [], "parent": ""}
                cur["lines"].append("Таблица:\n" + t)
            continue
        text = block.text.strip()
        if not text:
            continue
        if first_para:
            first_para = False
            if not CLAUSE_RE.match(text) and not SECTION_RE.match(text):
                continue  # название документа
        m_cl = CLAUSE_RE.match(text)
        m_sec = SECTION_RE.match(text)
        if m_cl:
            flush()
            no = m_cl.group(1)
            parent_no = no.rsplit(".", 1)[0] if "." in no else ""
            parent = parents.get(parent_no, "")
            parents[no] = m_cl.group(2).split("\n")[0][:240]
            cur = {"clause": no, "lines": [text], "parent": parent}
        elif m_sec and not m_cl:
            flush()
            section = text
            cur = {"clause": "", "lines": [], "parent": ""}
        else:
            if cur is None:
                cur = {"clause": "", "lines": [], "parent": ""}
            cur["lines"].append(text)
    flush()

    # заголовок раздела без текста не нужен как отдельный фрагмент, но раздел входит в search_text
    info = file_info(path)
    info.update({"doc_id": doc_id, "title": title, "unit": unit, "file": path.name,
                 "scope": meta.get("scope", ""), "chunks": len(chunks)})
    return chunks, info


def _sec_no(section: str) -> str:
    m = re.match(r"(\d+)\.", section or "")
    return m.group(1) if m else "0"


def _split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    lines = text.split("\n")
    head = lines[0]
    parts, buf = [], [head]
    size = len(head)
    for ln in lines[1:]:
        if size + len(ln) > MAX_CHUNK_CHARS and len(buf) > 1:
            parts.append("\n".join(buf))
            buf, size = [head + " (продолжение)"], len(head)
        buf.append(ln)
        size += len(ln)
    parts.append("\n".join(buf))
    return parts


def load_all() -> tuple[list[Chunk], list[dict]]:
    meta = load_meta()
    chunks: list[Chunk] = []
    infos: list[dict] = []
    for fname, dmeta in meta["docs"].items():
        path = config.DOCS_DIR / fname
        if not path.exists():
            print(f"[ingest] нет файла {path}")
            continue
        ch, info = parse_document(path, dmeta)
        chunks.extend(ch)
        infos.append(info)
    return chunks, infos


if __name__ == "__main__":
    cs, infos = load_all()
    for i in infos:
        print(i)
    for c in cs[:8]:
        print(c.id, "|", c.citation, "|", c.text[:100].replace("\n", " / "))
    print(len(cs), "chunks; max len", max(len(c.text) for c in cs))
