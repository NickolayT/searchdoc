"""Агент поиска ответов по регламентам.

Многошаговый сценарий (не «один запрос к модели»):
  1. разбор сообщения (намерение, самостоятельная формулировка вопроса, подразделение);
  2. гибридный поиск по регламентам и базе подтверждённых разъяснений службы качества;
  3. определение применимого подразделения и уточняющий диалог (не более MAX_CLARIFY_TURNS);
  4. генерация ответа строго по найденным фрагментам, со ссылками;
  5. проверка ответа (числа/сроки + проверяющий проход LLM) — защита от галлюцинаций;
  6. если однозначного ответа нет — обращение в службу качества (письмо), а ответ эксперта потом
     пополняет базу знаний (см. learning.py).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterator

from . import config, learning, llm, store
from .index import Hit, get_index

TOPIC_RE = re.compile(r"ПО\s*ТЕМЕ\s*[:：]\s*([^\n]*)", re.I)
STATUS_RE = re.compile(r"СТАТУС\s*[:：]\s*\**\s*(НЕТ[_ ]ДАННЫХ|ПРОТИВОРЕЧИЕ|УТОЧНЕНИЕ|ЧАСТИЧНО|ОТВЕТ)", re.I)
CITE_RE = re.compile(r"\[E(\d+)\]")

# ---------------------------------------------------------------- промпты
ANALYZE_SYSTEM = """Ты — модуль разбора сообщений корпоративного помощника по внутренним регламентам компании.
Регламенты описывают пресейл и проектную деятельность подразделений (ДБРЦТ, Дирекция ИБ, Техническая дирекция): роли, сроки, согласования, документы, эскалации.
Определи тип сообщения и перепиши вопрос в самостоятельную форму с учётом истории диалога.
Верни JSON: {"intent": "...", "question": "..."}
intent:
- "regulation" — вопрос о процессах, ролях, сроках, порядке действий, документах, согласованиях внутри компании;
- "offtopic" — вопрос не о регламентах: общие знания, курс валют, погода, личная премия или маржа по сделке, зарплата, конкуренты, любые темы вне процессов компании. Сюда же относятся вопросы про сам хакатон, жюри, стенд, критерии оценки, выбор модели, GPU, эмбеддинги, репозиторий и доступ в интернет;
- "task" — просьба что-то сделать или сгенерировать (написать письмо, фолоуап, анализ, код, перевод, резюме встречи);
- "smalltalk" — приветствие, благодарность, «ок», вопрос «что ты умеешь».
question: полная самостоятельная формулировка вопроса на русском (без «это», «там», «он»); сохраняй термины и сокращения пользователя; если пользователь назвал подразделение в ответе на уточнение — включи его в вопрос; НЕ добавляй новых фактов.
Примеры:
«какая у меня будет премия за сделку?» -> {"intent":"offtopic","question":"какая у меня будет премия за сделку?"}
«какая видеокарта будет на стенде хакатона?» -> {"intent":"offtopic","question":"какая видеокарта будет на стенде хакатона?"}
«сделай фолоуап по встрече» -> {"intent":"task","question":"сделай фолоуап по встрече"}
«в какой срок надо создать заявку на пресейл?» -> {"intent":"regulation","question":"в какой срок надо создать заявку на пресейл?"}
«а если оценка бюджетная?» после вопроса про сроки заявки -> {"intent":"regulation","question":"какой срок инициации заявки на пресейл, если оценка бюджетная?"}"""

ANSWER_SYSTEM = """Ты помощник сотрудников по внутренним регламентам. Отвечай ТОЛЬКО по приведённым фрагментам. Свои знания, догадки, «обычную практику» и расшифровки, которых нет во фрагментах, использовать нельзя.

Сначала определи, какие фрагменты ПРЯМО отвечают на вопрос (ПО ТЕМЕ). Фрагмент, где лишь встречаются похожие слова, но не сказано того, о чём спрашивают, — не по теме.

Формат ответа строго такой:
ПО ТЕМЕ: <номера через запятую, например E1, E3; или слово «нет»>
СТАТУС: <ОТВЕТ | ЧАСТИЧНО | НЕТ_ДАННЫХ | ПРОТИВОРЕЧИЕ | УТОЧНЕНИЕ>
<текст>

Статусы:
- ОТВЕТ — фрагменты по теме отвечают на вопрос. Изложи кратко и простыми словами (до 6 предложений, можно списком); каждое утверждение — со ссылкой [E#]. Числа, сроки, роли, условия и исключения должны совпадать с фрагментами точно. Ничего не добавляй от себя.
- ЧАСТИЧНО — отвечена только существенная часть вопроса: изложи её со ссылками и прямо напиши, чего в регламенте нет.
- НЕТ_ДАННЫХ — ни один фрагмент не отвечает на вопрос (ПО ТЕМЕ: нет). Текст — одно предложение: чего не хватает.
- ПРОТИВОРЕЧИЕ — фрагменты противоречат друг другу в том, о чём спрашивают. Текст — в чём противоречие, со ссылками.
- УТОЧНЕНИЕ — ответ зависит от обстоятельства, которого нет в вопросе (например: пресейл или проект, бюджетная или точная оценка), и фрагменты дают разные ответы для разных обстоятельств. Текст — одна строка «ВОПРОС: ...».
Если фрагменты относятся к разным подразделениям — отвечай по каждому отдельно, называя подразделение. Фрагменты «Разъяснение службы качества» — подтверждённые ответы экспертов, используй их как источник.
Начинай ответ сразу с сути; не пиши «согласно фрагменту», «фрагмент прямо отвечает» и т.п.

Пример 1.
[E1] (Подразделение: Отдел Х; п. 3.2) Заявка на пропуск подаётся секретарю не позднее чем за 2 рабочих дня до визита.
[E2] (Подразделение: Отдел Х; п. 3.5) Пропуск выдаёт охрана.
ВОПРОС: за сколько дней нужно подать заявку на пропуск?
ПО ТЕМЕ: E1
СТАТУС: ОТВЕТ
Заявку на пропуск нужно подать секретарю не позднее чем за 2 рабочих дня до визита [E1].

Пример 2.
[E1] (Подразделение: Отдел Х; п. 3.2) Заявка на пропуск подаётся секретарю не позднее чем за 2 рабочих дня до визита.
ВОПРОС: кто согласует парковочное место?
ПО ТЕМЕ: нет
СТАТУС: НЕТ_ДАННЫХ
В приведённых фрагментах не сказано, кто согласует парковочное место."""

VERIFY_SYSTEM = """Ты — строгий проверяющий. Тебе даны фрагменты регламентов и ответ помощника.
Проверь каждое утверждение ответа: подтверждается ли оно приведёнными фрагментами (числа, сроки, роли, условия, исключения должны совпадать).
Верни JSON: {"verdict": "ok" | "unsupported", "unsupported_claims": ["..."]}.
"unsupported" — только если есть утверждение, которого во фрагментах нет или которое им противоречит. Перефразирование без изменения смысла — это ok."""

JUDGE_SYSTEM = """Ты проверяешь, помогает ли фрагмент регламента ответить на вопрос сотрудника.
Ответь ОДНИМ словом:
ДА — во фрагменте прямо сказано то, о чём спрашивают (срок, роль, порядок действий, условие, ограничение).
НЕТ — фрагмент про другое, либо в нём только похожие слова, но нет нужной информации.

Пример. Фрагмент: «Заявка на пропуск подаётся секретарю не позднее чем за 2 рабочих дня до визита.»
Вопрос: за сколько дней подать заявку на пропуск? Ответ: ДА
Вопрос: кто выдаёт пропуск? Ответ: НЕТ"""


def judge_fragment(ctx: Ctx, question: str, n: int, h: Hit) -> bool:
    prompt = f"ФРАГМЕНТ:\n{_fmt_evidence([(n, h)])}\n\nВОПРОС: {question}\nОтвет (ДА или НЕТ):"
    out, u = llm.chat([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
                      max_tokens=64, disable_thinking=True)
    ctx.usage.add(u)
    return out.strip().upper().startswith("ДА")


GREETING_RE = re.compile(
    r"^\s*(привет|здравствуй(те)?|добрый\s+(день|вечер|утро)|хай|hello|hi|"
    r"спасибо|благодарю|ок|окей|понятно|ясно|пока|"
    r"как\s+(дела|жизнь|ты|вы)|как\s+\w+\s+прошл\w+)\b[\s!.,?]*$",
    re.I,
)
# Вопросы про конкурс и инфраструктуру решения, а не про процессы в регламентах.
META_RE = re.compile(
    r"хакатон|жюри|\bпитч|gpu|видеопамят|эмбеддинг|embedding|реранк|rerank|"
    r"репозитор|конкурсн\w*\s+видео|критери\w+\s+оценк|отключ\w+\s+интернет|"
    r"локальн\w+\s+модел|\bстенд\b",
    re.I,
)
# Явный оффтоп без LLM: погода, валюта, спорт, новости и т.п.
OFFTOPIC_RE = re.compile(
    r"курс\s+(доллар|евро|юан|валют)|доллар|евро\b|погода|прогноз|"
    r"новост|футбол|хоккей|матч|кто\s+президент|столиц\w+\s+",
    re.I,
)
DONT_KNOW_RE = re.compile(r"(не знаю|не уверен|затрудн|не понимаю|без разницы|любо[йе]|покажи все|все вариант|не помню|не в курсе)", re.I)
BOTH_RE = re.compile(r"(оба|обе|все|несколько|комплексн|оба подраздел|всех)", re.I)

OFFTOPIC_TEXT = ("Этот вопрос не относится к корпоративной базе регламентов, поэтому я на него не отвечаю. "
                 "Я помогаю с вопросами о процессах пресейла и проектной деятельности (ДБРЦТ, Дирекция ИБ, Техническая дирекция). "
                 "По этому вопросу обратитесь, пожалуйста, к своему руководителю.")
TASK_TEXT = ("Я не выполняю такие задачи: я ищу ответы в регламентах компании и не придумываю ничего вне их. "
             "Могу ответить на вопросы о порядке действий, ролях, сроках и согласованиях по регламентам пресейла и проектной деятельности.")
HELLO_TEXT = ("Здравствуйте! Я помогаю находить ответы в регламентах компании по пресейлу и проектной деятельности "
              "(ДБРЦТ, Дирекция ИБ, Техническая дирекция). Отвечаю только по тексту регламентов, со ссылками на пункты. "
              "Если ответа в регламентах нет или он неоднозначен — подключу службу качества. Задайте вопрос.")


@dataclass
class Ctx:
    sid: str
    user: dict
    text: str
    trace: list = field(default_factory=list)
    usage: llm.Usage = field(default_factory=llm.Usage)
    t0: float = field(default_factory=time.time)

    def step(self, name: str, detail: str = "") -> dict:
        ev = {"type": "step", "name": name, "detail": detail, "t": round(time.time() - self.t0, 1)}
        self.trace.append({"name": name, "detail": detail, "t": ev["t"]})
        return ev


# ---------------------------------------------------------------- вспомогательное
def detect_units(text: str) -> list[str]:
    idx = get_index()
    t = text.lower()
    found = []
    for unit, meta in idx.meta["units"].items():
        for pat in meta.get("aliases", []):
            if re.search(pat, t):
                found.append(unit)
                break
    return found


def unit_label(u: str) -> str:
    return get_index().meta["units"].get(u, {}).get("title", u)


def _fmt_evidence(items: list[tuple[int, Hit]]) -> str:
    blocks = []
    for n, h in items:
        c = h.chunk
        if c.kind == "faq":
            head = f"[E{n}] (Разъяснение службы качества" + (f"; подразделение: {c.unit}" if c.unit else "") + f"; {c.meta.get('date', '')})"
        else:
            head = f"[E{n}] (Подразделение: {c.unit}; {c.citation}" + (f"; {c.section}" if c.section else "") + ")"
        body = c.text if not c.parent_text or c.parent_text in c.text else f"[к пункту: {c.parent_text}]\n{c.text}"
        blocks.append(head + "\n" + body)
    return "\n\n".join(blocks)


def _numbers(s: str) -> set[str]:
    s = CITE_RE.sub("", s)
    return {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", s)}


def numeric_guard(answer: str, evidence_text: str, question: str) -> list[str]:
    """Числа в ответе, которых нет во фрагментах и в вопросе: признак выдумки."""
    ev = _numbers(evidence_text) | _numbers(question)
    # слова-числительные в тексте регламентов тоже допустимы
    words = {"один": "1", "одного": "1", "одну": "1", "два": "2", "двух": "2", "три": "3", "трёх": "3", "трех": "3",
             "четыре": "4", "пять": "5", "десять": "10"}
    for w, d in words.items():
        if re.search(rf"\b{w}\b", evidence_text.lower()):
            ev.add(d)
    bad = []
    for n in _numbers(answer):
        if n not in ev:
            bad.append(n)
    return bad


def _hist_text(sid: str, n: int = 6, skip_last: bool = False) -> str:
    h = store.history(sid, n + (1 if skip_last else 0))
    if skip_last and h:
        h = h[:-1]
    lines = []
    for m in h:
        who = "Пользователь" if m["role"] == "user" else "Бот"
        lines.append(f"{who}: {m['text'][:400]}")
    return "\n".join(lines)


# ---------------------------------------------------------------- этап 1: разбор
def analyze(ctx: Ctx, state: dict) -> dict:
    text = ctx.text.strip()
    if GREETING_RE.match(text):
        return {"intent": "smalltalk", "question": text}
    if META_RE.search(text) or OFFTOPIC_RE.search(text):
        return {"intent": "offtopic", "question": text}
    hist = _hist_text(ctx.sid, 6, skip_last=True)
    prompt = (f"История диалога:\n{hist}\n\n" if hist else "") + f"Новое сообщение пользователя: {text}"
    try:
        out, u = llm.chat([{"role": "system", "content": ANALYZE_SYSTEM}, {"role": "user", "content": prompt}],
                          json_mode=True, max_tokens=160)
        ctx.usage.add(u)
        d = llm.parse_json(out)
        intent = d.get("intent", "regulation")
        if intent not in ("regulation", "offtopic", "task", "smalltalk"):
            intent = "regulation"
        q = (d.get("question") or text).strip() or text
        return {"intent": intent, "question": q}
    except Exception as e:  # LLM недоступна -> считаем вопросом по регламенту
        ctx.trace.append({"name": "analyze_error", "detail": str(e)})
        return {"intent": "regulation", "question": text}


# ---------------------------------------------------------------- этап 3: подразделения
def relevant_units(hits: list[Hit]) -> dict[str, float]:
    """Подразделения, чьи регламенты содержат релевантное вопросу (по лучшему фрагменту)."""
    best: dict[str, float] = {}
    dense = get_index().dense_ok
    for h in hits:
        if h.chunk.kind != "regulation":
            continue
        v = h.dense if dense else h.score
        best[h.chunk.unit] = max(best.get(h.chunk.unit, 0), v)
    if not best:
        return {}
    top = max(best.values())
    return {u: s for u, s in best.items() if s >= top - config.UNIT_DELTA}


def clarify_units_message(units: list[str]) -> tuple[str, list[str]]:
    opts = list(units)
    lines = "\n".join(f"• {unit_label(u)}" for u in opts)
    text = ("В регламентах разных подразделений этот процесс описан по-разному, поэтому мне нужно уточнение.\n"
            f"О каком подразделении идёт речь?\n{lines}\n"
            "Если проект затрагивает несколько подразделений — назовите их все. Если не знаете — напишите «не знаю», покажу варианты по каждому.")
    return text, opts + ["Не знаю — покажи все"]


# ---------------------------------------------------------------- основной сценарий
def run(sid: str, user: dict, text: str) -> Iterator[dict]:
    ctx = Ctx(sid=sid, user=user, text=text)
    sess = store.get_session(sid, user["login"])
    state = sess["state"]
    store.add_message(sid, "user", text)
    try:
        yield from _run(ctx, state)
    except llm.LLMError as e:
        res = _finish(ctx, state, status="error", text=f"Локальная модель сейчас недоступна ({e}). Попробуйте позже или напишите в службу качества.", question=text)
        yield res
    except Exception as e:  # pragma: no cover
        import traceback
        traceback.print_exc()
        res = _finish(ctx, state, status="error", text=f"Внутренняя ошибка: {e}", question=text)
        yield res


def _run(ctx: Ctx, state: dict) -> Iterator[dict]:
    idx = get_index()
    roles = [ctx.user.get("role", "employee")]
    pending = state.get("pending")
    forced_units: list[str] | None = None
    show_all = False
    standalone = None

    # --- ответ на уточняющий вопрос о подразделении
    if pending and pending.get("kind") == "unit":
        t = ctx.text
        units = detect_units(t)
        if units:
            forced_units = units
            standalone = pending["question"]
        elif DONT_KNOW_RE.search(t) or t.strip().lower().startswith("не знаю"):
            show_all = True
            standalone = pending["question"]
            forced_units = pending.get("options") or list(idx.units)
        elif BOTH_RE.search(t) and len(t.split()) <= 6:
            forced_units = pending.get("options") or list(idx.units)
            standalone = pending["question"]
        if standalone:
            yield ctx.step("Уточнение получено", ", ".join(forced_units or []))
            state["pending"] = None

    if standalone is None:
        yield ctx.step("Разбираю вопрос", "определяю тип сообщения и контекст диалога")
        a = analyze(ctx, state)
        intent, standalone = a["intent"], a["question"]
        was_free = bool(pending and pending.get("kind") == "free")
        state["pending"] = None
        yield ctx.step("Намерение", f"{intent}; вопрос: {standalone}")
        if intent == "smalltalk":
            yield _finish(ctx, state, status="smalltalk", text=HELLO_TEXT, question=ctx.text, standalone=standalone)
            return
        if intent == "offtopic":
            state["clarify_count"] = 0
            yield _finish(ctx, state, status="offtopic", text=OFFTOPIC_TEXT, question=ctx.text, standalone=standalone,
                          reason="вне базы регламентов")
            return
        if intent == "task":
            yield _finish(ctx, state, status="task", text=TASK_TEXT, question=ctx.text, standalone=standalone,
                          reason="просьба выполнить задачу")
            return
        explicit = detect_units(ctx.text) or detect_units(standalone)
        if explicit:
            forced_units = explicit
        if not was_free:
            state["clarify_count"] = 0
            state["all_shown"] = False

    # --- поиск
    yield ctx.step("Ищу в регламентах", "гибридный поиск: BM25 + эмбеддинги bge-m3 (локально)")
    wide = idx.search(standalone, roles, k=24, kinds=("regulation",))
    best = wide[0] if wide else None
    detail = f"лучший фрагмент: {best.chunk.citation} (близость {max((h.dense for h in wide), default=0):.2f})" if best else "ничего не найдено"
    yield ctx.step("Результат поиска", detail)

    max_dense = max((h.dense for h in wide), default=0.0)
    weak = (not best) or (idx.dense_ok and max_dense < config.REL_DENSE_MIN)

    # --- база подтверждённых разъяснений службы качества (дообучение)
    faq_hits = [h for h in idx.search(standalone, roles, k=3, kinds=("faq",))
                if h.chunk.meta.get("status") == "active" and h.dense >= config.FAQ_MIN_SIM]
    if faq_hits and faq_hits[0].dense >= config.FAQ_DIRECT_SIM:
        fh = faq_hits[0]
        if not forced_units or not fh.chunk.unit or fh.chunk.unit in forced_units:
            yield ctx.step("Нашёл подтверждённое разъяснение службы качества", fh.chunk.citation)
            learning.faq_used(fh.chunk.id)
            ans = fh.chunk.text.split("Ответ службы качества:", 1)[-1].strip()
            when = fh.chunk.meta.get("date", "")
            txt = f"{ans}\n\nЭто подтверждённое разъяснение службы качества{(' от ' + when) if when else ''} [E1]. В самих регламентах прямого ответа на этот вопрос нет."
            src = [_source(1, fh)]
            yield _finish(ctx, state, status="answer", text=txt, question=ctx.text, standalone=standalone,
                          sources=src, units=[fh.chunk.unit] if fh.chunk.unit else [], reason="ответ из базы разъяснений")
            return

    if weak and not faq_hits:
        yield ctx.step("Релевантных пунктов нет", "в регламентах нет информации по вопросу")
        t = yield from _escalate(ctx, state, standalone, "в регламентах не найдено информации по вопросу", forced_units or [])
        return

    # --- определение подразделения
    rel = relevant_units(wide)
    units_for_answer: list[str]
    if forced_units:
        units_for_answer = [u for u in forced_units if u in idx.units] or list(rel)
    elif len(rel) >= 2 and not weak:
        # подразделений несколько, пользователь не уточнил
        cnt = state.get("clarify_count", 0)
        if cnt >= config.MAX_CLARIFY_TURNS:
            t = yield from _escalate(ctx, state, standalone, "не удалось уточнить подразделение за допустимое число вопросов", list(rel))
            return
        state["clarify_count"] = cnt + 1
        state["pending"] = {"kind": "unit", "question": standalone, "options": list(rel)}
        yield ctx.step("Нужно уточнение", "процесс описан в регламентах нескольких подразделений: " + ", ".join(rel))
        msg, opts = clarify_units_message(list(rel))
        yield _finish(ctx, state, status="clarify", text=msg, question=ctx.text, standalone=standalone,
                      options=opts, reason="неоднозначность подразделения")
        return
    else:
        units_for_answer = list(rel) or ([best.chunk.unit] if best else [])
    yield ctx.step("Применимые подразделения", ", ".join(units_for_answer))

    # --- сбор доказательств
    per = config.TOP_K if len(units_for_answer) == 1 else max(3, config.TOP_K // len(units_for_answer) + 1)
    items: list[Hit] = []
    for u in units_for_answer:
        items.extend(idx.search(standalone, roles, k=per, units=[u], kinds=("regulation",)))
    for h in faq_hits:
        if not h.chunk.unit or h.chunk.unit in units_for_answer:
            items.append(h)
    ev = list(enumerate(items, 1))
    if config.LLM_JUDGE and ev:
        yield ctx.step("Проверяю релевантность найденных пунктов", f"{len(ev)} фрагментов, по одному")
        kept = []
        for n, h in ev:
            if h.chunk.kind == "faq" or judge_fragment(ctx, standalone, n, h):
                kept.append((n, h))
        yield ctx.step("Пункты, содержащие ответ", ("E" + ", E".join(str(n) for n, _ in kept)) if kept else "нет")
        if not kept:
            yield from _escalate(ctx, state, standalone, "найденные пункты регламентов не отвечают на вопрос",
                                 units_for_answer, evidence=ev)
            return
        ev = kept
    evidence_text = _fmt_evidence(ev)
    yield ctx.step("Формулирую ответ по найденным пунктам", f"{len(ev)} фрагментов, модель {llm.active_name()}")

    msgs = [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"ФРАГМЕНТЫ РЕГЛАМЕНТОВ:\n\n{evidence_text}\n\nВОПРОС СОТРУДНИКА: {standalone}"
                                        + ("\n\nПользователь не знает подразделение — изложи ответ отдельно по каждому подразделению." if show_all else "")}]
    buf = ""
    status = None
    emitted = 0
    streamed = False
    for piece in llm.chat_stream(msgs, max_tokens=600, usage=ctx.usage):
        buf += piece
        if status is None:
            m = STATUS_RE.search(buf)
            if m:
                status = _norm_status(m.group(1))
                emitted = m.end()
        if status in ("ОТВЕТ", "ЧАСТИЧНО") and len(buf) > emitted:
            chunk = buf[emitted:] if streamed else buf[emitted:].lstrip()
            if chunk:
                yield {"type": "delta", "text": chunk}
                emitted = len(buf)
                streamed = True
    buf = re.sub(r"<think>.*?</think>", "", buf, flags=re.DOTALL)
    m = STATUS_RE.search(buf)
    if status is None:
        status = _norm_status(m.group(1)) if m else ("ОТВЕТ" if CITE_RE.search(buf) else "НЕТ_ДАННЫХ")
    body = buf[m.end():].strip() if m else TOPIC_RE.sub("", buf).strip()
    ont_m = TOPIC_RE.search(buf)
    declared = bool(ont_m)
    ontopic = {int(x) for x in re.findall(r"E(\d+)", ont_m.group(1))} if ont_m else set()
    if status != "УТОЧНЕНИЕ":
        body = re.sub(r"(?im)^\s*ВОПРОС\s*[:：].*$", "", body).strip()
    if declared and not ontopic and status in ("ОТВЕТ", "ЧАСТИЧНО"):
        status = "НЕТ_ДАННЫХ"  # модель сама не нашла фрагментов по теме
        if streamed:
            yield {"type": "retract"}
    yield ctx.step("Фрагменты по теме", ("E" + ", E".join(map(str, sorted(ontopic)))) if ontopic else "нет")
    yield ctx.step("Статус ответа модели", status)

    # --- проверка ответа
    if status in ("ОТВЕТ", "ЧАСТИЧНО"):
        cited = {int(x) for x in CITE_RE.findall(body)}
        valid = {n for n, _ in ev}
        cited &= valid
        auto_src = False
        if not cited:
            cited = ontopic & valid
        if not cited:
            cited = _auto_cite(body, ev)
            auto_src = True
        raw_ev_text = "\n".join(h.chunk.text + "\n" + h.chunk.parent_text for n, h in ev)
        bad = numeric_guard(body, raw_ev_text, standalone)
        problems = [f"число «{b}» отсутствует в регламенте" for b in bad]
        yield ctx.step("Проверка чисел и сроков", "расхождений нет" if not bad else "; ".join(problems))
        if config.LLM_VERIFY and not problems:
            yield ctx.step("Проверка ответа по источникам", "второй проход модели: каждое утверждение должно быть в регламенте")
            vprompt = f"ФРАГМЕНТЫ:\n{_fmt_evidence([(n, h) for n, h in ev if n in cited])}\n\nОТВЕТ ПОМОЩНИКА:\n{CITE_RE.sub('', body)}"
            vout, vu = llm.chat([{"role": "system", "content": VERIFY_SYSTEM}, {"role": "user", "content": vprompt}],
                                json_mode=True, max_tokens=220)
            ctx.usage.add(vu)
            vd = llm.parse_json(vout)
            if vd.get("verdict") == "unsupported" and vd.get("unsupported_claims"):
                problems = [str(x) for x in vd["unsupported_claims"]][:3]
                yield ctx.step("Проверка выявила непподтверждённые утверждения", "; ".join(problems))
        if problems:
            yield {"type": "retract"}
            yield from _escalate(ctx, state, standalone,
                                 "ответ не удалось подтвердить регламентом (" + "; ".join(problems) + ")", units_for_answer, evidence=ev)
            return
        sources = [_source(n, h) for n, h in ev if n in cited]
        for n, h in ev:
            if n in cited and h.chunk.kind == "faq":
                learning.faq_used(h.chunk.id)
        state["clarify_count"] = 0 if not state.get("pending") else state.get("clarify_count", 0)
        out_text = body
        if status == "ЧАСТИЧНО":
            out_text += "\n\nНа остальную часть вопроса в регламентах ответа нет. Если нужен полный ответ — нажмите «Отправить в службу качества»."
        yield _finish(ctx, state, status="partial" if status == "ЧАСТИЧНО" else "answer", text=out_text,
                      question=ctx.text, standalone=standalone, sources=sources, units=units_for_answer,
                      reason="источники подобраны автоматически" if auto_src else "")
        return

    if status == "УТОЧНЕНИЕ":
        q = re.sub(r"^\s*ВОПРОС\s*[:：]\s*", "", body.strip(), flags=re.I).strip() or "Уточните, пожалуйста, детали вопроса."
        cnt = state.get("clarify_count", 0)
        if cnt >= config.MAX_CLARIFY_TURNS:
            yield from _escalate(ctx, state, standalone, "не удалось получить однозначный ответ после уточняющих вопросов", units_for_answer, evidence=ev)
            return
        state["clarify_count"] = cnt + 1
        state["pending"] = {"kind": "free", "question": standalone}
        yield _finish(ctx, state, status="clarify", text=q, question=ctx.text, standalone=standalone,
                      units=units_for_answer, reason="нужны уточнения")
        return

    reason = ("в регламентах есть противоречие: " + _clean(body)) if status == "ПРОТИВОРЕЧИЕ" else \
        ("в регламентах нет ответа на вопрос" + (": " + _clean(body) if body else ""))
    srcs = [_source(n, h) for n, h in ev[:4]] if status == "ПРОТИВОРЕЧИЕ" else []
    yield from _escalate(ctx, state, standalone, reason, units_for_answer, evidence=ev,
                         conflict=(status == "ПРОТИВОРЕЧИЕ"), sources=srcs)


# ---------------------------------------------------------------- эскалация
def _escalate(ctx: Ctx, state: dict, standalone: str, reason: str, units: list[str], evidence=None,
              conflict: bool = False, sources=None) -> Iterator[dict]:
    yield ctx.step("Формирую обращение в службу качества", reason)
    ctx_lines = _hist_text(ctx.sid, 8)
    t = learning.create_ticket(ctx.sid, ctx.user, ctx.text, standalone, reason, units, ctx_lines,
                               evidence_cites=[h.chunk.citation for _, h in (evidence or [])][:6])
    state["pending"] = None
    state["clarify_count"] = 0
    if t.get("duplicate"):
        msg = ("По этому вопросу уже есть открытое обращение в службу качества — я добавил вас в него. "
               "Ответ придёт вам на почту, и я запомню его для других сотрудников.")
    elif conflict:
        msg = ("Я нашёл в регламентах противоречивые указания по этому вопросу и не могу дать однозначный ответ, "
               "чтобы не ввести вас в заблуждение. Я направил запрос в службу качества, вы в копии письма. "
               "Ответ придёт вам на почту.")
    else:
        msg = ("В регламентах я не нашёл однозначного ответа на ваш вопрос и не буду предполагать. "
               "Я отправил запрос в службу качества (вы в копии письма) — ответ придёт вам на почту. "
               "Когда эксперт ответит, я сохраню ответ и смогу отвечать на него другим сотрудникам.")
    if t.get("delivered_note"):
        msg += f"\n({t['delivered_note']})"
    yield _finish(ctx, state, status="escalated", text=msg, question=ctx.text, standalone=standalone,
                  units=units, reason=reason, ticket=t, sources=sources or [],
                  log_sources=[h.chunk.id for _, h in (evidence or [])][:6])


def _clean(s: str) -> str:
    return CITE_RE.sub("", s).strip().replace("\n", " ")[:300]


def _norm_status(s: str) -> str:
    s = s.strip().upper().replace(" ", "_")
    for k in ("НЕТ_ДАННЫХ", "ПРОТИВОРЕЧИЕ", "УТОЧНЕНИЕ", "ЧАСТИЧНО", "ОТВЕТ"):
        if s.startswith(k[:5]):
            return k
    return "ОТВЕТ"


def _source(n: int, h: Hit) -> dict:
    c = h.chunk
    return {"n": n, "id": c.id, "citation": c.citation, "unit": c.unit, "kind": c.kind,
            "section": c.section, "text": c.text, "doc_id": c.doc_id}


def _auto_cite(body: str, ev: list[tuple[int, Hit]]) -> set[int]:
    from .index import tokenize
    bt = set(tokenize(body))
    scored = []
    for n, h in ev:
        ct = set(tokenize(h.chunk.text))
        if not ct:
            continue
        scored.append((len(bt & ct) / (len(bt) or 1), n))
    scored.sort(reverse=True)
    return {n for s, n in scored[:2] if s > 0.15} or ({scored[0][1]} if scored else set())


def _finish(ctx: Ctx, state: dict, *, status: str, text: str, question: str, standalone: str | None = None,
            sources: list | None = None, units: list | None = None, options: list | None = None,
            reason: str = "", ticket: dict | None = None, log_sources: list | None = None) -> dict:
    latency = time.time() - ctx.t0
    provider = config.llm_mode()["provider"]
    cost = 0.0 if provider in ("openai",) else learning.estimate_cost(ctx.usage.seconds)
    qid = store.execute(
        "INSERT INTO queries(ts,session_id,user,question,standalone,status,units,sources,latency,prompt_tokens,completion_tokens,llm_seconds,cost_rub,ticket_id,reason,trace) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (time.time(), ctx.sid, ctx.user["login"], question, standalone or question, status,
         ",".join(units or []), _json([s["id"] for s in (sources or [])] or (log_sources or [])), latency, ctx.usage.prompt_tokens,
         ctx.usage.completion_tokens, ctx.usage.seconds, cost, (ticket or {}).get("id"), reason, _json(ctx.trace)))
    if ticket and ticket.get("id"):
        store.execute("UPDATE tickets SET query_id=? WHERE id=?", (qid, ticket["id"]))
    store.add_message(ctx.sid, "bot", text, {"status": status, "sources": sources or [], "options": options or [],
                                             "ticket": ticket, "query_id": qid})
    store.save_state(ctx.sid, state)
    return {"type": "final", "status": status, "text": text, "sources": sources or [], "options": options or [],
            "ticket": ticket, "query_id": qid, "units": units or [],
            "usage": {"prompt_tokens": ctx.usage.prompt_tokens, "completion_tokens": ctx.usage.completion_tokens,
                      "llm_seconds": round(ctx.usage.seconds, 1), "latency": round(latency, 1), "cost_rub": round(cost, 3),
                      "provider": provider},
            "trace": ctx.trace}


def _json(o) -> str:
    import json
    return json.dumps(o, ensure_ascii=False)


def user_escalate(sid: str, user: dict, query_id: int | None) -> dict:
    """Пользователь сам нажал «Отправить в службу качества»."""
    q = store.one("SELECT * FROM queries WHERE id=?", (query_id,)) if query_id else None
    hist = store.history(sid, 12)
    last_user = next((m["text"] for m in reversed(hist) if m["role"] == "user"), "")
    question = (q or {}).get("question") or last_user
    standalone = (q or {}).get("standalone") or question
    t = learning.create_ticket(sid, user, question, standalone,
                               "пользователь не удовлетворён ответом бота и просит помощь службы качества",
                               [u for u in ((q or {}).get("units") or "").split(",") if u], _hist_text(sid, 8))
    msg = "Готово: я отправил запрос в службу качества, вы в копии письма. Ответ придёт вам на почту."
    store.add_message(sid, "bot", msg, {"status": "escalated", "ticket": t})
    if q:
        store.execute("UPDATE queries SET ticket_id=? WHERE id=?", (t["id"], q["id"]))
    return {"text": msg, "ticket": t}
