const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
let ME = null, SID = localStorage.getItem("rb_sid") || newSid(), BUSY = false;

function newSid() { const s = Math.random().toString(36).slice(2, 10); localStorage.setItem("rb_sid", s); return s; }
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
async function api(url, opt = {}) {
  const r = await fetch(url, { headers: { "Content-Type": "application/json" }, credentials: "same-origin", ...opt });
  if (r.status === 401) { showLogin(); throw new Error("401"); }
  if (!r.ok) { let t = await r.text(); throw new Error(t); }
  return r.json();
}
const post = (u, b) => api(u, { method: "POST", body: JSON.stringify(b || {}) });

// ---------- вход
async function showLogin() {
  $("#app").classList.add("hidden"); $("#login").classList.remove("hidden");
  const us = await (await fetch("/api/users")).json();
  $("#userCards").innerHTML = us.map(u => `<button class="ucard" data-l="${u.login}"><b>${esc(u.name)}</b><br><span class="muted small">${esc(u.position)} · ${u.role === "quality" ? "служба качества" : "сотрудник"}</span></button>`).join("");
  $$(".ucard").forEach(b => b.onclick = async () => { await post("/api/login", { login: b.dataset.l, password: "demo" }); init(); });
}
$("#logout").onclick = async () => { await post("/api/logout"); location.reload(); };

async function init() {
  try { ME = await api("/api/me"); } catch { return; }
  $("#login").classList.add("hidden"); $("#app").classList.remove("hidden");
  $("#whoami").textContent = `${ME.name} · ${ME.position || ME.role}`;
  $$(".qonly").forEach(b => b.classList.toggle("hidden", ME.role !== "quality"));
  const h = await api("/api/history?session_id=" + SID);
  $("#messages").innerHTML = "";
  if (!h.length) addBot({ text: "Здравствуйте! Задайте вопрос по регламентам пресейла и проектной деятельности (ДБРЦТ, Дирекция ИБ, Техническая дирекция). Отвечаю только по тексту регламентов, со ссылками на пункты.", status: "smalltalk" });
  h.forEach(m => m.role === "user" ? addUser(m.text) : addBot({ text: m.text, ...m.meta }, true));
  scroll(); pollNotes(); loadLlm();
  if (!window._noteTimer) window._noteTimer = setInterval(pollNotes, 8000);
}

async function loadLlm() {
  try {
    const s = await api("/api/llm");
    const p = $("#llmProvider"), m = $("#llmModel");
    p.value = s.provider;
    const external = s.provider === "cursor" || s.provider === "openai";
    const selected = s.provider === "openai" ? s.openai_model : s.provider === "cursor" ? s.cursor_model : s.local_model;
    const list = external
      ? (s.cursor_models.length ? s.cursor_models : [{ id: selected, name: selected }])
      : [{ id: s.local_model, name: s.local_model + " · Ollama" }];
    m.innerHTML = list.map(x => `<option value="${esc(x.id)}">${esc(x.name || x.id)}</option>`).join("");
    m.value = selected;
    m.disabled = !external;
    const missing = s.provider === "openai" && !s.openai_key ? "Нет ключа Open API в .env" : (s.provider === "cursor" && !s.cursor_key ? "Нет CURSOR_API_KEY в .env" : (s.cursor_error || s.note || ""));
    p.title = missing;
    m.title = missing;
    const hint = $("#llmHint");
    if (hint) hint.textContent = (s.provider === "openai" && !s.openai_key) || (s.provider === "cursor" && !s.cursor_key) ? "нужен ключ" : "";
  } catch { }
}
$("#llmProvider").onchange = async () => {
  await post("/api/llm", { provider: $("#llmProvider").value });
  await loadLlm();
};
$("#llmModel").onchange = async () => {
  const provider = $("#llmProvider").value;
  if (provider === "local") return;
  await post("/api/llm", { provider, model: $("#llmModel").value });
};

// ---------- вкладки
$$("nav button").forEach(b => b.onclick = () => {
  $$("nav button").forEach(x => x.classList.toggle("active", x === b));
  $$(".tab").forEach(t => t.classList.add("hidden"));
  $("#tab-" + b.dataset.tab).classList.remove("hidden");
  if (b.dataset.tab === "docs") loadDocs();
  if (b.dataset.tab === "quality") loadQuality("tickets");
  if (b.dataset.tab === "analytics") loadAnalytics();
});
$("#newchat").onclick = () => { SID = newSid(); init(); $("#chips").innerHTML = ""; };

// ---------- сообщения
function md(t) {
  let h = esc(t).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/\n/g, "<br>");
  h = h.replace(/\[E(\d+)\]/g, (m, n) => `<sup class="cite" data-n="${n}">[${n}]</sup>`);
  return h;
}
function addUser(t) { const d = document.createElement("div"); d.className = "msg user"; d.innerHTML = `<div class="bubble">${esc(t)}</div>`; $("#messages").appendChild(d); scroll(); }
function scroll() { const m = $("#messages"); m.scrollTop = m.scrollHeight; }
function addBot(r, hist) {
  const d = document.createElement("div"); d.className = "msg bot";
  d.innerHTML = `<div class="bubble ${r.status || ""}"></div>`; $("#messages").appendChild(d);
  if (r.text !== undefined) renderBot(d, r, hist);
  return d;
}
function renderBot(d, r, hist) {
  const b = $(".bubble", d); b.className = "bubble " + (r.status || "");
  let html = md(r.text || "");
  if (r.sources && r.sources.length) {
    html += `<div class="sources"><b>Источники:</b>` + r.sources.map(s => `<button class="src" data-id="${esc(s.id)}"><b>[${s.n}]</b> ${esc(s.citation)}${s.unit ? ` <span class="u">· ${esc(s.unit)}</span>` : ""}</button>`).join("") + `</div>`;
  }
  if (r.ticket) html += `<div class="sources">✉️ Обращение <b>${esc(r.ticket.subject || "")}</b>${r.ticket.duplicate ? " (уже было открыто)" : ""} отправлено в службу качества.</div>`;
  if (r.trace && r.trace.length) html += `<details class="trace"><summary>Как я искал ответ (${r.trace.length} шагов, ${r.usage ? r.usage.latency + " с" : ""})</summary><ol>${r.trace.map(s => `<li><b>${esc(s.name)}</b>${s.detail ? " — " + esc(s.detail) : ""}</li>`).join("")}</ol>${r.usage ? `<div>Токены: ${r.usage.prompt_tokens}+${r.usage.completion_tokens}, время модели ${r.usage.llm_seconds} с, ${r.usage.provider && r.usage.provider !== "local" ? "внешняя модель, стоимость по тарифу API" : "оценка стоимости ≈ " + r.usage.cost_rub + " ₽"}</div>` : ""}</details>`;
  const acts = [];
  if (r.query_id && ["answer", "partial"].includes(r.status)) {
    acts.push(`<button data-fb="1" title="Ответ помог">👍</button><button data-fb="-1" title="Ответ не помог">👎</button>`);
    acts.push(`<button data-esc="1">Отправить в службу качества</button>`);
  }
  if (acts.length) html += `<div class="actions">${acts.join("")}</div>`;
  b.innerHTML = html;
  b._r = r;
  $$("sup.cite, .src", b).forEach(el => el.onclick = () => {
    const id = el.dataset.id || (r.sources || []).find(s => String(s.n) === el.dataset.n)?.id; if (id) showChunk(id);
  });
  $$("[data-fb]", b).forEach(x => x.onclick = async () => { await post("/api/feedback", { query_id: r.query_id, value: +x.dataset.fb }); $$("[data-fb]", b).forEach(y => y.classList.toggle("sel", y === x)); });
  $$("[data-esc]", b).forEach(x => x.onclick = async () => { x.disabled = true; const res = await post("/api/escalate", { session_id: SID, query_id: r.query_id }); addBot({ text: res.text, status: "escalated", ticket: res.ticket }); });
  if (!hist) { renderChips(r.options || []); }
}
function renderChips(opts) {
  $("#chips").innerHTML = opts.map(o => `<button class="chip">${esc(o)}</button>`).join("");
  $$(".chip").forEach(c => c.onclick = () => send(c.textContent.startsWith("Не знаю") ? "Не знаю" : c.textContent));
}
async function showChunk(id) {
  try {
    const c = await api("/api/chunk?id=" + encodeURIComponent(id));
    $("#modalBody").innerHTML = `<h3>${esc(c.citation)}</h3><div class="muted small">${esc(c.unit || "")}${c.section ? " · " + esc(c.section) : ""}</div><pre>${esc(c.text)}</pre>`;
    $("#modal").classList.remove("hidden");
  } catch (e) { }
}
$("#modalClose").onclick = () => $("#modal").classList.add("hidden");
$("#modal").onclick = e => { if (e.target.id === "modal") $("#modal").classList.add("hidden"); };

// ---------- отправка с потоковой передачей
async function send(text) {
  if (BUSY || !text.trim()) return;
  BUSY = true; $("#send").disabled = true; $("#chips").innerHTML = "";
  addUser(text); $("#input").value = "";
  const d = addBot({}); const b = $(".bubble", d);
  b.innerHTML = `<span class="typing">Думаю…</span>`;
  let acc = "", steps = [];
  try {
    const resp = await fetch("/api/chat", { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: SID, text }) });
    if (resp.status === 401) { showLogin(); return; }
    const reader = resp.body.getReader(), dec = new TextDecoder(); let buf = "";
    while (true) {
      const { value, done } = await reader.read(); if (done) break;
      buf += dec.decode(value, { stream: true });
      let i; while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
        if (!line.startsWith("data:")) continue;
        const ev = JSON.parse(line.slice(5));
        if (ev.type === "step") { steps.push(ev); if (!acc) b.innerHTML = `<span class="typing">${esc(ev.name)}…${ev.detail ? "<br><span class='small'>" + esc(ev.detail) + "</span>" : ""}</span>`; }
        else if (ev.type === "delta") { acc += ev.text; b.innerHTML = md(acc); }
        else if (ev.type === "retract") { acc = ""; b.innerHTML = `<span class="typing">Проверяю ответ по источникам…</span>`; }
        else if (ev.type === "final") { renderBot(d, ev); }
        else if (ev.type === "error") { b.innerHTML = esc(ev.text); b.classList.add("error"); }
        scroll();
      }
    }
  } catch (e) { b.innerHTML = "Ошибка соединения: " + esc(e.message); b.classList.add("error"); }
  BUSY = false; $("#send").disabled = false; $("#input").focus(); scroll();
}
$("#form").onsubmit = e => { e.preventDefault(); send($("#input").value); };
$("#input").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send($("#input").value); } });

async function pollNotes() {
  try {
    const n = await api("/api/notifications");
    n.forEach(x => { const el = document.createElement("div"); el.className = "note"; el.innerHTML = "✉️ <b>Служба качества ответила.</b><br>" + md(x.text); $("#notes").appendChild(el); addBot({ text: x.text, status: "answer" }, true); });
  } catch { }
}

// ---------- регламенты
async function loadDocs() {
  const d = await api("/api/docs");
  $("#docsBox").innerHTML = `<h2>База регламентов</h2><p class="muted">Версия документа определяется по метаданным файла (ревизия, дата изменения) и контрольной сумме. При изменении регламента подтверждённые разъяснения службы качества, связанные с ним, уходят на переподтверждение.</p>
  <table><tr><th>Документ</th><th>Подразделение</th><th>Область</th><th>Ревизия</th><th>Изменён</th><th>Автор</th><th>Пунктов</th><th>Контр. сумма</th></tr>${d.docs.map(x => `<tr><td>${esc(x.title)}</td><td>${esc(x.unit)}</td><td>${esc(x.scope)}</td><td>${x.revision}</td><td>${x.modified}</td><td>${esc(x.author)}</td><td>${x.chunks}</td><td><code>${x.sha256}</code></td></tr>`).join("")}</table>`;
}

// ---------- служба качества
let QTAB = "tickets";
async function loadQuality(tab) {
  QTAB = tab || QTAB;
  const box = $("#qualityBox");
  const tabs = `<div class="tabs2">${[["tickets", "Обращения"], ["mails", "Почта (демо-ящик)"], ["faq", "База разъяснений"]].map(([k, t]) => `<button data-q="${k}" class="${QTAB === k ? "active" : ""}">${t}</button>`).join("")}<span style="flex:1"></span><button id="reidx">Переиндексировать регламенты</button></div>`;
  let body = "";
  if (QTAB === "tickets") {
    const t = await api("/api/quality/tickets");
    body = `<h2>Обращения из чата</h2><p class="muted">Письма уходят на адрес службы качества. Ниже — имитация ответного письма: ответ разбирается ботом и пополняет базу знаний. В боевой настройке ответы приходят в почтовый ящик (IMAP) и разбираются автоматически.</p>` +
      (t.length ? t.map(x => `<div class="mail"><b>${esc(x.subject)}</b> <span class="badge ${x.status}">${x.status === "open" ? "ждёт ответа" : "отвечено"}</span><div class="muted small">${new Date(x.ts * 1000).toLocaleString()} · от ${esc(x.user)} · ${esc(x.reason)}</div>
      <pre>${esc(x.question)}</pre>${x.status === "open" ? `<textarea class="reply" id="rep${x.id}" placeholder="Ответ службы качества (как в письме)…"></textarea><div style="margin-top:6px"><button class="btn" data-rep="${x.id}">Ответить (имитация письма)</button></div>` : `<div><b>Ответ:</b> ${esc(x.answer)}</div>`}</div>`).join("") : `<p class="muted">Обращений пока нет.</p>`);
  } else if (QTAB === "mails") {
    const m = await api("/api/quality/mails");
    body = `<h2>Почта службы качества</h2>` + (m.length ? m.map(x => `<div class="mail"><b>${x.direction === "out" ? "→ исходящее" : "← входящее"}</b> ${esc(x.subject)} <span class="muted small">${new Date(x.ts * 1000).toLocaleString()} · ${x.direction === "out" ? "кому: " + esc(x.recipients) + (x.cc ? ", копия: " + esc(x.cc) : "") : "от: " + esc(x.sender)} · ${esc(x.delivered)}</span><pre>${esc(x.body)}</pre></div>`).join("") : `<p class="muted">Писем пока нет.</p>`);
  } else {
    const f = await api("/api/quality/faq");
    body = `<h2>База подтверждённых разъяснений</h2><p class="muted">Сюда бот добавляет ответы службы качества. Разъяснение, связанное с изменившимся регламентом, помечается «на переподтверждение» и не используется в ответах, пока вы его не подтвердите.</p>` +
      (f.length ? `<table><tr><th>Дата</th><th>Вопрос</th><th>Ответ</th><th>Подразд.</th><th>Исп.</th><th>Статус</th><th></th></tr>${f.map(x => `<tr><td>${x.date}</td><td>${esc(x.question)}</td><td><textarea class="reply" data-fa="${x.id}">${esc(x.answer)}</textarea></td><td>${esc(x.unit || "все")}</td><td>${x.uses}</td><td><span class="badge ${x.status}">${x.status}</span><div class="muted small">${esc(x.note || "")}</div></td>
      <td><button class="btn sec" data-fs="${x.id}">Сохранить</button> <button class="btn sec" data-fst="${x.id}:${x.status === "active" ? "disabled" : "active"}">${x.status === "active" ? "Отключить" : "Подтвердить"}</button> <button class="btn sec" data-fp="${x.id}">Предложить обновить регламент</button></td></tr>`).join("")}</table>` : `<p class="muted">Разъяснений пока нет.</p>`);
  }
  box.innerHTML = tabs + body;
  $$("[data-q]", box).forEach(b => b.onclick = () => loadQuality(b.dataset.q));
  $("#reidx", box).onclick = async () => { const r = await post("/api/quality/reindex"); alert(`Готово: ${r.chunks} фрагментов, на переподтверждение: ${r.faq_to_review}`); loadQuality(); };
  $$("[data-rep]", box).forEach(b => b.onclick = async () => {
    const id = b.dataset.rep, txt = $("#rep" + id).value.trim(); if (!txt) return; b.disabled = true; b.textContent = "Бот разбирает ответ…";
    const r = await post("/api/quality/reply", { ticket_id: +id, body: txt });
    alert(r.final ? "Ответ добавлен в базу знаний:\n" + r.answer : (r.message || "Не удалось"));
    loadQuality();
  });
  $$("[data-fs]", box).forEach(b => b.onclick = async () => { await post("/api/quality/faq", { id: +b.dataset.fs, answer: $(`[data-fa="${b.dataset.fs}"]`).value }); b.textContent = "Сохранено"; });
  $$("[data-fst]", box).forEach(b => b.onclick = async () => { const [id, st] = b.dataset.fst.split(":"); await post("/api/quality/faq", { id: +id, status: st }); loadQuality(); });
  $$("[data-fp]", box).forEach(b => b.onclick = async () => { await post("/api/quality/propose", { id: +b.dataset.fp }); alert("Письмо с предложением отправлено службе качества"); });
}

// ---------- аналитика
async function loadAnalytics() {
  const a = await api("/api/quality/analytics?days=30");
  const st = { answer: "Ответ найден", partial: "Частичный ответ", clarify: "Уточнение", escalated: "В службу качества", offtopic: "Вне регламентов", task: "Не задача бота", smalltalk: "Приветствие", error: "Ошибка" };
  const mx = Math.max(1, ...Object.values(a.by_status));
  const bars = Object.entries(a.by_status).map(([k, v]) => `<tr><td>${st[k] || k}</td><td style="width:60%"><div class="bar" style="width:${v / mx * 100}%"></div></td><td>${v}</td></tr>`).join("");
  const tbl = (rows, cols, empty = "нет данных") => rows.length ? `<table><tr>${cols.map(c => `<th>${c[0]}</th>`).join("")}</tr>${rows.map(r => `<tr>${cols.map(c => `<td>${c[1](r)}</td>`).join("")}</tr>`).join("")}</table>` : `<p class="muted">${empty}</p>`;
  $("#analyticsBox").innerHTML = `<h2>Аналитика поиска (за ${a.days} дн.)</h2>
  <div class="grid">
    <div class="kpi">Запросов<b>${a.total}</b></div>
    <div class="kpi">Найден ответ<b>${Math.round(a.answered_share * 100)}%</b></div>
    <div class="kpi">Ушло в службу качества<b>${Math.round(a.escalated_share * 100)}%</b></div>
    <div class="kpi">Среднее время ответа<b>${a.avg_latency} с</b></div>
    <div class="kpi">Стоимость запроса (вычисления)<b>≈ ${a.avg_cost_rub} ₽</b></div>
    <div class="kpi">Полезно / не полезно<b>${a.feedback.up} / ${a.feedback.down}</b></div>
    <div class="kpi">Разъяснений в базе<b>${a.faq_active}</b><span class="small muted">на переподтверждении: ${a.faq_review}</span></div>
    <div class="kpi">Токены (вх./исх.)<b class="small">${a.prompt_tokens} / ${a.completion_tokens}</b></div>
  </div>
  <h3>Результаты запросов</h3><table>${bars || "<tr><td class='muted'>нет данных</td></tr>"}</table>
  <h3>Вопросы без ответа в регламентах (кластеры повторов)</h3>${tbl(a.unanswered_clusters, [["Вопрос", r => esc(r.question)], ["Раз", r => r.count], ["Сотрудников", r => r.users]], "Таких вопросов пока нет")}
  <h3>Часто повторяющиеся вопросы</h3>${tbl(a.repeated, [["Вопрос", r => esc(r.question)], ["Раз", r => r.count], ["Сотрудников", r => r.users], ["В службу качества", r => r.escalated]], "Повторов пока нет")}
  <h3>Кандидаты на включение в регламент</h3><p class="muted small">Разъяснения, которые использовались ${"≥"} порога раз: вопрос регулярный, а в регламенте его нет.</p>${tbl(a.faq_candidates_for_regulation, [["Вопрос", r => esc(r.question)], ["Использований", r => r.uses], ["Подразделение", r => esc(r.unit || "все")]], "Пока нет")}
  <h3>Востребованность регламентов</h3>${tbl(a.docs, [["Документ", r => esc(r.title)], ["Подразделение", r => esc(r.unit)], ["Ревизия", r => r.revision], ["Изменён", r => r.modified], ["Обращений", r => r.requests]])}
  <h3>Самые востребованные пункты</h3>${tbl(a.top_sections, [["Пункт", r => esc(r.citation)], ["Раз", r => r.count]])}
  <h3>Проблемные места (рядом с ними бот не смог ответить)</h3>${tbl(a.problem_sections, [["Пункт", r => esc(r.citation)], ["Раз", r => r.count]])}
  <h3>Последние обращения без ответа</h3>${tbl(a.unanswered_recent, [["Когда", r => r.ts], ["Вопрос", r => esc(r.question)], ["Причина", r => esc(r.reason)]])}`;
}

init();
