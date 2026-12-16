"use strict";

// All model and transcript data is placed in text nodes, never interpreted as HTML.
const $ = id => document.getElementById(id);
function node(tag, className = "", text = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}
const narrow = matchMedia("(max-width: 850px)");
const config = { personas: {}, max_turns: 12 };
let session = null;
let profile = { persona: "anxious", compare: true };
let summary = null;
let preview = null;
let current = "practice";
let pending = false;
let retry = null;

async function request(path, payload) {
  const options = payload === undefined ? {cache: "no-store"} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  };
  let response;
  try {
    response = await fetch("/api/" + path, options);
  } catch {
    throw new Error("Сервер недоступен. Проверьте, что тренажёр запущен.");
  }
  const result = await response.json().catch(() => null);
  if (!response.ok || !result || result.error) {
    throw new Error(result?.error || "Не удалось выполнить запрос. Код " + response.status);
  }
  return result;
}

function turns() {
  return session?.history.filter(entry => entry.role === "employee").length || 0;
}

function updateControls() {
  const blocked = pending || !session || session.done || !!summary;
  $("message").disabled = !!(!session || session.done || summary);
  $("message").readOnly = pending;
  $("send").disabled = blocked || !$("message").value.trim();
  $("finish").disabled = pending || !turns() || !!summary;
  $("change").disabled = pending || !Object.keys(config.personas).length;
  for (const id of ["retry", "example-nav", "practice-nav", "preview", "with", "without", "next", "download"]) {
    $(id).disabled = pending;
  }
}

function notifyError(message) {
  $("error").textContent = message;
  $("alert").hidden = false;
  $("retry").hidden = !retry;
  $("alert").scrollIntoView({block: "nearest"});
}

async function run(label, action, repeat) {
  if (pending) return;
  pending = true;
  retry = null;
  $("alert").hidden = true;
  $("busy").textContent = label;
  $("busy").hidden = false;
  updateControls();
  try {
    await action();
  } catch (error) {
    retry = repeat;
    notifyError(error.message);
  } finally {
    pending = false;
    $("busy").hidden = true;
    updateControls();
  }
}

function setView(mode) {
  current = mode;
  $("alert").hidden = true;
  $("workspace").hidden = mode !== "practice";
  $("report").hidden = mode === "practice";
  $("practice-nav").textContent = summary ? "Мой разбор" : "Тренировка";
  for (const id of ["practice-nav","example-nav"]) $(id).removeAttribute("aria-current");
  $(mode === "preview" ? "example-nav" : "practice-nav").setAttribute("aria-current", "page");
  window.scrollTo(0, 0);
}

function bubble(entry) {
  const speaker = entry.role === "employee" ? "employee" : "customer";
  const item = node("div", "msg " + speaker);
  item.append(node("span", "sr", speaker === "employee" ? "Вы. " : "Клиент. "), entry.content);
  return item;
}

function drawChat() {
  const log = $("messages");
  log.replaceChildren(...session.history.map(bubble));
  log.scrollTop = log.scrollHeight;
  $("scenario").textContent = config.personas[profile.persona] +
    (profile.compare ? " · Сравнивает банки" : " · Без сравнения банков");
  $("counter").textContent = turns() + " / " + config.max_turns;
  $("counter").setAttribute("aria-label", "Ответов сотрудника " + turns() + " из " + config.max_turns);
  $("counter").title = "Число ваших ответов";
  $("composer").hidden = session.done;
  const notices = [];
  if (session.fallback) notices.push("Ответ модели не прошёл проверку. Последнюю реплику клиента сформировали по правилам сценария.");
  if (session.done) notices.push("Диалог завершён. Можно перейти к разбору.");
  $("chat-status").hidden = !notices.length;
  $("chat-status").textContent = notices.join(" ");
  $("hint").textContent = session.done ? "Ответы сохранены до начала новой попытки" :
    "Enter — отправить, Shift + Enter — новая строка";
  $("finish").textContent = session.done ? "Получить разбор" : "Завершить и оценить";
  $("finish").className = session.done ? "btn red" : "finish";
}

async function openSession(options) {
  const result = await request("start", options);
  session = result;
  profile = options;
  summary = null;
  $("message").value = "";
  $("message").style.height = "";
  setView("practice");
  drawChat();
}

function start(options) {
  run("Готовим диалог…", () => openSession(options), () => start(options));
}

function boot() {
  run("Готовим диалог…", async () => {
    Object.assign(config, await request("config"));
    $("provider").textContent = config.provider;
    $("active-provider").textContent = config.provider;
    $("persona").replaceChildren(...Object.entries(config.personas).map(([id,title]) => new Option(title,id)));
    await openSession(profile);
  }, boot);
}

function send(event) {
  event.preventDefault();
  const field = $("message");
  const text = field.value.trim();
  if (!text || $("send").disabled) return;
  const log = $("messages");
  const provisional = bubble({role: "employee", content: text});
  provisional.classList.add("pending");
  log.append(provisional);
  log.scrollTop = log.scrollHeight;
  run("Клиент отвечает…", async () => {
    try {
      session = await request("message", {id: session.id, text});
      field.value = "";
      field.style.height = "";
    } finally {
      drawChat();
    }
  }).then(() => {
    if (!session.done && $("alert").hidden) field.focus();
  });
}

function quote(entry, turn) {
  const staff = entry.role === "employee";
  const block = node("blockquote", staff ? "employee" : "customer");
  block.append(node("small", "", "№ " + turn + " · " + (staff ? "Сотрудник" : "Клиент")), entry.content);
  return block;
}
function percent(n, missing = "—") {
  return n == null ? missing : n.toLocaleString("ru-RU", {maximumFractionDigits: 1}) + "%";
}
function drawItem(item, history, compact) {
  const section = node("article", "item");
  const head = node("div", "item-head");
  const numeric = typeof item.rating === "number";
  const label = numeric ? item.rating + " / 2" :
    item.rating === "NA" ? "Не применимо" : "Недостаточно данных";
  head.append(node("span", "code", item.id), node("h3", "", item.title),
    node("span", "rating" + (numeric && item.rating < 2 ? " low" : ""), label));
  const reason = node("p", "", item.reason);
  section.append(head, reason);
  if (compact && item.turns.length) {
    reason.append(node("small", "", "  ·  Реплика № " + item.turns.join(", ")));
  } else {
    for (const turn of item.turns) {
      if (history[turn - 1]) section.append(quote(history[turn - 1], turn));
    }
  }
  if (item.advice && (!compact || item.rating !== 2)) {
    const tip = node("p", "advice");
    const prefix = item.rating === 2 ? "Стоит повторить. " : "На следующей попытке. ";
    tip.append(node("b", "", prefix), item.advice);
    section.append(tip);
  }
  return section;
}

function showSkill(data, skill, jump = false) {
  for (const button of $("skills").children) {
    button.setAttribute("aria-pressed", String(button.dataset.key === skill.id));
  }
  const detail = $("detail");
  const compact = data === preview && data.history.length === 2;
  detail.classList.toggle("compact",compact);
  const rated = skill.items.filter(item => typeof item.rating === "number");
  const total = rated.reduce((n, item) => n + item.rating, 0);
  const line = rated.length ? total + " из " + rated.length * 2 + " баллов по оценённым индикаторам" :
    "Нет оценённых индикаторов";
  detail.replaceChildren(
    node("h2", "", skill.id + " · " + skill.title),
    node("p", "muted", line + " · " + percent(skill.score, "без итоговой оценки")),
    ...(compact ? data.history.map((entry,i) => quote(entry, i + 1)) : []),
    ...skill.items.map(item => drawItem(item, data.history, compact))
  );
  if (jump && narrow.matches) detail.scrollIntoView({block:"start"});
}

function drawReport(data, example) {
  const {report, history} = data;
  const skills = report.competencies;
  const c3 = skills.find(skill => skill.id === "C3");
  $("report-title").textContent = example ? "Разбор примера" : "Разбор консультации";
  $("report-sub").textContent = (example || data.demo ? "Демонстрационная оценка по правилам" : config.provider) +
    " · Реплик в диалоге — " + history.length;
  $("variants").hidden = !example;
  $("next").textContent = example ? (summary ? "К моему разбору" : "К тренировке") : "Новый диалог";
  if (example) {
    $("with").setAttribute("aria-pressed", String(data.compare));
    $("without").setAttribute("aria-pressed", String(!data.compare));
    $("insight").textContent = "Аргументация · " + percent(c3.score) + ". " + (data.compare ?
      "Клиент сравнил банки. В разбор входит ответ на вопрос о разнице платежей." :
      "Клиент не сравнивал банки. Этот индикатор исключён из расчёта.");
  }
  $("score").textContent = percent(report.total, "Нет итога");
  $("coverage").textContent = report.coverage.join(" / ");
  $("flags").hidden = !report.flags.length;
  $("flags").replaceChildren(node("strong", "", "Требуется проверка эксперта"),
    ...report.flags.map(flag => node("p", "", flag)));
  $("history").replaceChildren(...history.map((entry,i) => quote(entry, i + 1)));
  $("transcript").hidden = example && history.length === 2;
  $("transcript").open = false;
  $("skills").replaceChildren(...skills.map(skill => {
    const button = node("button", "skill");
    button.dataset.key = skill.id;
    button.setAttribute("aria-controls", "detail");
    button.append(node("span", "code", skill.id), node("span", "", skill.title),
      node("strong", "", percent(skill.score)));
    button.addEventListener("click", () => showSkill(data, skill, true));
    return button;
  }));
  const weakest = skills.filter(c => c.score != null).sort((a,b) => a.score - b.score)[0];
  showSkill(data, example ? c3 : weakest || skills[0]);
  setView(example ? "preview" : "summary");
}

function finish() {
  if (!session || !turns() || pending) return;
  run("Проверяем индикаторы…", async () => {
    summary = await request("finish", {id: session.id});
    drawReport(summary, false);
  }, finish);
}
function example(compare) {
  run("Загружаем пример…", async () => {
    preview = {...await request("example", {compare}), compare};
    drawReport(preview, true);
  }, () => example(compare));
}

function back() {
  if (summary) drawReport(summary, false);
  else if (!session) boot();
  else {
    setView("practice");
    drawChat();
  }
}
function settings() {
  $("persona").value = profile.persona;
  $("compare").checked = profile.compare;
  $("reset-note").textContent = summary ? "Сохраните разбор перед началом нового диалога. Предыдущий результат будет закрыт." :
    "Новая тренировка заменит текущий диалог.";
  $("settings").showModal();
}

$("practice-nav").onclick = back;
$("example-nav").onclick = () => example(preview?.compare ?? true);
$("preview").onclick = () => example(profile.compare);
$("with").onclick = () => example(true);
$("without").onclick = () => example(false);
$("retry").onclick = () => retry?.();
$("finish").onclick = finish;
$("change").onclick = settings;
$("next").onclick = () => current === "preview" ? back() : settings();
$("settings-form").onsubmit = event => {
  event.preventDefault();
  $("settings").close();
  start({persona:$("persona").value, compare:$("compare").checked});
};
$("model").onclick = () => $("connection").showModal();
for (const button of document.querySelectorAll(".close")) {
  button.onclick = () => button.closest("dialog").close();
}
$("composer").onsubmit = send;
$("message").oninput = event => {
  const field = event.target;
  field.style.height = "auto";
  field.style.height = Math.min(field.scrollHeight,130) + "px";
  updateControls();
};
$("message").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
};
$("download").onclick = () => {
  const isExample = current === "preview";
  const data = isExample ? preview : summary;
  const link = node("a");
  const file = new Blob([JSON.stringify(data, null, 2)], {type:"application/json;charset=utf-8"});
  link.href = URL.createObjectURL(file);
  link.download = (isExample ? "example-" + (data.compare ? "comparison" : "single") : "consultation") + ".json";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
narrow.addEventListener("change", () => { $("terms").open = !narrow.matches; });
$("terms").open = !narrow.matches;
boot();
