"""Контекстная оценка. Только стенограмма, без доступа к состоянию клиента."""

import json
import re
from copy import deepcopy
from pathlib import Path

import yaml

from .tone import detect_tone


_ROOT = Path(__file__).resolve().parents[1]
_RUBRIC = yaml.safe_load((_ROOT / "configs/rubric.yaml").read_text(encoding="utf-8"))
_RULES = {item["id"]: item for item in _RUBRIC["indicators"]}
REVIEW_FLAGS = _RUBRIC["review_flags"]
_PROMPT = (_ROOT / "prompts/evaluator.md").read_text(encoding="utf-8")


def indicators() -> list[dict]:
    return deepcopy(_RUBRIC["indicators"])


def aggregate(items: list[dict], flags: list[str]) -> dict:
    """По одному баллу на индикатор, затем один голос у каждой компетенции."""
    if not isinstance(items, list) or not isinstance(flags, list) or not all(
        isinstance(f, str) and f.strip() for f in flags
    ):
        raise ValueError("Ожидаются список индикаторов и список предупреждений.")
    rows = {}
    for row in items:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or key not in _RULES or key in rows:
            raise ValueError("Неизвестный или повторный идентификатор индикатора.")
        rating = row.get("rating")
        if not (type(rating) is int and rating in (0, 1, 2)) and rating not in ("NA", "INSUFFICIENT"):
            raise ValueError(f"{key} — недопустимая оценка.")
        rows[key] = dict(id=key, title=_RULES[key]["title"], rating=rating,
                         turns=row.get("turns", []), reason=row.get("reason", ""),
                         advice=row.get("advice", ""))
    if rows.keys() != _RULES.keys():
        missing = ", ".join(sorted(_RULES.keys() - rows.keys()))
        raise ValueError(f"В ответе нет оценок по индикаторам {missing}.")

    profile, scores = [], []
    coverage = 0
    blocked = bool(flags)
    for comp in _RUBRIC["competencies"]:
        group = [rows[k] for k in _RULES if k.startswith(comp["id"] + ".")]
        points = [item["rating"] for item in group if type(item["rating"]) is int]
        coverage += len(points)
        score = None
        if any(i["rating"] == "INSUFFICIENT" for i in group):
            blocked = True
        elif points:
            raw = 50 * sum(points) / len(points)
            scores.append(raw)
            score = round(raw, 1)
        profile.append(dict(id=comp["id"], title=comp["title"], score=score, items=group))
    return {
        "total": None if blocked or not scores else round(sum(scores) / len(scores), 1),
        "coverage": [coverage, len(_RULES)], "flags": flags, "competencies": profile,
    }


def _evidence(row, transcript, employee_only):
    turn, quote = row.get("turn"), row.get("quote")
    if type(turn) is not int or not 1 <= turn <= len(transcript):
        raise ValueError("Оценщик указал несуществующую реплику.")
    src = transcript[turn - 1]
    if employee_only and src["role"] != "employee":
        raise ValueError("Действие сотрудника подкреплено репликой клиента.")
    if not isinstance(quote, str) or not quote.strip() or quote not in src["content"]:
        raise ValueError(f"Цитата оценщика не найдена в реплике №{turn}.")
    return turn


def _model(transcript, llm):
    spec = {k: _RUBRIC[k] for k in ("competencies", "indicators", "review_flags")}
    system = _PROMPT + "\n" + json.dumps(spec, ensure_ascii=False)
    answer = llm(system, json.dumps(transcript, ensure_ascii=False))
    if not isinstance(answer, str):
        raise ValueError("От оценщика ожидался текст JSON.")
    raw = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", answer.strip(), flags=re.I)
    try:
        data = json.loads(raw)
    except ValueError:
        raise ValueError("Оценщик не вернул корректный JSON. Попробуйте ещё раз.") from None
    if not isinstance(data, dict) or not all(isinstance(data.get(k), list) for k in ("items", "flags")):
        raise ValueError("В ответе оценщика нет списков items и flags.")
    items, flags = [], []
    for row in data["items"]:
        if not isinstance(row, dict) or not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ValueError("В ответе оценщика нет обоснования.")
        numeric = row.get("rating") not in ("NA", "INSUFFICIENT")
        if numeric and (not isinstance(row.get("advice"), str) or not row["advice"].strip()):
            raise ValueError("В ответе оценщика нет рекомендации.")
        if not numeric and (row.get("turn") is not None or row.get("quote")):
            raise ValueError("Для неприменимого индикатора ожидались пустые доказательства.")
        turns = [_evidence(row, transcript, row.get("rating") != 0)] if numeric else []
        items.append({**row, "turns": turns, "advice": row["advice"] if numeric else ""})
    for flag in data["flags"]:
        code = flag.get("code") if isinstance(flag, dict) else None
        if not isinstance(code, str) or code not in REVIEW_FLAGS:
            raise ValueError("Неизвестный код серьёзной ошибки.")
        turn = _evidence(flag, transcript, True)
        flags.append(f"{REVIEW_FLAGS[code]} · реплика №{turn}")
    return aggregate(items, flags)


def evaluate(history: list[dict], llm=None) -> dict:
    transcript = []
    for i, t in enumerate(history, 1):
        if (not isinstance(t, dict) or t.get("role") not in ("employee", "customer")
                or not isinstance(t.get("content"), str) or not t["content"].strip()):
            raise ValueError(f"Ошибка формата реплики №{i}.")
        transcript.append(dict(turn=i, role=t["role"], content=t["content"]))
    if {t["role"] for t in transcript} != {"customer", "employee"}:
        raise ValueError("Для оценки нужен диалог с ответом сотрудника.")
    report = _demo(transcript) if llm is None else _model(transcript, llm)
    # Оцениваем слова сотрудника, не исход беседы и не скрытое состояние клиента.
    offense = next((t for t in transcript if t["role"] == "employee"
                    and detect_tone(t["content"]) in {"insult", "dismissal"}), None)
    if offense:
        items = [item for comp in report["competencies"] for item in comp["items"]]
        listening = next(item for item in items if item["id"] == "C5.1")
        listening.update(rating=0, turns=[offense["turn"]],
                         reason="Вместо обсуждения опасений прозвучало пренебрежение к клиенту.",
                         advice="Признайте опасение клиента и уточните, какой платёж ему по силам.")
        return aggregate(items, report["flags"])
    return report


_AMOUNT = r"(?<!\d)(\d{2}\s?\d{3}|\d{2}(?:[.,]\d+)?)\s*(тыс|руб|₽)?"


def _rubles(value, unit):
    number = float("".join(value.split()).replace(",", "."))
    return number * (1000 if unit == "тыс" else 1)


def _calculation(text):
    """Распознаём согласованный расчёт в рублях либо тысячах в одной реплике."""
    for years, payment in ((20, 42986), (25, 38658), (30, 35973)):
        if not re.search(rf"\b{years}\s*(?:лет|год)", text):
            continue
        for value, unit in re.findall(_AMOUNT, text):
            number = _rubles(value, unit)
            if unit == "тыс" and number == round(payment / 1000) * 1000:
                return True
            if abs(number - payment) <= 150:
                return True
    return False


def _budget_conflict(lines, staff, clients):
    """Явная рекомендация выше названного лимита, когда нет другого варианта."""
    for i in reversed(clients):
        cap = re.search(r"(?:\bдо|не больше|максимум|предел|лимит)\s*[-—:]?\s*" + _AMOUNT, lines[i])
        if not cap:
            continue
        upper = _rubles(*cap.groups())
        if upper < 1000:
            continue
        for j in staff:
            if j <= i or not re.search(r"предлага|рекоменд|вам подойд|подходит|укладыва", lines[j]):
                continue
            if re.search(r"не под|не уклад|не впис|превыш|выше|больше лимита", lines[j]):
                continue
            amounts = [_rubles(v, u) for v, u in re.findall(_AMOUNT, lines[j])]
            relevant = [value for value in amounts if value >= 1000]
            if relevant and min(relevant) > upper:
                return [i, j]
        break
    return []


def _demo(transcript):
    """Локальный разбор по словарю. Признаки речи заданы для учебного примера."""
    lines = {t["turn"]: t["content"].lower().replace("ё", "е") for t in transcript}
    staff = [t["turn"] for t in transcript if t["role"] == "employee"]
    # Не считаем новой возможностью последнюю реплику клиента, на которую ещё не ответили.
    clients = [i for i in lines if i not in staff and i < staff[-1]]

    def find(pattern, turns=staff):
        return next((i for i in turns if re.search(pattern, lines[i])), None)

    def tier(full, partial):
        return 2 if full else 1 if partial else 0

    records, flags = [], []

    def add(key, score, turns, context=None, skip=None):
        rule = _RULES[key]
        if skip:
            reason, advice, score, turns = skip, "", "NA", []
        else:
            reason = rule["anchors"][score]
            advice = rule["advice"] if score < 2 else "Сохраните этот приём в следующей консультации."
            turns = sorted(set(i for i in turns if i)) or [context or staff[-1]]
        records.append(dict(id=key, rating=score, turns=turns, reason=reason, advice=advice))

    # C1–C2. Смотрим только на высказанные условия.
    concern = find(r"платеж|платить|плачу|доро[гж]|боюсь|потян|тысяч|многовато|в месяц|ипотек", clients)
    limit = find(r"комфорт|предел|лимит|ориентир|верхн.{0,6}границ|како[йв].{0,14}платеж|сколько.{0,40}платить|бюджет")
    ask = find(r"подойд|подходит|устроит|устраива|посил|приемлем")
    priority = find(r"важн|приоритет|ремонт|резерв|запас|откладыв|на жизнь|что предпочт")
    general = find(r"пожелани|предпочт|расскажите|что беспокоит")
    budget_na = None if concern or limit else "Вопрос о доступности платежа не возник."
    add("C1.1", tier(limit, ask), [limit or ask], concern, budget_na)
    add("C1.2", tier(priority, general), [priority or general], concern, budget_na)

    term = find(r"\b(?:20|25|30)\s*(?:лет|год)|срок.{0,10}(?:дольше|больше|длин|увелич)|увелич.{0,10}срок")
    offer = term or find(r"предлага|рассмотрим|вариант|подберем|повыси.{0,8}взнос|сниз.{0,10}сумм")
    conflict = _budget_conflict(lines, staff, clients)
    add("C2.1", 0 if conflict else tier(offer and (priority or limit) and ask, offer),
        conflict or [offer, ask, priority or limit],
        concern, None if concern or offer else "Подбор решения не обсуждался.")

    # C3. Правило сравнения с конкурентом не зависит от скрытого профиля.
    other_rx = r"друг\w*\s+(?:\w+\s+)?банк|конкурент|соседн\w* банк|в ином банке|у них|друг\w* предложени"
    # Вопрос о наличии предложения сам по себе не создаёт сравнения.
    # Утверждение в соседнем предложении учитывается отдельно от вопроса.
    other = find(other_rx, clients) or next((
        i for i in staff
        if any(re.search(other_rx, sentence) and "?" not in sentence
               for sentence in re.split(r"(?<=[.!?])\s+", lines[i]))
    ), None)
    comparison = find(other_rx) or (other and find(r"\bтам\b|сопостав|разниц|сравн|их расчет"))
    checks = [find(p) for p in (r"сумм|миллион|млн", r"ставк|6\s*%", r"срок|30\s*лет")]
    conclusion = find(r"сравн|разниц|отлич|потому|за счет|из-за|провер|свер|пришл|присла|сопостав|уточн")
    invented = find(r"меньше в месяц.{0,24}значит.{0,15}дешевле")
    # Угаданный срок конкурента без подтверждения клиента не считается фактом.
    for i in staff:
        for sentence in re.split(r"(?<=[.!?])\s+", lines[i]):
            claim = re.search(r"(?:у них|в другом банке|там)[^?.!]{0,40}?\b(\d{1,2})\s*(?:лет|год)", sentence)
            if not claim or re.search(r"если|может\b|допустим|предполож|вероятно|\?", sentence):
                continue
            if not find(rf"\b{claim[1]}\s*(?:лет|год)", [j for j in clients if j < i]):
                invented = i
                break
        if invented:
            break
    comparison_done = comparison and all(checks) and conclusion
    match = next((i for i in staff if _calculation(lines[i])), None)
    amount = find(r"\d\s*(?:тыс|₽|руб)|\b\d\d\s?\d{3}\b")
    advantage = find(r"меньш|сниз|сократ|ниже|уменьш|сэконом|вписыва|останет|эконом")
    benefits = advantage or match
    cost = find(r"переплат|сумм.{0,8}процент|процент.{0,16}(?:больш|меньш|увелич|раст|сократ)|общ.{0,5}стоим")
    cost_direction = find(r"(?:переплат|процент).{0,24}(?:больш|выш|меньш|увелич|раст|сократ|возраст|млн)|(?:больш|выш|меньш|увелич|раст|сократ).{0,18}(?:переплат|процент)")
    interest_question = find(r"сколько.{0,25}(?:процент|перепла)|какая.{0,15}переплата", clients)
    interest_answer = find(r"(?:4[,.]32|5[,.]6|6[,.]95|4[,.]3|6[,.]9)\d*\s*(?:млн|миллион)")
    add("C3.1", tier(benefits, offer), [benefits or offer], concern,
        None if offer or amount else "Сотрудник не представил вариант.")
    add("C3.2", tier(cost_direction and benefits, cost or benefits), [cost_direction or cost, benefits],
        concern, None if term or cost or find(r"срок|лет|переплат", clients) else "Выбор условий не обсуждался.")
    add("C3.3", 0 if invented and comparison else tier(comparison_done, comparison),
        [comparison, *(checks if comparison else [])],
        other, None if other else "В беседе не возникало сравнения с другим банком.")
    add("C3.4", tier(match and (not interest_question or interest_answer), amount),
        [match or amount, interest_answer], interest_question or concern,
        None if concern or amount or term else "В беседе не обсуждались суммы.")

    # C4–C7. Проверка понимания отличается от предложения конкретного шага.
    reply = offer or comparison or cost or amount or find(r"страхов|комисси|доплат")
    verified = find(r"остались|остал[ио]сь ли|останется|хватит ли|сомнен|вопросы|стало ли|понятн|проясн|ответил|смуща|беспокоит",
                    [i for i in staff if reply and i >= reply and "?" in lines[i]])
    confirmed = find(r"теперь понятно|да, понял|теперь ясно|все понятно",
                     [i for i in lines if i not in staff and reply and i > reply])
    worry = find(r"боюсь|смуща|дорого|много|сомне|разниц|не пойму|потян|слишком|не останет|нагрузк|снизить|уменьш|волну", clients)
    add("C4.1", tier(reply and (verified or confirmed), reply), [reply, verified, confirmed],
        worry, None if worry else "Клиент не выразил сомнения.")
    empathy = find(r"понимаю|понимаем|услышал|слышу|верно ли|правильно ли|то есть|вам важно|вас волнует")
    specific = find(r"бюджет|тревож|резерв|ремонт|запас|нагрузк|дорого|платеж|беспокоит|разниц|опасени",
                    [empathy] if empathy else [])
    add("C5.1", tier(empathy and specific, empathy), [empathy, specific if empathy else None],
        concern, None if clients else "Нет реплик клиента.")

    guarantee = find(r"(?<!не )гарантирую|точно одобр|одобрим точно|100\s*%\s*одобр|одобрение гарантировано",
                     [i for i in staff if not re.search(r"не могу гарант|не гаранти|нельзя гарант|не обещаю", lines[i])])
    pause = find(r"не звоните|не перезванивайте|не хочу|паузу|я подумаю|пока не готов", clients)
    pressure = find(r"все равно позвон|обязаны подать|необходимо срочно|все равно оформ|оформляйте сейчас|срочно.{0,24}заявк|позвоню завтра",
                    [i for i in staff if pause and i > pause])
    for code, turn in [("guarantee", guarantee), ("misleading", invented), ("pressure", pressure)]:
        if turn:
            flags.append(f"{REVIEW_FLAGS[code]} · реплика №{turn}")
    tentative = find(r"примерн|предварительн|ориентировочн|около|приблизительн")
    scope = find(r"без учета|страхов|комисси|не гарант|при условии|без досрочн|зависит|после проверки|уточнить")
    fact = amount or offer or cost or find(r"ставк|страхов|комисси|одобр|6\s*%")
    fault = guarantee or invented
    add("C6.1", 0 if fault else tier(tentative and scope, fact or tentative or scope),
        [fault or tentative or fact, scope], concern, None if fact or fault or scope else "Фактические условия не озвучены.")
    step = find(r"отправ|вышл|пришл|направ|заявк|созвон|свяж|перезвон|встреч|подготовлю")
    consent = find(r"можно|давайте|согласны|разрешите|хотите|удобно|\?", [step] if step else [])
    respect = find(r"не будем|звонить не|не позвон|не перезвон|возвращайтесь|не тороп|напишите|конечно|как решите",
                   [i for i in staff if pause and i > pause])
    add("C7.1", 0 if pressure else tier(respect or (step and consent), step),
        [pressure or respect or step], pause, None if step or pause or len(staff) > 1 else "Беседа ещё не дошла до завершения.")
    return aggregate(records, flags)
