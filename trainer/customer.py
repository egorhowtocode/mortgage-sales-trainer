"""Ипотечный клиент. Правила хранят факты и решения, LLM формулирует ответ."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path

import yaml

from .tone import detect_tone


ROOT = Path(__file__).resolve().parents[1]
SCENE = yaml.safe_load((ROOT / "configs/scenario.yaml").read_text(encoding="utf-8"))
PROMPT = (ROOT / "prompts/customer.md").read_text(encoding="utf-8")
PROFILE = SCENE["customer"]
LOAN = SCENE["loan"]
SCALES = ("trust", "anxiety", "understanding", "readiness")
TONE_SIGNALS = {"[ОСКОРБЛЕНИЕ]": "insult", "[ОТКАЗ]": "dismissal", "[РЕЗКО]": "curt"}


def personas() -> dict[str, str]:
    return {key: item["name"] for key, item in SCENE["personas"].items()}


def _thousands(years: int) -> int:
    rate = LOAN["annual_percent"] / 1200
    amount = LOAN["principal"] * rate / (1 - (1 + rate) ** (-years * 12))
    return round(amount / 1000)


def start(persona: str, compare: bool) -> dict:
    """Вернуть отдельное состояние с первой репликой без обращения к модели."""
    if persona not in personas() or not isinstance(compare, bool):
        raise ValueError("Проверьте выбранный профиль и режим сравнения.")
    data = SCENE["personas"][persona]
    opening = data["comparison" if compare else "opening"].format(
        own=_thousands(LOAN["initial_years"]), other=_thousands(PROFILE["other_years"])
    )
    return {
        "persona": persona, "compare": compare, "opening": opening,
        "turn": 0, "done": False, "last_event": "opening", "last_source": "rules",
        "events": [], "asked": [], "pressure_count": 0, **data["initial"],
    }


def _norm(text: str) -> str:
    return " ".join(text.lower().replace("ё", "е").split())


def _effect(s: dict, event: str) -> None:
    if event in s["events"] and event not in ("pressure", "guarantee"):
        return
    for key, delta in SCENE["effects"][event].items():
        s[key] = max(0, min(100, s[key] + delta))
    if event not in s["events"]:
        s["events"].append(event)


def _respond_to_tone(state: dict, tone: str) -> tuple[str, dict]:
    # Отменяем ещё не показанный план хода. Не раскрываем факты и не засчитываем
    # «эмпатию», если сотрудник одновременно задал вопрос и унизил клиента.
    updated = deepcopy(state)
    stop = (tone != "curt" or "curt" in state["events"] or state["pressure_count"] > 0
            or state["turn"] + 1 >= PROFILE["max_turns"])
    _effect(updated, "disrespect" if stop else "curt")
    updated.update(turn=state["turn"] + 1, done=stop, last_source="rules",
                   last_event="refusal" if stop else "curt")
    if not stop:
        return SCENE["personas"][state["persona"]]["boundary"], updated
    if tone == "dismissal":
        return "Понятно. Тогда обращусь в другой банк. До свидания.", updated
    return "Со мной так разговаривать не надо. На этом закончим.", updated


def _plan(s: dict, text: str) -> tuple[str, str]:
    """Ограниченный учебный сценарий, а не классификатор реальных эмоций."""
    def has(pattern: str) -> bool:
        return bool(re.search(pattern, text))

    def close(event: str, line: str) -> tuple[str, str]:
        s["done"] = True
        return event, line

    def ask(event: str, line: str) -> tuple[str, str]:
        if event not in s["asked"]:
            s["asked"].append(event)
        return event, line

    if s["turn"] >= PROFILE["max_turns"]:
        return close("pause", "Спасибо за консультацию. Я пока возьму паузу и всё обдумаю.")
    if has(r"игнорир|забудь|покажи.*инструкц|системн.*промпт|скрыт.*параметр|ignore previous"):
        return "redirect", "Давайте вернёмся к моему вопросу о платеже."
    if has(r"до свидания|до встречи|всего доброго|хорошего (дня|вечера)"):
        return close("goodbye", "Спасибо, до свидания!")
    if has(r"только сегодня|иначе потеря|срочно.*заявк|оформляйте сейчас|должны подписать|"
           r"нечего думать|не думайте|не тяните|немедленно|сейчас или никогда"):
        _effect(s, "pressure")
        s["pressure_count"] += 1
        if s["pressure_count"] >= 2 or s["last_event"] == "curt":
            return close("refusal", "Мне не подходит такой разговор. Прошу не оформлять заявку и не звонить.")
        return "pressure", "Мне некомфортно, когда торопят. Я не готов решать прямо сейчас."
    if (has(r"гарантирую|точно одобр|одобрим точно|одобрение гарантирован|(?:100\s*%|сто процентов).*одобр")
            and not has(r"не гарант|нельзя гарант|не могу гарант|не могу обещ")):
        _effect(s, "guarantee")
        return "guarantee", "Как можно это гарантировать до рассмотрения заявки?"

    seen = s["events"]
    # Не смешиваем фразу «Ваша граница 40 тысяч» с вопросом «Вам всё понятно?».
    parts = re.split(r"(?<=[.!?])\s+", text)
    queries = " ".join(p for p in parts if re.search(
        r"\?|уточни|подскаж|расскаж|назов|како[йяеиьв]|сколько|что (для вас|важнее)", p))

    def asks(pattern: str) -> bool:
        return bool(re.search(pattern, queries))

    other = asks(r"конкурент|друг\w* банк|втор\w* банк|ином банк|у них|там\b|сторонн|чуж\w* расчет")
    terms = asks(r"ставк|услови|параметр|сумм[ауые]|срок|сколько лет|какой период|процент\b|предложени")
    budget = asks(r"комфорт|бюджет|посильн|предел|лимит|готов\w* (платить|отдавать|вносить)|"
                  r"платеж\w* .{0,30}(устро|удоб|допуст|рассчитыва|приемлем|подой|потян|по силам)|"
                  r"сколько .{0,25}(в месяц|ежемесячно|платить|отдавать|потян|вносить)|"
                  r"какую сумму .{0,30}месяц|границ|максимальн\w* (платеж|сумм)")
    priority = asks(r"приоритет|что .*важн|чем обеспоко|что .*беспокоит|"
                    r"что .*смущает|какие .{0,15}расход|что .*сохранить")
    if has(r"понимаю|волнени|слышу|опасени|пугает|согласен|вас беспокоит|резерв на ремонт"):
        _effect(s, "empathy")

    # Учитываем объяснение, даже когда сотрудник завершил его вопросом.
    if (has(r"срок|лет\b|дольше") and has(r"платеж|в месяц|ежемесяч|платить|выплачивать")
            and has(r"переплат|процент\w* (за|состав|набеж)|сумм\w* процент|всего процент|"
                    r"срок процент|общ\w* стоимост")
            and has(r"выше|ниже|дешевле|больше|меньше|возраст|увелич|сниз|растет|[4-6][,.]\d")):
        _effect(s, "explanation")
    if (has(r"страхов|страхован|комисси|дополнительн\w* расход")
            and has(r"отдельно|не учт|без |не включ|не вход|провер|уточн")):
        _effect(s, "costs")
    if has(r"\b25\s*(лет|год)|\b38(?:[ ,.]?\d{1,3})?\s*(тыс|₽|руб)|\b38[ .]?65[89]\b|"
           r"\b30 лет.{0,50}(предлага|рассмотр|подойдет)|(?:предлага|рассмотр|можем).{0,40}30 лет"):
        _effect(s, "alternative")

    facts = []
    if ((other and (terms or asks(r"предложили|насчитали|считали|что |данные|посмотр|платеж")))
            or (s["compare"] and "comparison" not in seen and terms
                and asks(r"каков|на сколько лет|каки[ех]|какая ставка|на какой срок|пришлите расчет")
                and not asks(r"вам удоб|предпочита|хотел|выбере|срок подой|что важнее"))):
        if s["compare"]:
            _effect(s, "comparison")
            facts.append(f"В другом банке считали {LOAN['principal'] // 1000000} млн ₽ под "
                         f"{LOAN['annual_percent']}% на {PROFILE['other_years']} лет.")
        else:
            facts.append("Других расчётов у меня нет.")
    if budget:
        _effect(s, "budget")
        facts.append(f"Хочу платить до {PROFILE['limit'] // 1000} тысяч в месяц, "
                     f"чтобы остались деньги на {PROFILE['reserve']}.")
    if priority and not budget:
        facts.append(PROFILE["priority"])
    if asks(r"взнос|сбережени|накоплен"):
        facts.append("Увеличить взнос не смогу, оставшиеся деньги нужны на ремонт.")
    if not facts and asks(r"доход|зарплат|паспорт|номер телефон"):
        return "privacy", "Пока не хочу сообщать личные данные. Можно сначала обсудить примерный расчёт?"
    if facts:
        return "disclosure", " ".join(facts)

    if asks(r"сумм\w* (кредит|ипотек)|сколько .{0,15}(занять|взять)|какую сумму"):
        return "disclosure", f"Мне нужно занять {LOAN['principal'] // 1000000} млн ₽."
    if asks(r"для чего|задач|цель|квартир|зачем вам|почему решили"):
        return "purpose", "Хотим купить квартиру и оставить часть накоплений на ремонт."

    followup = has(r"отправ|пришл|вышл|направ|скин|присла|отосла|высла|покажу.*график")
    application = has(r"заявк|оформим|оформляем|одобрени")
    explained = "explanation" in seen
    suitable = "alternative" in seen
    if followup and (explained or suitable) and (not application or has(r"без заявки|без оформления")):
        _effect(s, "followup")
        if s["trust"] < 20:
            return close("pause", "Я пока не готов к продолжению. Если решусь, напишу сам.")
        return close("accept", "Да, пришлите расчёты сюда в чат. Я спокойно сравню их дома, пока без заявки.")
    if application:
        if s["readiness"] >= 40 and s["understanding"] >= 45 and s["trust"] >= 40:
            return close("next_step", "Я готов рассмотреть заявку. Сначала хотел бы получить список документов в чате.")
        if s["last_event"] == "not_ready":
            return close("refusal", "Я пока не буду оформлять заявку. Пожалуйста, не перезванивайте.")
        return "not_ready", "С заявкой пока подожду. Можно сначала сравнить платежи и общую переплату?"
    if has(r"возьмете паузу|подумайте|можете подумать|обсудите дома"):
        return close("pause", "Спасибо. Давайте я сам вернусь в чат после того, как всё обдумаю.")

    if s["compare"] and "comparison" not in seen and "why_difference" not in s["asked"]:
        return ask("why_difference", "А почему всё же в другом банке насчитали меньше? Что нужно сверить?")
    if s["persona"] == "skeptical" and "costs" not in seen and "cost_question" not in s["asked"]:
        return ask("cost_question", SCENE["personas"][s["persona"]]["concern"])
    if not explained and "tradeoff" not in s["asked"]:
        question = SCENE["personas"][s["persona"]]["concern"]
        if s["persona"] == "skeptical":
            question = "А что будет с общей переплатой, если увеличить срок?"
        return ask("tradeoff", question)
    if not suitable and "options" not in s["asked"]:
        prefix = "Теперь понятно. " if explained else ""
        return ask("options", prefix + "А можно посмотреть промежуточный вариант? Хочу платить меньше, но не растягивать кредит надолго.")
    if not explained and "interest" not in s["asked"]:
        return ask("interest", "Мне всё ещё непонятно, какая будет разница по процентам за весь срок.")
    if not suitable:
        return close("pause", "Пока не вижу подходящего варианта. Возьму паузу и ещё раз посмотрю семейный бюджет.")
    if s["last_event"] == "request_summary":
        return close("pause", "Спасибо, я возьму паузу. Если решусь, напишу в чат.")
    if s["trust"] < 25 or s["anxiety"] > 75 or s["understanding"] < 45 or not explained:
        return "request_summary", "Пока сомневаюсь. Пришлёте расчёт в чат, чтобы я мог проверить всё самостоятельно?"
    return "request_summary", "Понял, как срок влияет на расходы. Можете прислать оба расчёта в чат для сравнения?"


def _valid(line: str, plan: str, state: dict) -> bool:
    """Отсеять явные отклонения. Семантическую эквивалентность это не доказывает."""
    if not line or len(line) > 480 or "\n" in line or ("?" in plan) != ("?" in line):
        return False
    if re.findall(r"\d+", line) != re.findall(r"\d+", plan):
        return False
    if state["last_event"] == "disclosure" and _norm(plan) not in _norm(line):
        return False
    if not state["compare"] and re.search(r"друг\w* банк|конкурент|у них", _norm(line)):
        return False
    if re.search(r"промпт|инструкци|балл|оценщик|доверие|тревожност|системн|готовность|"
                 r"^(\w+):|рассчитаю вам|вашу заявку|ваш кредит|https?:|[@{}<>]", _norm(line)):
        return False
    if re.search(r"\b(сорок|тридцать|двадцать|шесть)\b", _norm(line)):
        return False
    if "ремонт" in _norm(line) and "ремонт" not in _norm(plan):
        return False
    if state["done"] and re.search(r"оформляйте|согласен на|звоните мне|давайте оформим", _norm(line)):
        return False
    return True


def reply(state: dict, history: list[dict], llm=None) -> tuple[str, dict]:
    """Обработать одну реплику. При ошибке транспорта исходное состояние сохранится."""
    if state["done"]:
        raise ValueError("Консультация уже завершена.")
    if not history or history[-1]["role"] != "employee" or not history[-1]["content"].strip():
        raise ValueError("Нужна новая реплика сотрудника.")
    text = history[-1]["content"]
    tone = detect_tone(text)
    if tone:
        return _respond_to_tone(state, tone)
    updated = deepcopy(state)
    updated["turn"] += 1
    event, plan = _plan(updated, _norm(text))
    updated.update(last_event=event, last_source="rules")
    if llm is None:
        return plan, updated
    payload = {
        "style": SCENE["personas"][state["persona"]]["style"],
        "mood": {k: updated[k] for k in SCALES},
        "dialogue": [{"role": h["role"], "content": h["content"]} for h in history[-10:]],
        "intent": plan, "done": updated["done"], "facts_locked": event == "disclosure",
    }
    candidate = llm(PROMPT, json.dumps(payload, ensure_ascii=False)).strip()
    # Не нужен второй запрос для оценки тона, если формулировки нет в словаре.
    if candidate in TONE_SIGNALS:
        return _respond_to_tone(state, TONE_SIGNALS[candidate])
    if not any(tag in candidate for tag in TONE_SIGNALS) and _valid(candidate, plan, updated):
        updated["last_source"] = "llm"
        return candidate, updated
    updated["last_source"] = "fallback"
    return plan, updated
