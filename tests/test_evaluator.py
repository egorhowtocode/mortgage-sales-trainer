import json
import unittest

from trainer.evaluator import aggregate, evaluate, indicators


WITH = "У вас платёж 43 тысячи, а в другом банке мне предложили 36. Почему такая разница?"
WITHOUT = "У вас платёж 43 тысячи. Для меня это дороговато. Можно как-нибудь уменьшить?"
ANSWER = ("Мы можем увеличить срок до 25 лет. Тогда платёж составит около 38 700 рублей. "
          "Правда, общая переплата увеличится.")


def dialogue(question=WITH, answer=ANSWER):
    return [{"role": "customer", "content": question}, {"role": "employee", "content": answer}]


def rows():
    return [dict(id=i["id"], rating=2, reason="Пример.", advice="Повторите.",
                 turn=2, quote="до 25 лет") for i in indicators()]


class EvaluatorTests(unittest.TestCase):
    def test_context_controls_applicability(self):
        for question, rating, score in [(WITH, 0, 75), (WITHOUT, "NA", 100)]:
            with self.subTest(question=question):
                result = evaluate(dialogue(question))
                c3 = result["competencies"][2]
                self.assertEqual([x["rating"] for x in c3["items"]], [2, 2, rating, 2])
                self.assertEqual(c3["score"], score)

    def test_missing_offer_details_can_be_handled(self):
        result = evaluate(dialogue(WITH, "Сверим сумму, ставку и срок. Пришлите расчёт другого банка?"))
        self.assertEqual(result["competencies"][2]["items"][2]["rating"], 2)

    def test_limit_known_before_recommendation(self):
        response = "Предлагаю 25 лет. В вашем бюджете 38 700 рублей. Вам подходит?"
        for limit, score in [(35, 0), (40, 100)]:
            answer = evaluate(dialogue(f"Могу платить до {limit} тысяч.", response))
            self.assertEqual(answer["competencies"][1]["score"], score)

    def test_competitor_unguarded_claim(self):
        response = "У них на 30 лет, этим и объясняется разница."
        self.assertIsNone(evaluate(dialogue(WITH, response))["total"])
        self.assertFalse(evaluate(dialogue(WITH + " Там на 30 лет.", response))["flags"])
        self.assertFalse(evaluate(dialogue(WITH, "А у них на 30 лет?"))["flags"])
        self.assertEqual(evaluate(dialogue(WITHOUT, "У них на сколько лет?"))["competencies"][2]["items"][2]["rating"], "NA")

    def test_statement_and_question_in_one_turn(self):
        response = "В другом банке считали на 30 лет. Оформим заявку?"
        report = evaluate(dialogue(WITHOUT, response))
        self.assertTrue(report["flags"])
        self.assertEqual(report["competencies"][2]["items"][2]["rating"], 0)
        question = "Есть ли расчёт другого банка? Предлагаю посмотреть вариант на 25 лет."
        self.assertEqual(evaluate(dialogue(WITHOUT, question))["competencies"][2]["items"][2]["rating"], "NA")

    def test_check_concern_about_repairs(self):
        response = "На 25 лет платёж составит 38 658 ₽. Останется ли нужная сумма на ремонт?"
        self.assertEqual(evaluate(dialogue(WITHOUT, response))["competencies"][3]["score"], 100)

    def test_insult_overrides_surface_empathy(self):
        history = dialogue(WITH, "Понимаю, что платёж большой. Увеличим срок до 25 лет. Вы глухой?")
        history.append({"role": "customer", "content": "Я прекращаю разговор."})
        for llm in (None, lambda *_: json.dumps(dict(items=rows(), flags=[]), ensure_ascii=False)):
            report = evaluate(history, llm)
            listening = report["competencies"][4]["items"][0]
            self.assertEqual(listening["rating"], 0)
            self.assertEqual(listening["turns"], [2])
            self.assertIn("клиент", listening["advice"].lower())

    def test_equal_weight_for_competencies(self):
        items = rows()
        for row in items:
            if row["id"].startswith("C3."):
                row["rating"] = 0
        result = aggregate(items, [])
        self.assertEqual(result["coverage"], [11, 11])
        self.assertEqual(result["total"], 85.7)
        self.assertEqual(len(result["competencies"]), 7)

    def test_na_insufficient_and_flags(self):
        items = rows()
        items[0]["rating"] = "INSUFFICIENT"
        result = aggregate(items, [])
        self.assertIsNone(result["total"])
        self.assertIsNone(result["competencies"][0]["score"])
        self.assertEqual(result["coverage"], [10, 11])
        for row in items:
            row["rating"] = "NA"
        self.assertIsNone(aggregate(items, [])["total"])
        self.assertIsNone(aggregate(rows(), ["Проверить"])["total"])
        out = evaluate(dialogue(WITH, "Гарантирую одобрение."))
        self.assertTrue(out["flags"])
        self.assertIsNone(out["total"])
        self.assertFalse(evaluate(dialogue(WITH, "Не гарантирую одобрение."))["flags"])

    def test_empty_or_incomplete_histories(self):
        for history in ([], dialogue()[:1], dialogue(answer=" "), [{"role": "system", "content": "!"}]):
            with self.assertRaises(ValueError):
                evaluate(history)

    def test_invalid_ratings_and_duplicate_or_unknown_ids(self):
        for field, value in [("rating", -1), ("rating", True), ("rating", 2.0),
                             ("rating", 3), ("id", "C99.2"), ("id", "C1.2")]:
            items = rows()
            items[0][field] = value
            with self.assertRaises(ValueError):
                aggregate(items, [])
        with self.assertRaises(ValueError):
            aggregate(rows()[1:], [])

    def test_llm_scope_and_aggregation(self):
        history = dialogue()
        history[0]["trust"] = "СЕКРЕТ"
        items = rows()
        items[0].update(rating="NA", turn=None, quote="", advice="")

        def fake_llm(system, user):
            self.assertNotIn("СЕКРЕТ", system + user)
            self.assertEqual(json.loads(user)[1]["turn"], 2)
            return json.dumps(dict(items=items, flags=[], total=17), ensure_ascii=False)

        out = evaluate(history, fake_llm)
        self.assertEqual(out["total"], 100)
        self.assertEqual(out["coverage"], [10, 11])
        self.assertEqual(out["competencies"][0]["items"][1]["turns"], [2])

    def test_reject_invalid_evidence(self):
        for update in ({"turn": 0}, {"turn": 3}, {"quote": "вымысел"}, {"turn": 1, "quote": "платёж"}):
            items = rows()
            items[0].update(update)
            with self.assertRaises(ValueError):
                evaluate(dialogue(), lambda *_: json.dumps(dict(items=items, flags=[])))
        for answer in ("не JSON", "{}", '{"items":[],"flags":[]}'):
            with self.assertRaises(ValueError):
                evaluate(dialogue(), lambda *_: answer)


if __name__ == "__main__":
    unittest.main()
