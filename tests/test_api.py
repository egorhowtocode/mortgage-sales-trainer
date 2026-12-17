"""Локальные проверки HTTP-контракта. Не читают .env и не требуют сервера модели."""
import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from trainer import provider

with patch.object(provider, "get_model", return_value=None):
    import app as server


FAKE_KEY = "test-only-private-marker"
URL = "https://model.invalid/v1"
MODEL = provider.ChatModel(URL, "test-model", FAKE_KEY)


def completion(text):
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text}}]})


class API(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(server, "sessions", {}))
        self.enterContext(patch.object(server, "MODEL", None))
        self.enterContext(patch.object(provider, "load_dotenv"))
        self.enterContext(patch.object(httpx, "post", side_effect=self.mock_post))
        self.client = self.enterContext(TestClient(server.app))
        self.respond = None

    def mock_post(self, url, *, trust_env, follow_redirects, **kwargs):
        self.assertIsNotNone(self.respond, "Неожиданный вызов модели")
        self.assertFalse(trust_env)
        self.assertFalse(follow_redirects)
        with httpx.Client(transport=httpx.MockTransport(self.respond), trust_env=False) as stub:
            return stub.post(url, **kwargs)

    def post(self, path, status=200, **body):
        response = self.client.post("/api/" + path, json=body)
        self.assertEqual(response.status_code, status, response.text[:200])
        self.assertNotIn(FAKE_KEY, response.text)
        self.assertEqual(response.headers.get("cache-control"), "no-store")
        return response.json()

    def test_six_scenarios_and_private_state(self):
        config = self.client.get("/api/config").json()
        self.assertTrue(config["demo"])
        self.assertEqual(config["max_turns"], 12)
        self.assertEqual(set(config["personas"]), {"anxious", "analytical", "skeptical"})
        for persona in config["personas"]:
            for compare in (True, False):
                with self.subTest(persona=persona, compare=compare):
                    start = self.post("start", persona=persona, compare=compare)
                    self.assertEqual(set(start), {"id", "done", "fallback", "history"})
                    self.assertFalse(start["done"])
                    opening, = start["history"]
                    self.assertEqual(set(opening), {"role", "content"})
                    self.assertEqual(opening["role"], "customer")
                    self.assertEqual("36" in opening["content"], compare)
                    self.assertNotRegex(opening["content"], "40|30 лет|ремонт")
                    dialog = self.post("message", id=start["id"], text="Какой платёж комфортен?")
                    self.assertIn("40", dialog["history"][-1]["content"])
                    self.assertEqual(set(dialog), set(start))

    def test_session_isolation_finalization_and_timeout(self):
        a = self.post("start")["id"]
        b = self.post("start")["id"]
        self.assertNotEqual(a, b)
        self.post("message", id=a, text="Понимаю. Какой у вас бюджет?")
        self.post("finish", 422, id=b)
        report = self.post("finish", id=a)
        self.assertEqual(len(report["history"]), 3)
        self.assertEqual(len(report["report"]["competencies"]), 7)
        self.assertEqual(report, self.post("finish", id=a))
        self.post("message", 409, id=a, text="Ещё вопрос")
        end = self.post("message", id=b, text="Спасибо. До свидания!")
        self.assertTrue(end["done"])
        self.post("message", 409, id=b, text="Новая реплика")
        self.post("finish", id=b)
        with patch.object(server, "monotonic", return_value=server.sessions[b].last + 3601):
            self.post("finish", 404, id=b)
        self.assertNotIn(b, server.sessions)

    def test_refusal_still_allows_feedback(self):
        sid = self.post("start", persona="anxious")["id"]
        session = self.post("message", id=sid, text="Если у вас нет денег, наш банк не для вас")
        self.assertTrue(session["done"])
        self.assertFalse(session["fallback"])
        self.post("message", 409, id=sid, text="Вы глухой?")
        report = self.post("finish", id=sid)["report"]
        self.assertEqual(report["competencies"][4]["score"], 0)

    def test_minimal_pair(self):
        server.MODEL = MODEL  # Пример остаётся локальным даже при подключённом провайдере.
        pair = [self.post("example", compare=compare) for compare in (True, False)]
        self.assertEqual(pair[0]["history"][1], pair[1]["history"][1])
        for result, rating, percent in zip(pair, (0, "NA"), (75, 100)):
            self.assertTrue(result["demo"])
            c3 = next(c for c in result["report"]["competencies"] if c["id"] == "C3")
            self.assertEqual([x["rating"] for x in c3["items"]], [2, 2, rating, 2])
            self.assertEqual(c3["score"], percent)

    def test_invalid_requests(self):
        self.post("start", 422, compare="false")
        self.post("start", 422, persona="несуществующий")
        self.post("start", 422, api_key=FAKE_KEY)
        self.post("message", 404, id="unknown", text="Здравствуйте")
        sid = self.post("start")["id"]
        for text in ["", "  ", FAKE_KEY * 120]:
            self.post("message", 422, id=sid, text=text)
        self.post("finish", 422, id=sid)
        self.assertEqual(self.client.post("/api/start", content=b"{}").status_code, 415)
        wrong_origin = self.client.post("/api/start", json={}, headers={"Origin": "https://other.invalid"})
        self.assertEqual(wrong_origin.status_code, 403)

    def test_both_model_roles_and_cached_report(self):
        calls = []

        def respond(request):
            self.assertEqual(str(request.url), URL + "/chat/completions")
            self.assertEqual(request.headers["authorization"], f"Bearer {FAKE_KEY}")
            self.assertNotIn(FAKE_KEY.encode(), request.content)
            body = json.loads(request.content)
            self.assertEqual(body["model"], MODEL.name)
            system, user = body["messages"]
            self.assertEqual((system["role"], user["role"]), ("system", "user"))
            data = json.loads(user["content"])
            calls.append(system["content"])
            if len(calls) == 1:
                self.assertIn("intent", data)
                return completion(data["intent"])
            self.assertIsInstance(data, list)
            self.assertEqual(len(data), 3)
            for turn in data:
                self.assertEqual(set(turn), {"role", "content", "turn"})
            self.assertNotIn("hidden-marker", request.content.decode())
            # Подставной ответ нужен для проверки транспорта и пересчёта итогов.
            ids = ["C1.1", "C1.2", "C2.1", "C3.1", "C3.2", "C3.3",
                   "C3.4", "C4.1", "C5.1", "C6.1", "C7.1"]
            rows = [dict(id=key, rating=1, turn=2, quote="Здравствуйте",
                         reason="Учебный пример.", advice="Уточните детали.") for key in ids]
            return completion(json.dumps({"items": rows, "flags": [], "total": 99}, ensure_ascii=False))

        self.respond = respond
        server.MODEL = MODEL
        config = self.client.get("/api/config")
        self.assertFalse(config.json()["demo"])
        self.assertNotIn(FAKE_KEY, config.text)
        sid = self.post("start")["id"]
        server.sessions[sid].state["test_secret"] = "hidden-marker"
        result = self.post("message", id=sid, text="Здравствуйте!")
        self.assertFalse(result["fallback"])
        report = self.post("finish", id=sid)
        self.assertFalse(report["demo"])
        self.assertNotIn("hidden-marker", str(report))
        self.assertEqual(report["report"]["total"], 50)
        self.assertEqual(self.post("finish", id=sid), report)
        self.assertEqual(len(calls), 2)
        self.assertNotEqual(*calls)

    def test_invalid_output_and_recovery(self):
        server.MODEL = MODEL
        sid = self.post("start")["id"]
        self.respond = lambda _: httpx.Response(401, text=FAKE_KEY)
        self.post("message", 502, id=sid, text="Не отправлено")
        self.respond = lambda _: completion("Мой лимит 999 999 рублей.")
        dialog = self.post("message", id=sid, text="Какой платёж вам комфортен?")
        self.assertTrue(dialog["fallback"])
        self.assertEqual(len(dialog["history"]), 3)
        self.assertIn("40", dialog["history"][-1]["content"])
        self.respond = lambda _: completion("Ошибка модели " + FAKE_KEY)
        self.post("finish", 422, id=sid)
        self.assertIsNone(server.sessions[sid].report)
        self.assertFalse(server.sessions[sid].state["done"])
        self.respond = lambda _: httpx.Response(200, json={"choices": []})
        self.post("finish", 502, id=sid)

    def test_provider_config_and_local_no_key(self):
        self.assertNotIn(FAKE_KEY, repr(MODEL))
        base = dict(TRAINER_MODE="llm", TRAINER_BASE_URL="http://127.0.0.1:11434/v1/",
                    TRAINER_MODEL="local", TRAINER_API_KEY="")
        with patch.dict(os.environ, base):
            model = provider.get_model()
        self.assertEqual(model.url, base["TRAINER_BASE_URL"].rstrip("/"))

        def local(request):
            self.assertNotIn("authorization", request.headers)
            return completion("Ответ")

        self.respond = local
        self.assertEqual(model("Система", "Вопрос"), "Ответ")
        for cfg in [{"TRAINER_BASE_URL": URL}, {"TRAINER_BASE_URL": "http://model.invalid/v1"},
                    {"TRAINER_MODEL": ""}, {"TRAINER_MODE": "unsupported"},
                    {"TRAINER_BASE_URL": URL + "?key=" + FAKE_KEY}]:
            with self.subTest(cfg=cfg), patch.dict(os.environ, {**base, **cfg}):
                with self.assertRaises(ValueError) as failure:
                    provider.get_model()
                self.assertNotIn(FAKE_KEY, str(failure.exception))

    def test_malformed_provider_data_and_timeout(self):
        def timeout(request):
            raise httpx.ReadTimeout(FAKE_KEY, request=request)

        for handler in [
            timeout,
            lambda _: httpx.Response(301, headers={"Location": URL + "/next"}),
            lambda _: httpx.Response(200, text=FAKE_KEY),
            lambda _: httpx.Response(200, json={"choices": [None]}),
            lambda _: completion("  "),
            lambda _: completion([]),
        ]:
            with self.subTest(handler=handler):
                self.respond = handler
                with self.assertRaises(provider.ModelError) as failure:
                    MODEL("Система", "Вопрос")
                self.assertNotIn(FAKE_KEY, str(failure.exception))
