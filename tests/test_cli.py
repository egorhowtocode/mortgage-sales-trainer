"""Проверка CLI без установленной модели, сети, личного входа и чтения .env."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir
import unittest
from unittest.mock import patch

from trainer import cli, customer, evaluator, provider


SECRET = "private-test-value"
CHATGPT = b"Logged in using ChatGPT"
CLAUDE = b'{"loggedIn":true,"authMethod":"claude.ai"}'


def process(stdout=b"", stderr=b"", code=0):
    return subprocess.CompletedProcess([], code, stdout, stderr)


def answer(mode, text):
    if mode == "claude":
        text = json.dumps({"is_error": False, "result": text}, ensure_ascii=False)
    return process(text.encode("utf-8"))


class CLITests(unittest.TestCase):
    def setUp(self):
        env = dict(TEMP=gettempdir(), TRAINER_MODEL="http-only", TRAINER_API_KEY=SECRET,
                   OPENAI_API_KEY=SECRET, CODEX_API_KEY=SECRET, ANTHROPIC_API_KEY=SECRET,
                   ANTHROPIC_AUTH_TOKEN=SECRET, CLAUDE_CODE_OAUTH_TOKEN=SECRET)
        self.enterContext(patch.dict(os.environ, env, clear=True))
        self.enterContext(patch.object(provider, "load_dotenv"))
        self.enterContext(patch.object(provider.httpx, "post", side_effect=AssertionError("Вызов API")))
        self.run_cli = self.enterContext(patch.object(cli.subprocess, "run"))

    def model(self, mode, name=""):
        os.environ.update(TRAINER_MODE=mode, TRAINER_CLI_MODEL=name)
        return provider.get_model()

    def test_demo_and_invalid_model(self):
        self.assertIsNone(provider.get_model())
        self.assertIsNone(self.model("demo"))
        for value in ("--ignore-user-config", "bad model", "name&other"):
            with self.assertRaises(ValueError):
                self.model("codex", value)
        self.run_cli.assert_not_called()

    def test_explicit_mode_changes_only_this_launch(self):
        os.environ["TRAINER_MODE"] = "llm"
        self.assertEqual(provider.get_model("codex").mode, "codex")
        self.assertEqual(provider.get_model("claude").mode, "claude")
        self.assertIsNone(provider.get_model("demo"))
        self.assertEqual(os.environ["TRAINER_MODE"], "llm")
        self.run_cli.assert_not_called()

    def test_missing_binary(self):
        with patch.object(cli.os, "get_exec_path", return_value=[]):
            for mode in ("codex", "claude"):
                with self.assertRaises(provider.ModelError):
                    self.model(mode)("Инструкция", "{}")
        self.run_cli.assert_not_called()

    @patch.object(cli, "_executable", return_value="test-cli")
    def test_diagnostics_do_not_start_a_model(self, _):
        for mode, status, command in (("codex", CHATGPT, ["login", "status"]),
                                      ("claude", CLAUDE, ["auth", "status"])):
            with self.subTest(mode=mode), patch.object(sys, "argv", ["trainer.cli", mode]), patch("builtins.print"):
                self.run_cli.reset_mock()
                self.run_cli.return_value = process(status)
                cli.main()
                self.run_cli.assert_called_once()
                self.assertEqual(self.run_cli.call_args.args[0][1:], command)
                self.assertFalse(self.run_cli.call_args.kwargs.get("input"))

    @patch.object(cli, "_executable", return_value="test-cli")
    def test_both_roles(self, _):
        question = "Какой платёж вам комфортен?"
        disclosure = "Хочу платить до 40 тысяч в месяц, чтобы остались деньги на ремонт."
        rows = [dict(id=i["id"], rating="NA", reason="Не обсуждали") for i in evaluator.indicators()]
        rows[0].update(rating=2, turn=2, quote=question, reason="Уточнил лимит", advice="Повторите")
        grades = json.dumps(dict(items=rows, flags=[]), ensure_ascii=False)
        for mode, status, command in (("codex", process(stderr=CHATGPT), ["login", "status"]),
                                      ("claude", process(CLAUDE), ["auth", "status"])):
            with self.subTest(mode=mode):
                self.run_cli.reset_mock()
                self.run_cli.side_effect = [status, answer(mode, disclosure), status, answer(mode, grades)]
                model = self.model(mode, "sample-1.0")
                state = customer.start("anxious", False)
                history = [dict(role="customer", content=state["opening"]), dict(role="employee", content=question)]
                line, updated = customer.reply(state, history, model)
                self.assertEqual((line, updated["last_source"]), (disclosure, "llm"))
                history.append(dict(role="customer", content=line))
                report = evaluator.evaluate(history, model)
                self.assertEqual((report["coverage"], report["total"]), ([1, 11], 100))
                auth, client, reauth, judge = self.run_cli.call_args_list
                self.assertEqual(auth.args[0][1:], command)
                self.assertEqual(reauth.args[0][1:], command)
                self.assertNotEqual(client.kwargs["cwd"], judge.kwargs["cwd"])
                self.assertIn(b'"mood"', client.kwargs["input"])
                self.assertNotIn(b'"mood"', judge.kwargs["input"])
                for call in (auth, client, reauth, judge):
                    self.assertFalse(call.kwargs["shell"])
                    self.assertNotIn(SECRET, call.kwargs["env"].values())
                    self.assertGreater(call.kwargs["timeout"], 0)
                    self.assertFalse(Path(call.kwargs["cwd"]).exists())
                for call in (client, judge):
                    args = call.args[0]
                    self.assertIn(question, call.kwargs["input"].decode("utf-8"))
                    self.assertNotIn(question, " ".join(args))
                    self.assertEqual(args[args.index("--model") + 1], "sample-1.0")
                    if mode == "codex":
                        self.assertEqual(args[args.index("--sandbox") + 1], "read-only")
                        self.assertIn("--ephemeral", args)
                        self.assertIn("--ignore-user-config", args)
                        self.assertIn("web_search=disabled", args)
                        self.assertIn("shell_tool", args)
                        self.assertEqual(args[-1], "-")
                    else:
                        self.assertEqual(args[args.index("--tools") + 1], "")
                        self.assertIn("--strict-mcp-config", args)
                        self.assertIn("--no-session-persistence", args)

    @patch.object(cli, "_executable", return_value="test-cli")
    def test_login_required(self, _):
        for mode, status in (("codex", process(b"Logged in using API key " + SECRET.encode())),
                             ("codex", process(CHATGPT, code=1)),
                             ("claude", process(b'{"loggedIn":true,"authMethod":"api_key"}')),
                             ("claude", process(b'{"loggedIn":false,"authMethod":"claude.ai"}')),
                             ("claude", process(b"invalid"))):
            with self.subTest(mode=mode):
                self.run_cli.reset_mock()
                self.run_cli.return_value = status
                with self.assertRaises(provider.ModelError) as err:
                    self.model(mode)("Инструкция", "{}")
                self.assertNotIn(SECRET, str(err.exception))
                self.assertIn("codex login status" if mode == "codex" else "claude auth status", str(err.exception))
                self.run_cli.assert_called_once()

    @patch.object(cli, "_executable", return_value="test-cli")
    def test_failures_do_not_leak_data(self, _):
        for failure in (subprocess.TimeoutExpired(SECRET, 10), OSError(SECRET),
                        process(SECRET.encode(), SECRET.encode(), 1), process(b" "), process(b"\xff")):
            self.run_cli.side_effect = [process(CHATGPT), failure]
            with self.assertRaises(provider.ModelError) as err:
                self.model("codex")("Инструкция", SECRET)
            self.assertNotIn(SECRET, str(err.exception))
            self.assertNotIn("--model", self.run_cli.call_args.args[0])
        for body in (b"{}", b"invalid", b'{"is_error":true,"result":"private-test-value"}'):
            self.run_cli.side_effect = [process(CLAUDE), process(body)]
            with self.assertRaises(provider.ModelError) as err:
                self.model("claude")("Инструкция", SECRET)
            self.assertNotIn(SECRET, str(err.exception))
