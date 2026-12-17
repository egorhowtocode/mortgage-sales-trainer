"""Выбор между локальными правилами, Chat Completions и CLI."""
from dataclasses import dataclass, field
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
import httpx

from . import ModelError
from .cli import CLIModel


@dataclass(frozen=True)
class ChatModel:
    url: str
    name: str
    key: str = field(repr=False)

    def __call__(self, system: str, user: str) -> str:
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        body = {"model": self.name, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]}
        try:
            response = httpx.post(
                self.url + "/chat/completions", json=body, headers=headers,
                timeout=httpx.Timeout(120, connect=8), follow_redirects=False, trust_env=False
            )
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError
            return content.strip()
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            raise ModelError(f"Модель вернула HTTP {code}. Проверьте адрес, доступ и название модели.") from None
        except httpx.TimeoutException:
            raise ModelError("Модель не ответила за отведённое время. Повторите попытку.") from None
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeError):
            raise ModelError("Не удалось подключиться к модели. Проверьте сервер и настройки .env.") from None
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelError("Сервер не вернул текст в формате Chat Completions.") from None


def get_model(mode: str | None = None) -> ChatModel | CLIModel | None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
    if mode is None:
        mode = os.getenv("TRAINER_MODE", "demo").strip().lower()
    if mode == "demo":
        return None
    if mode in ("codex", "claude"):
        # Настройки HTTP-сервера и его ключ не участвуют в запуске CLI.
        return CLIModel(mode, os.getenv("TRAINER_CLI_MODEL", "").strip())
    if mode != "llm":
        raise ValueError("TRAINER_MODE должен быть demo, codex, claude или llm.")
    url = os.getenv("TRAINER_BASE_URL", "").strip().rstrip("/")
    name = os.getenv("TRAINER_MODEL", "").strip()
    key = os.getenv("TRAINER_API_KEY", "").strip()
    parts = urlsplit(url)
    local = parts.hostname in ("localhost", "127.0.0.1", "::1")
    if (not name or not parts.hostname or parts.username is not None or parts.query or parts.fragment
            or not (parts.scheme == "https" or (local and parts.scheme == "http"))):
        raise ValueError("Укажите TRAINER_MODEL и TRAINER_BASE_URL с HTTPS или локальным HTTP.")
    if not local and not key:
        raise ValueError("Для удалённого сервера заполните TRAINER_API_KEY в .env.")
    return ChatModel(url, name, key)
