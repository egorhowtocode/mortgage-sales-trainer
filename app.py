"""Локальное приложение. python app.py"""
import argparse
from dataclasses import dataclass, field
from pathlib import Path
import secrets
from threading import Lock
from time import monotonic

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from trainer import customer, evaluator
from trainer.examples import example
from trainer.provider import get_model, ModelError

ROOT = Path(__file__).resolve().parent
LIMIT = customer.PROFILE["max_turns"]


def startup_model():
    if __name__ != "__main__":
        return get_model()
    parser = argparse.ArgumentParser(description="Тренажёр ипотечной консультации")
    parser.add_argument("--mode", choices=("demo", "codex", "claude", "llm"),
                        help="Выбрать режим только для этого запуска, без изменения .env.")
    return get_model(parser.parse_args().mode)


MODEL = startup_model()
app = FastAPI(title="Ипотечная консультация", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@dataclass
class Session:
    state: dict
    history: list[dict]
    last: float = field(default_factory=monotonic)
    lock: Lock = field(default_factory=Lock)
    report: dict | None = None

    def public(self, sid):
        return {"id": sid, "history": list(self.history),
                "done": self.state["done"], "fallback": self.state["last_source"] == "fallback"}


# Один процесс, без файлов диалога и внешней БД.
sessions: dict[str, Session] = {}
pool_lock = Lock()


def lookup(sid=None, new=None):
    now = monotonic()
    with pool_lock:
        expired = [key for key, s in sessions.items() if now - s.last > 3600 and not s.lock.locked()]
        for key in expired:
            del sessions[key]
        if new is not None:
            if len(sessions) >= 128:
                oldest = min((k for k in sessions if not sessions[k].lock.locked()),
                             key=lambda k: sessions[k].last, default=None)
                if oldest is None:
                    raise HTTPException(503, "Все сессии заняты. Повторите позже.")
                del sessions[oldest]
            sessions[sid] = new
        if sid not in sessions:
            raise HTTPException(404, "Сеанс истёк. Начните новый разговор.")
        sessions[sid].last = now
        return sessions[sid]


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid")
    compare: StrictBool = True


class Start(Comparison):
    persona: str = "anxious"


class SessionID(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=128)


class Message(SessionID):
    text: str = Field(min_length=1, max_length=2000)


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"error": "Откройте приложение по локальному адресу."}, 403)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"error": "Ожидается JSON."}, 415)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    )
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(_, exc):
    return JSONResponse({"error": "Проверьте параметры запроса."}, 422)


@app.exception_handler(HTTPException)
async def bad_request(_, exc):
    return JSONResponse({"error": exc.detail}, exc.status_code)


@app.exception_handler(ModelError)
async def model_error(_, exc):
    return JSONResponse({"error": str(exc)}, 502)


@app.exception_handler(ValueError)
async def invalid(_, exc):
    return JSONResponse({"error": str(exc)}, 422)


@app.get("/")
def index():
    return FileResponse(ROOT / "static/index.html")


@app.get("/api/config")
def config():
    return {"personas": customer.personas(), "max_turns": LIMIT,
            "provider": f"LLM · {MODEL.name}" if MODEL else "Демо без ключа",
            "demo": MODEL is None}


@app.post("/api/start")
def start_session(data: Start):
    state = customer.start(data.persona, data.compare)
    session = Session(state, [{"role": "customer", "content": state["opening"]}])
    sid = secrets.token_urlsafe(24)
    return lookup(sid, session).public(sid)


@app.post("/api/message")
def message(data: Message):
    text = data.text.strip()
    if not text:
        raise HTTPException(422, "Введите ответ клиенту.")
    s = lookup(data.id)
    with s.lock:
        if s.state["done"]:
            raise HTTPException(409, "Разговор завершён. Посмотрите разбор.")
        history = s.history + [{"role": "employee", "content": text}]
        reply, state = customer.reply(s.state, history, MODEL)
        s.history = history + [{"role": "customer", "content": reply}]
        s.state = state
        return s.public(data.id)


@app.post("/api/finish")
def finish(data: SessionID):
    s = lookup(data.id)
    with s.lock:
        if s.report is None:
            if len(s.history) < 2:
                raise HTTPException(422, "Сначала ответьте клиенту.")
            s.report = evaluator.evaluate(s.history, MODEL)
            s.state["done"] = True
        return {"history": s.history, "report": s.report, "demo": MODEL is None}


@app.post("/api/example")
def demonstration(data: Comparison):
    history = example(data.compare)
    return {"history": history, "report": evaluator.evaluate(history), "demo": True}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)
