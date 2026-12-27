"""本地同步模型调用记录。只保存 JSON 正文，不保存 HTTP 头或地址。"""

import json
import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from uuid import uuid4

import httpx


RUNS = Path(__file__).resolve().parent / ".agent-runs"
_active = ContextVar("model_trace", default=None)
_stage = ContextVar("model_stage", default=None)


def new_run():
    name = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    path = RUNS / name
    path.mkdir(mode=0o700, parents=True)
    return path


def save_json(path: Path, data):
    # 每次替换完整文件，中途停止也可以读取上一次写完的快照。
    secrets = [os.getenv(k) for k in ("RELAY_API_KEY", "OPENAI_API_KEY", "EMBEDDING_API_KEY")]

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str):
            for key in secrets:
                if key and (len(key) >= 8 or value == key):
                    value = value.replace(key, "[REDACTED]")
            return re.sub(r"sk-[a-zA-Z0-9_-]{16,}", "[REDACTED]", value)
        return value

    content = json.dumps(clean(data), ensure_ascii=False, indent=2)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False) as f:
        f.write(content + "\n")
        f.close()
        os.replace(f.name, path)


@contextmanager
def recording(path, data):
    token = _active.set((path, data) if path else None)
    try:
        yield
    finally:
        _active.reset(token)
        if path:
            save_json(path, data)


def stage(fn):
    """将当前 Agent 轮次和步骤关联到该阶段内的每次网络调用。"""
    @wraps(fn)
    def wrapped(self, state, *args, **kwargs):
        name = fn.__name__.lstrip("_")
        step = state.current_step_idx if name in {"react_step", "execute_action"} else None
        token = _stage.set(dict(stage=name, trial=state.trial, step=step))
        try:
            return fn(self, state, *args, **kwargs)
        finally:
            _stage.reset(token)
    return wrapped


def body(message):
    try:
        return json.loads(message.content)
    except (ValueError, AttributeError):
        return message.content.decode("utf-8", errors="replace")


def trace_model_call(send):
    @wraps(send)
    def wrapped(self, request, **kwargs):
        active = _active.get()
        if active is None:
            return send(self, request, **kwargs)
        path, data = active
        request.read()
        call = dict(
            seq=len(data["calls"]) + 1, kind=self.kind, **(_stage.get() or {}),
            started_at=datetime.now(timezone.utc).isoformat(), input=body(request),
        )
        data["calls"].append(call)
        save_json(path, data)
        start = perf_counter()
        try:
            response = send(self, request, **kwargs)
            response.read()
            call.update(http_status=response.status_code, output=body(response))
            return response
        except Exception as exc:
            call["error"] = type(exc).__name__
            raise
        finally:
            call["elapsed_ms"] = round((perf_counter() - start) * 1000, 1)
            save_json(path, data)
    return wrapped


class ModelClient(httpx.Client):
    def __init__(self, kind, **kwargs):
        self.kind = kind
        super().__init__(**kwargs)

    @trace_model_call
    def send(self, request, **kwargs):
        return super().send(request, **kwargs)
