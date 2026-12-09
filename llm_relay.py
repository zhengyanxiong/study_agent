"""OpenAI 兼容中转站客户端（阶段一：原生 Python）。

职责边界：
1. 只负责“发提示词 -> 收文本 -> 转 JSON -> 本地 Schema 校验”；
2. 不持有 Agent 状态，也不决定下一步动作；控制流集中在 personal_dev_assistent.py；
3. 可预期的失败都以 ``LLMResult(ok=False)`` 返回，由 Agent 决定降级兜底；
   只有缺少配置这类启动期错误才抛 ``RelayConfigError``。

注意：本文件曾命名为 openai.py，会遮蔽已安装的 openai SDK
（Python 会把脚本所在目录加入 sys.path，从而把 SDK 导入变成循环导入），
因此必须使用独立文件名。
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_JSON_SYSTEM_INSTRUCTION = (
    "你是一个严谨、务实的个人开发助手。"
    "你只输出合法 JSON 对象，不输出 Markdown 代码块、解释性前后缀或注释。"
)

_FENCE_PATTERN = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\r?\n?(.*?)```", re.DOTALL)


class RelayConfigError(RuntimeError):
    """启动期配置错误（缺 Key、超时参数非法等），不应被静默重试。"""


class RelayRequestError(RuntimeError):
    """一次模型调用在传输层或协议层最终失败。"""


@dataclass
class RelayConfig:
    """中转站连接与重试参数；留空的字段从环境变量解析。"""

    model: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    timeout: float = 60.0
    max_transport_retries: int = 2
    max_validation_retries: int = 2
    temperature: float = 0.2
    use_json_object_mode: bool = True
    backoff_base: float = 1.0

    def resolve(self) -> "RelayConfig":
        key = self.api_key or os.environ.get("RELAY_API_KEY") or os.environ.get("OPENAI_API_KEY")
        url = self.base_url or os.environ.get("RELAY_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        model = (
            self.model
            or os.environ.get("RELAY_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or DEFAULT_MODEL
        )

        if not key:
            raise RelayConfigError(
                "未配置 API Key：请设置 RELAY_API_KEY / OPENAI_API_KEY，或在 .env 中写入。"
            )
        if self.timeout <= 0:
            raise RelayConfigError(f"timeout 必须大于 0，当前为 {self.timeout}")
        if self.max_transport_retries < 0 or self.max_validation_retries < 0:
            raise RelayConfigError("重试次数不能为负数")

        return replace(
            self,
            model=model,
            api_key=key,
            base_url=url.rstrip("/") if url else None,
        )


@dataclass
class LLMResult:
    """一次“生成并校验 JSON”的结果；失败不抛异常，交给 Agent 兜底。"""

    ok: bool
    data: Optional[Dict[str, Any]] = None
    raw_text: str = ""
    error: str = ""
    attempts: int = 0


# ==========================================
# 本地解析与 Schema 校验（兜底的核心）
# ==========================================
def extract_json_object(raw_text: Optional[str]) -> Tuple[Optional[Dict[str, Any]], str]:
    """从模型原始输出中提取 JSON 对象。

    依次尝试：直接解析 -> Markdown 代码块 -> 截取首个 ``{`` 到最后一个 ``}``。
    成功返回 ``(dict, "")``，失败返回 ``(None, 错误信息)``。
    """

    if not raw_text or not raw_text.strip():
        return None, "模型返回内容为空"

    text = raw_text.strip().lstrip("\ufeff")

    try:
        direct = json.loads(text)
        if isinstance(direct, dict):
            return direct, ""
    except json.JSONDecodeError:
        pass

    fenced = _FENCE_PATTERN.search(text)
    candidates: List[str] = []
    if fenced:
        candidates.append(fenced.group(1).strip())

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1].strip())

    last_error = "未找到 JSON 对象"
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = f"JSONDecodeError: {exc}"
            continue
        if not isinstance(data, dict):
            last_error = f"顶层结构不是 JSON 对象，实际为 {type(data).__name__}"
            continue
        return data, ""

    return None, last_error


def _type_name(value: Any) -> str:
    return type(value).__name__


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        # bool 是 int 的子类，必须显式排除
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True  # 未知类型不做限制


def validate_data(data: Any, schema: Dict[str, Any], path: str = "$") -> Tuple[bool, str]:
    """校验 JSON Schema 的常用子集。

    支持：type / required / properties / items / enum /
    minItems / minLength / additionalProperties。
    错误信息带 ``$.action.args.query`` 形式路径，便于回灌给模型修正。
    """

    expected = schema.get("type")
    if isinstance(expected, str) and not _matches_type(data, expected):
        return False, f"{path} 期望 {expected}，实际为 {_type_name(data)}"
    if isinstance(expected, list) and not any(_matches_type(data, t) for t in expected):
        return False, f"{path} 期望类型之一 {expected}，实际为 {_type_name(data)}"

    if "enum" in schema and data not in schema["enum"]:
        return False, f"{path} 必须是 {schema['enum']} 之一，实际为 {data!r}"

    if isinstance(data, dict):
        for required_key in schema.get("required", []):
            if required_key not in data:
                return False, f"{path} 缺少必需字段 '{required_key}'"

        properties = schema.get("properties", {})
        for key, sub_schema in properties.items():
            if key in data:
                ok, error = validate_data(data[key], sub_schema, f"{path}.{key}")
                if not ok:
                    return False, error

        if schema.get("additionalProperties") is False:
            extra_keys = [key for key in data if key not in properties]
            if extra_keys:
                return False, f"{path} 存在未声明字段: {extra_keys}"

    if isinstance(data, list):
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(data) < min_items:
            return False, f"{path} 至少需要 {min_items} 项，实际为 {len(data)} 项"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(data):
                ok, error = validate_data(item, item_schema, f"{path}[{index}]")
                if not ok:
                    return False, error

    if isinstance(data, str):
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and len(data.strip()) < min_length:
            return False, f"{path} 至少需要 {min_length} 个字符，实际为 {len(data.strip())} 个"

    return True, ""


# ==========================================
# 中转站客户端
# ==========================================
def _status_code(exc: Exception) -> Optional[int]:
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)):
        return True
    code = _status_code(exc)
    # 4xx（鉴权/参数错误）重试没有意义；5xx 与连接类错误才重试
    return isinstance(exc, APIError) and (code is None or code >= 500)


def _is_json_mode_unsupported(exc: Exception) -> bool:
    if _status_code(exc) != 400:
        return False
    message = str(exc).lower()
    return "response_format" in message or "json_object" in message


class RelayLLM:
    """OpenAI 兼容中转站封装：base_url / timeout / 传输重试 / 校验重试。"""

    def __init__(self, config: Optional[RelayConfig] = None, **overrides: Any) -> None:
        base = config or RelayConfig()
        if overrides:
            base = replace(base, **overrides)
        self.config = base.resolve()

        # 关闭 SDK 自带的隐式重试，重试策略与日志由本类显式控制
        self.client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout,
            max_retries=0,
        )
        logger.debug(
            "RelayLLM 初始化：model=%s base_url=%s timeout=%.1fs",
            self.config.model,
            self.config.base_url,
            self.config.timeout,
        )

    def _call_chat(
        self,
        system_instruction: str,
        prompt: str,
        purpose: str = "",
    ) -> Tuple[str, str]:
        """返回 ``(content, finish_reason)``；finish_reason 用于识别输出截断。"""
        # 注意：这里刻意不设 max_tokens。推理模型的 reasoning_tokens 也计入
        # 输出预算，硬设上限可能出现“completion_tokens 打满、content 为空”；
        # 若中转站返回 finish_reason=length，按截断处理并在校验重试时要求精简。
        base_kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
        }

        max_attempts = self.config.max_transport_retries + 1
        attempt = 1
        use_json_mode = self.config.use_json_object_mode

        while True:
            kwargs = dict(base_kwargs)
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            started = time.monotonic()
            try:
                response = self.client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                content = choice.message.content or ""
                finish_reason = choice.finish_reason or "unknown"
                usage = getattr(response, "usage", None)
                logger.info(
                    "LLM 调用成功 purpose=%s attempt=%d latency=%.2fs chars=%d "
                    "finish=%s completion_tokens=%s",
                    purpose or "-",
                    attempt,
                    time.monotonic() - started,
                    len(content),
                    finish_reason,
                    getattr(usage, "completion_tokens", None),
                )
                return content, finish_reason
            except Exception as exc:  # noqa: BLE001 - 需要分类后统一包装
                latency = time.monotonic() - started

                # 部分中转站不支持 response_format：降级为 Prompt 约束 + 本地解析
                if use_json_mode and _is_json_mode_unsupported(exc):
                    use_json_mode = False
                    logger.warning(
                        "中转站不支持 response_format=json_object purpose=%s，"
                        "已降级为 Prompt 约束 + 本地解析",
                        purpose or "-",
                    )
                    continue

                if attempt >= max_attempts or not _is_retryable(exc):
                    raise RelayRequestError(
                        f"中转站请求失败 purpose={purpose or '-'} "
                        f"attempt={attempt}/{max_attempts} "
                        f"latency={latency:.2f}s "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc

                delay = min(self.config.backoff_base * (2 ** (attempt - 1)), 8.0)
                delay += random.uniform(0.0, 0.2)
                logger.warning(
                    "LLM 调用失败 purpose=%s attempt=%d/%d %s: %s；%.1fs 后重试",
                    purpose or "-",
                    attempt,
                    max_attempts,
                    type(exc).__name__,
                    exc,
                    delay,
                )
                time.sleep(delay)
                attempt += 1

    def generate_json(
        self,
        system_instruction: str,
        prompt: str,
        schema: Dict[str, Any],
        max_retries: Optional[int] = None,
        purpose: str = "",
    ) -> LLMResult:
        """生成 JSON 并做本地 Schema 校验；校验失败会把错误回灌给模型重试。"""

        validation_retries = (
            self.config.max_validation_retries if max_retries is None else max_retries
        )
        schema_text = json.dumps(schema, ensure_ascii=False, indent=2)
        base_prompt = (
            f"{prompt}\n\n"
            "输出要求：只输出一个合法 JSON 对象，不要 Markdown 代码块、不要额外解释。\n"
            f"字段必须符合以下 JSON Schema：\n{schema_text}"
        )
        current_prompt = base_prompt
        last_error = ""
        attempts = 0

        for _ in range(validation_retries + 1):
            attempts += 1
            try:
                raw_text, finish_reason = self._call_chat(
                    system_instruction=system_instruction,
                    prompt=current_prompt,
                    purpose=purpose,
                )
            except RelayRequestError as exc:
                return LLMResult(ok=False, error=str(exc), attempts=attempts)

            correction_hint = ""
            if finish_reason == "length":
                # 推理模型的 reasoning_tokens 也计入输出预算；
                # 一旦撞到上限，content 可能是不完整的 JSON，重试时要求更精简。
                last_error = "输出被中转站截断（finish_reason=length），JSON 不完整"
                correction_hint = (
                    "请显著精简输出，尤其是 args 中的代码或长文本，"
                    "确保 JSON 在输出预算内完整闭合。"
                )
            else:
                data, parse_error = extract_json_object(raw_text)
                if data is None:
                    last_error = parse_error
                else:
                    valid, validation_error = validate_data(data, schema)
                    if valid:
                        return LLMResult(
                            ok=True,
                            data=data,
                            raw_text=raw_text,
                            attempts=attempts,
                        )
                    last_error = validation_error

            logger.warning(
                "JSON 校验失败 purpose=%s attempt=%d/%d：%s",
                purpose or "-",
                attempts,
                validation_retries + 1,
                last_error,
            )
            current_prompt = (
                f"{base_prompt}\n\n"
                f"[上一次输出未通过本地校验：{last_error}。"
                f"{correction_hint}"
                "请修正后重新输出完整 JSON 对象。]"
            )

        return LLMResult(
            ok=False,
            error=f"连续 {attempts} 次输出未通过本地 Schema 校验：{last_error}",
            attempts=attempts,
        )


# 兼容旧名字，便于逐步迁移
OpenAIRelayLLM = RelayLLM
