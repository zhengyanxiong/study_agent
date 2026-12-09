from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, Any, Optional

from openai import APIError, APITimeoutError, OpenAI


@dataclass
class OpenAIResponse:
    ok: bool
    data: Optional[Dict[str, Any]] = None
    error: str = ""


def _extract_json_object(raw_text: Optional[str]) -> OpenAIResponse:
    if not raw_text or not raw_text.strip():
        return OpenAIResponse(ok=False, data=None, error="模型返回内容为空")

    text = raw_text.strip()
    fenced = re.search(r"```(?:josn)?\s*([\s\S]*?)\s*`````", text, flags=re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exception:
        return OpenAIResponse(ok=False, data=None, error=f"JSONDecodeError: {exception}")

    if not isinstance(data, dict):
        return OpenAIResponse(ok=False, data=None, error=f"顶层结构不是JSON对象， 实际为: {type(data).__name__}")

    return OpenAIResponse(ok=True, data=data, error="")


def _validate_fields(
        data: Dict[str, Any],
        specs: Dict[str, tuple[type, bool]],
) -> tuple[bool, str]:
    """
    specs: {字段名: (期望类型, 是否允许为空值/空列表/空字符串)}
    """
    for field_name, (expected_type, allow_empty) in specs.items():
        if field_name not in data:
            return False, f"缺少必需字段 '{field_name}'"

        val = data[field_name]
        if expected_type is bool:
            if type(val) is not bool:
                return False, f"字段 '{field_name}' 期望 bool，实际为 {type(val).__name__}"
        elif not isinstance(val, expected_type):
            return False, f"字段 '{field_name}' 期望 {expected_type.__name__}，实际为 {type(val).__name__}"

        if not allow_empty:
            if expected_type is str and not val.strip():
                return False, f"字段 '{field_name}' 不能为空字符串"
            if expected_type is list and len(val) == 0:
                return False, f"字段 '{field_name}' 不能为空列表"

    return True, ""


class OpenAIRelayLLM:
    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        use_json_object_mode: bool = True,
    ) -> None:
        resolved_key = api_key or os.environ.get("RELAY_API_KEY") or os.environ.get("OPENAI_API_KEY")
        resolved_url = base_url or os.environ.get("RELAY_BASE_URL") or os.environ.get("OPENAI_BASE_URL")

        self.client = OpenAI(
            api_key=resolved_key,
            base_url=resolved_url,
            timeout=timeout,
        )
        self.model = model
        self.max_retries = max_retries
        self.use_json_object_mode = use_json_object_mode

    def _call_chat(self, system_instruction: str, prompt: str) -> str:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": prompt},
            ],
        }
        # 中转站若不支持 response_format，可将 use_json_object_mode 设为 False，靠 Prompt + 本地解析兜底
        if self.use_json_object_mode:
            kwargs["response_format"] = {"type": "json_object"}

        for transport_attempt in range(1, 3):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except (APITimeoutError, APIError) as exc:
                if transport_attempt == 2:
                    raise RuntimeError(f"中转站请求失败: {exc}") from exc
                time.sleep(1.0 * transport_attempt)
        return ""

    def generate_validated_json(
        self,
        system_instruction: str,
        prompt: str,
        schema_hint: Dict[str, Any],
        field_specs: Dict[str, tuple[type, bool]],
    ) -> OpenAIResponse:
        last_error = ""
        schema_text = json.dumps(schema_hint, ensure_ascii=False, indent=2)
        base_prompt = (
            f"{prompt}\n\n"
            f"请严格输出合法 JSON 对象，字段结构必须符合以下 Schema：\n{schema_text}"
        )
        current_prompt = base_prompt

        for _ in range(self.max_retries + 1):
            try:
                raw_text = self._call_chat(system_instruction=system_instruction, prompt=current_prompt)
            except RuntimeError as exc:
                return OpenAIResponse(ok=False, error=str(exc))

            parsed = _extract_json_object(raw_text)
            if not parsed.ok or parsed.data is None:
                last_error = parsed.error
            else:
                valid, err = _validate_fields(parsed.data, field_specs)
                if valid:
                    return OpenAIResponse(ok=True, data=parsed.data)
                last_error = err

            current_prompt = (
                f"{base_prompt}\n\n"
                f"[上一次输出未通过校验：{last_error}。请修正后仅输出合法的 JSON 对象。]"
            )

        return OpenAIResponse(ok=False, error=f"连续校验失败（已重试 {self.max_retries} 次）：{last_error}")

