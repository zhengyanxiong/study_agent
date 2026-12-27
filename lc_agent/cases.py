"""批量回归用例和独立于模型自评的结果检查。"""

import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    goal: str = Field(min_length=1)
    documents: list[str] = Field(default_factory=list)
    contains: list[str] = Field(default_factory=list)
    max_searches: int | None = Field(default=None, ge=0)
    expect_success: bool = True


def load_cases(path: Path) -> list[Case]:
    cases = TypeAdapter(list[Case]).validate_json(path.read_bytes())
    ids = {case.id.lower() for case in cases}
    if not cases or "summary" in ids or len(ids) != len(cases):
        raise ValueError("用例列表不能为空，id 必须唯一且不能为 summary")
    return cases


def cache_stats(calls):
    """按服务端上报的输入 token 加权，缺少缓存计数的请求不进入分母。"""
    requests = measured = tokens = hits = 0
    for call in calls:
        if call.get("kind") != "chat":
            continue
        requests += 1
        output = call.get("output")
        usage = output.get("usage") if isinstance(output, dict) else None
        if not isinstance(usage, dict):
            continue
        total = usage.get("prompt_tokens")
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if cached is None:
            cached = usage.get("prompt_cache_hit_tokens")
        if type(total) is not int or type(cached) is not int or not 0 <= cached <= total:
            continue
        measured += 1
        tokens += total
        hits += cached
    return dict(requests=requests, measured=measured, prompt_tokens=tokens,
                cached_tokens=hits, uncached_tokens=tokens - hits,
                hit_rate=round(hits / tokens, 6) if tokens else None)


def check_case(case, state, calls):
    attempts = [item for item in state.trajectory if item.get("tool") == "search_docs"]
    searches = [item for item in attempts if not item.get("retrieval")]
    docs = set()
    for item in searches:
        docs.update(re.findall(r"^\[([A-Z]+-[A-Z0-9-]+)\]", item["observation"], re.M))
    failures = []
    if state.success != case.expect_success:
        failures.append(f"预期 success={case.expect_success}，实际 {state.status}")
    if state.llm_errors or any(t["observation"].startswith("[Tool Error") for t in state.trajectory):
        failures.append("发生模型降级或工具异常")
    if case.max_searches is not None and len(searches) > case.max_searches:
        failures.append(f"检索次数超过 {case.max_searches}")
    for doc in case.documents:
        if doc not in docs:
            failures.append(f"缺少文档 {doc}")
    for word in case.contains:
        if word not in (state.final_answer or ""):
            failures.append(f"答案缺少 {word}")
    return dict(id=case.id, passed=not failures, failures=failures, status=state.status,
                trials=state.trial, searches=len(searches), documents=sorted(docs),
                search_requests=len(attempts),
                search_cache_hits=sum(item.get("retrieval") == "cache" for item in attempts),
                blocked_searches=sum(item.get("retrieval") == "blocked" for item in attempts),
                requests=dict(Counter(c["kind"] for c in calls)),
                kv_cache=dict(all_chat=cache_stats(calls),
                              react_step=cache_stats(c for c in calls if c.get("stage") == "react_step")))
