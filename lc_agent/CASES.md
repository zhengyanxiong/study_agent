# 对比 LangChain 的多轮执行

在仓库根目录运行。单次查询用 `--trace` 开启记录，批跑自动开启。批跑示例开放完整工具集。

```bash
python -m lc_agent '重启后为什么重复消费？' --docs-only --trace --verbose
python -m lc_agent --cases lc_agent/cases.json --model deepseek-flash --json
```

在线运行使用现有模型配置，会产生调用费用。加 `--offline` 可先验证本地检索和断言，此时没有聊天或远程嵌入请求，`calls` 为空。通用 Agent 能用 `run_python` 在本机执行代码，仅在受控环境中使用。

## 添加用例

在 [cases.json](cases.json) 的数组里增加一项，或另存一份文件传给 `--cases`。

```json
{
  "id": "memory-incident",
  "goal": "上下文溢出对应哪次故障？",
  "documents": ["INC-305"],
  "contains": ["INC-305", "摘要"],
  "max_searches": 2,
  "expect_success": true
}
```

只有 id 和 goal 必填。id 由字母、数字、下划线、连字符组成，不能重复或使用 summary。documents 检查所有轮次实际召回过的编号，contains 逐字检查最终输出，max_searches 限制全程检索次数。缺省要求任务成功。模型降级或工具异常也会判失败。每例重置记忆，同一进程复用向量索引。用例失败后继续下一条，整批存在失败时退出码为 1。

## 查记录

每次运行在项目根目录的 `.agent-runs/<时间-随机编号>/` 新建目录，终端打印实际路径。批跑先看 `summary.json` 的 passed、failures、documents 和 requests，再打开 `<id>.json`。单次运行打开 `single.json`。

- `calls` 按 seq 排序，每次同步请求（含重试）独立记录。按 trial、stage、step 对照 plan、react_step、execute_action、evaluate、reflect。编号直查或缓存命中可能没有嵌入请求。
- `input` 和 `output` 保存请求与响应正文。聊天看 messages、tools 和 choices，嵌入看 input 和 data。网络异常时检查 error，HTTP 异常看 http_status。没有模型请求的工具步骤看 `state.trajectory`。
- `state.draft_answer` 是最后一轮草稿，`state.final_answer` 是交付文本。模型实际收到的上下文仍受 Agent 的裁剪规则约束。

记录不包含 HTTP 请求头。已忽略输出目录并遮盖已配置的常用密钥，但提示词、文档、工具参数、模型回复和向量仍可能敏感或占用大量磁盘，分享前请检查并按需清理。

## 比较 KV Cache

每条用例的 `summary.kv_cache` 同时写入批次的 `summary.json`。以 `all_chat` 看全部聊天调用，以 `react_step` 单独看连续决策。嵌入请求不计入。服务返回的 `prompt_tokens_details.cached_tokens` 优先，缺失时读取 `prompt_cache_hit_tokens`。

- `requests` 包含重试。只有报告了有效缓存计数的 `measured` 次请求参与 token 汇总。没有可计算的输入时 `hit_rate` 为 null，明确报告零命中时为 0。
- 跨用例用总 cached_tokens 除以总 prompt_tokens。一起对照 uncached_tokens、检索次数和验收结果，避免把任务路径变化当作缓存收益。仅凭缓存命中无法确定命中了哪段文本。

## 区分检索请求与实际检索

- `search_requests` 统计进入检索调度的请求，`searches` 统计实际调用工具的次数。原有 `max_searches` 仍限制实际调用。对比模型决策时同时查看两者。
- `search_cache_hits` 统计同一任务内复用相同查询结果或已知故障编号的次数。过滤条件必须兼容。检索未命中、工具出错均不写入缓存。这里与索引缓存、模型 KV Cache 分开计算。
- `blocked_searches` 表示已有先前轮次的知识库证据，评估未指出补查缺口时拦下的请求。换词的语义查询仍可能实际检索到重复文档，查看轨迹中“无新增文档”的提示。
- `state.evidence.documents` 记录文档原文、元数据、首次命中的查询及轮次。重试时只将先前轮次的文档作为固定上下文。若仅需修订或补交答案，`plan_source` 为 `reuse`，跳过反思与重新规划，直接要求提交后再次验收。
