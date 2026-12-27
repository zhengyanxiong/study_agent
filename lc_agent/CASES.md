# 对比 LangChain 的多轮执行

在仓库根目录运行。单次查询用 `--trace` 开启记录，批跑自动开启。下面的命令限定为知识库检索和提交答案。

```bash
python -m lc_agent '重启后为什么重复消费？' --docs-only --trace --verbose
python -m lc_agent --cases lc_agent/cases.json --docs-only --json
```

在线运行使用现有模型配置，会产生调用费用。加 `--offline` 可先验证本地检索和断言，此时没有聊天或远程嵌入请求，`calls` 为空。去掉 `--docs-only` 可测试通用 Agent，它能用 `run_python` 在本机执行代码，仅在受控环境中使用。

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
