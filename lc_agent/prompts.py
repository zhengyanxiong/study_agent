"""提示词模板。

用 ChatPromptTemplate 而不是拼字符串的好处很有限，主要是变量缺失会直接报
KeyError，以及在 notebook 里能单独 render 出来看。真正省事的是工具的
schema 和结构化输出，不在这一层。
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

SYSTEM_INSTRUCTION = "你是一个严谨、务实的个人开发助手。结论要有依据，拿不准就继续取证。"

PLAN_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        (
            "human",
            "阶段：计划（Plan）\n"
            "用户目标：{goal}\n"
            "历史记忆：\n{memories}\n\n"
            "请把目标拆成 2-5 个可执行步骤，步骤要具体、可验证，"
            "并说明每一步要拿到什么证据。",
        ),
    ]
)

ACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        (
            "human",
            "阶段：单步决策（ReAct）\n"
            "用户目标：{goal}\n"
            "当前轮次：trial {trial}/{max_trials}，本轮第 {step}/{max_steps} 步\n"
            "当前计划：\n{plan}\n\n"
            "已执行轨迹：\n{trajectory}\n\n"
            "历史反思：\n{reflections}\n\n"
            "请决定下一步：只调用一个工具。args 只放执行该工具所需的最小参数，"
            "不要把大段报告或完整代码塞进去。\n"
            "若已有足够信息可以回答，调用 finish。不要重复已经执行过且没有新信息的动作。\n"
            "在调用工具之前，先用一句话说明这一步的思考。",
        ),
    ]
)

EVALUATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        (
            "human",
            "阶段：结果评估（Evaluate）\n"
            "用户目标：{goal}\n"
            "计划：\n{plan}\n\n"
            "执行轨迹：\n{trajectory}\n\n"
            "模型草稿答案：{draft_answer}\n\n"
            "请判断当前结果是否足以完成目标。若通过，给出可直接交付给用户的 final_answer；"
            "若不通过，feedback 必须指出缺什么、下一轮怎么改。",
        ),
    ]
)

REFLECT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        (
            "human",
            "阶段：失败反思（Reflect）\n"
            "用户目标：{goal}\n"
            "本轮失败反馈：{feedback}\n"
            "本轮轨迹：\n{trajectory}\n\n"
            "请提炼一条可执行的改进策略，具体到动作，避免下一轮重复同样的错误。",
        ),
    ]
)
