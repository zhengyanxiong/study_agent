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
            "只规划用户明确要求的交付物，遵守给出的工具和步数限制。简单问答只需检索和提交。"
            "不得自行增加现场取证、穷举文档、查路径时间或外部接口等要求。根据上轮反馈调整策略。\n\n"
            "历史记忆：\n{memories}\n\n"
            "用户目标：{goal}",
        ),
    ]
)

ACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        (
            "human",
            "阶段：单步决策（ReAct）\n"
            "请决定下一步：只调用一个工具。args 只放执行该工具所需的最小参数，"
            "不要把大段报告或完整代码塞进去。\n"
            "已有用户要求的字段就立即调用 finish。知识库复盘优先使用模块和类型过滤，"
            "引用文档编号，按原文区分历史事实与推断。重复命中同一编号不增加证据。"
            "最后一步提交现有结果，缺失内容标明未知，禁止编造。\n"
            "在调用工具之前，先用一句话说明这一步的思考。\n\n"
            "用户目标：{goal}\n"
            "历史反思：\n{reflections}\n\n"
            "当前计划：\n{plan}\n\n"
            "已执行轨迹：\n{trajectory}\n\n"
            "当前轮次：trial {trial}/{max_trials}，本轮第 {step}/{max_steps} 步",
        ),
    ]
)

EVALUATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        (
            "human",
            "阶段：结果评估（Evaluate）\n"
            "仅按用户原始目标、限制和实际工具证据验收。知识库条目为完整正文，同一编号只算一份证据。"
            "只要满足请求，不得因计划附加项、未穷举、缺少未要求的元数据或现场核查而拒绝。"
            "若关键结论无依据、遗漏必要字段或违反用户限制则拒绝。通过时忠实保留草稿中的编号和事实；"
            "若不通过，feedback 必须指出缺什么、下一轮怎么改。需要补查知识库时在 missing_evidence 列出具体缺口，"
            "需要其他工具时设 needs_other_tools 为 true。已有原文足以作答而仅缺答案或需要改写时，两项分别填 [] 和 false。\n\n"
            "用户目标：{goal}\n"
            "参考计划（不作为验收条件）：\n{plan}\n\n"
            "执行轨迹：\n{trajectory}\n\n"
            "模型草稿答案：{draft_answer}\n",
        ),
    ]
)

REFLECT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_INSTRUCTION),
        (
            "human",
            "阶段：失败反思（Reflect）\n"
            "请提炼一条可执行的改进策略，具体到动作，避免下一轮重复同样的错误。\n\n"
            "用户目标：{goal}\n"
            "本轮失败反馈：{feedback}\n"
            "本轮轨迹：\n{trajectory}\n",
        ),
    ]
)
