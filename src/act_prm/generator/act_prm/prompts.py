"""
Prompt formats for Act-PRM "prompt reversal".

The core trick: we normally sample a thought then an action (state -> thought ->
action). To infer the thought *behind* a logged action, we reverse the prompt —
show the action first, then continue from an open ``<thought>`` tag — seeded with
one worked few-shot example of the reversed (action-then-thought) format.
"""

THOUGHT_BOS, THOUGHT_EOS = "<thought>", "</thought>"

ACT_PRM_SYSTEM_PROMPT = (
    "You are a helpful assistant that infers reasoning thoughts behind your own observed actions."
)

# One compact worked example that seeds the action-then-thought (reversal) format.
FEWSHOT: list[dict[str, str]] = [
    {
        "role": "user",
        "content": (
            "Here is the question : What was the company's total revenue growth in 2024?, "
            "Here are the companies name in the database to query for : acme"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '<tool_call>\n{"name": "get_descriptions", "arguments": {"company_name": "acme"}}\n</tool_call>\n\n'
            f"{THOUGHT_BOS}\nI need revenue figures for acme. First I should see which tables exist "
            f"for this company, so I'll list the available table descriptions.\n{THOUGHT_EOS}"
        ),
    },
]

FEWSHOT_TRANSITION = "Great! Now do the same for the next task:\n\n## Next Task:\n\n"

# "reflect" style: each thought first notes, concisely, what the latest tool result showed that
# matters for the task, then why the action comes next. With older tool results hidden from the
# context, these notes are what carries the facts forward.
REFLECT_SYSTEM_PROMPT = (
    "You are a helpful assistant that infers the reasoning behind your own observed actions. Older "
    "tool results are hidden from you, so your thoughts are your only record of them. After each "
    "action, write a concise thought (one to three short sentences): first note what the latest "
    "tool result showed that matters for the task (key facts and values, or that nothing useful came "
    "back), then why this action is the next step."
)

REFLECT_FEWSHOT: list[dict[str, str]] = [
    {
        "role": "user",
        "content": (
            "Here is the company information:\n\nCompany: Lakeside Bakery\nDescription: A bakery and cafe "
            "in Madison, Wisconsin.\nNAICS: 311811\nAnnual Revenue: 1200000\nNumber of Employees: 14\n\n"
            "Question: Is general liability in appetite for this business?"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '<tool_call>\n{"name": "list_tables", "arguments": {}}\n</tool_call>\n\n'
            f"{THOUGHT_BOS}\nNo results yet; the business is NAICS 311811 in WI. I'll list the tables to "
            f"find where appetite is stored.\n{THOUGHT_EOS}"
        ),
    },
    {
        "role": "tool",
        "content": '["naics_table_2022", "small_business_insurance_appetite", "small_business_lobs", "states"]',
    },
    {
        "role": "assistant",
        "content": (
            '<tool_call>\n{"name": "read_query", "arguments": {"query": "SELECT lob, appetite FROM '
            "small_business_insurance_appetite WHERE naics = 311811 AND state = 'WI'\"}}\n</tool_call>\n\n"
            f"{THOUGHT_BOS}\nAppetite is in small_business_insurance_appetite. I'll query it for NAICS 311811 "
            f"in WI.\n{THOUGHT_EOS}"
        ),
    },
    {"role": "tool", "content": '[{"lob": "general liability", "appetite": "Yes"}, {"lob": "property", "appetite": "Qualified"}]'},
    {
        "role": "assistant",
        "content": (
            '<tool_call>\n{"name": "get_underwriting_guidelines", "arguments": {}}\n</tool_call>\n\n'
            f"{THOUGHT_BOS}\nFor 311811 in WI, general liability is Yes and property is Qualified. I'll check "
            f"the guidelines for conditions before answering.\n{THOUGHT_EOS}"
        ),
    },
]

THOUGHT_PROMPT_STYLES = ("default", "reflect")


def build_thought_prompt_messages(
    state_messages: list[dict[str, str]],
    target_action: str,
    committed: list[str],
    use_fewshot: bool = True,
    style: str = "default",
) -> list[dict[str, str]]:
    """Reversal prompt (as a message list): few-shot seed + prior turns rendered
    as action-then-thought (using the already-committed thoughts) + the target
    action shown first, with the final assistant turn left open right after
    ``<thought>\\n`` so the model continues into the thought.

    ``style="reflect"`` asks each thought to note concisely what the latest tool result showed, then
    why the action comes next, with an insurance few-shot example in that style.

    Tokenize with ``continue_final_message=True``.
    """
    if style not in THOUGHT_PROMPT_STYLES:
        raise ValueError(f"style must be one of {THOUGHT_PROMPT_STYLES}, got {style!r}")
    system = REFLECT_SYSTEM_PROMPT if style == "reflect" else ACT_PRM_SYSTEM_PROMPT
    msgs: list[dict[str, str]] = [{"role": "system", "content": system}]
    if use_fewshot:
        msgs += [dict(m) for m in (REFLECT_FEWSHOT if style == "reflect" else FEWSHOT)]
    body = [dict(m) for m in state_messages if m["role"] != "system"]
    a_i = 0
    for m in body:
        if m["role"] == "assistant" and a_i < len(committed):
            m["content"] = f"{m['content']}\n\n{THOUGHT_BOS}\n{committed[a_i]}\n{THOUGHT_EOS}"
            a_i += 1
    if body and use_fewshot:
        body[0]["content"] = FEWSHOT_TRANSITION + body[0]["content"]
    msgs += body
    msgs.append({"role": "assistant", "content": f"{target_action}\n\n{THOUGHT_BOS}\n"})
    return msgs


def build_scoring_messages(
    system_prompt: str,
    state_messages: list[dict[str, str]],
    thought: str,
    target_action: str,
) -> list[dict[str, str]]:
    """Natural-order scoring context: state, thought, then action — under the
    task's *original* system prompt (not the reversal system prompt). Used to
    score p(x | s, z)."""
    return (
        [{"role": "system", "content": system_prompt}]
        + [m for m in state_messages if m["role"] != "system"]
        + [{"role": "assistant", "content": f"{thought}\n\n{target_action}"}]
    )


def build_thought_prefix_messages(
    system_prompt: str,
    state_messages: list[dict[str, str]],
    thought: str,
) -> list[dict[str, str]]:
    """The (state + thought) prefix, without the action — used to locate the
    action-token boundary when computing p(x | s, z)."""
    return (
        [{"role": "system", "content": system_prompt}]
        + [m for m in state_messages if m["role"] != "system"]
        + [{"role": "assistant", "content": thought}]
    )
