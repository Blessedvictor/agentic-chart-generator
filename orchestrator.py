import json
from llm_client import generate_text, MODEL_NAME

ALLOWED_ACTIONS = {
    "answer",
    "chart",
    "answer_and_chart",
    "clarify",
}


def extract_json(response: str) -> dict:
    """
    Extract a JSON object from Gemini's response.
    """
    decoder = json.JSONDecoder()
    start = response.find("{")
    if start == -1:
        raise ValueError(
            "The orchestrator did not return JSON."
        )
    result, _ = decoder.raw_decode(
        response[start:]
    )
    if not isinstance(result, dict):
        raise ValueError(
            "Expected a JSON object."
        )
    return result


def decide_action(
    user_request: str,
    model: str = MODEL_NAME,
) -> dict:
    """
    Ask Gemini to choose one of the allowed orchestrator workflows
    and return a validated structured decision.
    """
    prompt = f"""You are an AI orchestrator for a Coffee Sales Analyst & Chart Generator.
Decide which workflow matches the user's request.

Allowed actions:
- "answer": User only wants a numeric answer, summary, or text explanation from the coffee sales data.
- "chart": User only wants a chart/visualization generated.
- "answer_and_chart": User wants both a data answer AND a chart.
- "clarify": The request is unclear, unrelated to coffee sales, or missing essential details.

User request:
{user_request}

Return ONLY a valid JSON object with these exact keys:
{{
    "action": "answer" | "chart" | "answer_and_chart" | "clarify",
    "analysis_question": "Question for the data analyst (empty string if not needed)",
    "chart_instruction": "Instruction for the chart generator (empty string if not needed)",
    "message": "Clarifying question for the user when action is clarify (empty string otherwise)"
}}
"""
    response = generate_text(
        prompt=prompt,
        model=model,
    )
    decision = extract_json(response)

    action = str(decision.get("action", "")).strip()
    if action not in ALLOWED_ACTIONS:
        raise ValueError(
            f"Unsupported orchestrator action: {action!r}. "
            f"Allowed actions: {sorted(ALLOWED_ACTIONS)}"
        )

    return {
        "action": action,
        "analysis_question": str(decision.get("analysis_question", "")).strip(),
        "chart_instruction": str(decision.get("chart_instruction", "")).strip(),
        "message": str(decision.get("message", "")).strip(),
    }
