import json
import re
import pandas as pd
from llm_client import (
    generate_with_image,
    MODEL_NAME,
)


def _extract_feedback(response_without_code: str) -> str:
    """Parse the JSON feedback string from the reflection response."""
    fence_match = re.search(
        r"```(?:json)?\s*(\{[\s\S]*?\})\s*```",
        response_without_code,
    )
    json_text = (
        fence_match.group(1)
        if fence_match
        else None
    )

    if not json_text:
        brace_match = re.search(r"\{[\s\S]*\}", response_without_code)
        if brace_match:
            json_text = brace_match.group(0)

    if json_text:
        try:
            parsed = json.loads(json_text)
            if isinstance(parsed, dict) and "feedback" in parsed:
                return str(parsed["feedback"]).strip()
        except json.JSONDecodeError:
            pass

    raise ValueError(
        "Could not parse JSON feedback object from reflection response."
    )


def reflect_on_chart(
    chart_path: str,
    instruction: str,
    df: pd.DataFrame,
    code_v1: str,
    output_path: str,
    model: str = MODEL_NAME,
) -> tuple[str, str]:
    """
    Examine Chart V1 and its original code.
    Return:
        feedback: Reflection on the first chart.
        code_v2: Improved Python code wrapped in tags.
    """
    # Describe available dataset columns
    schema = "\n".join(
        f"- {column}: {dtype}"
        for column, dtype in df.dtypes.items()
    )

    sample = df.head(3).to_string(index=False)

    # Build reflection prompt
    prompt = f"""You are a senior data visualization expert.
Examine both the attached chart image (Chart V1) and the Python code that produced it.

User instruction:
{instruction}

DataFrame schema (`df` is already loaded):
{schema}

Sample rows from `df`:
{sample}

Original Python code (Code V1):
```python
{code_v1}
```

Evaluate Chart V1 and Code V1 against these criteria:
1. Chart type: Is the chart type optimal for the user's instruction?
2. Labels & annotations: Are the title, subtitle/context, axis labels, tick formatting, and value annotations clear and complete?
3. Colours & contrast: Are colours visually appealing, accessible, and well-contrasted?
4. Readability: Is the layout uncluttered, with clean spacing, readable font sizes, and no overlapping text?
5. Accuracy: Does the code compute the numbers accurately from `df`?

Provide your response in EXACTLY two parts:

Part 1 — A JSON object containing your concise critique and specific improvements:
```json
{{
    "feedback": "Your structured reflection explaining what works and what should be improved."
}}
```

Part 2 — Improved Python code wrapped in <execute_python> and </execute_python> tags:
- Use `df` directly (do not reload any CSV file).
- Only import `pandas` and `matplotlib.pyplot` (do NOT import `os`, `sys`, `pathlib`, `subprocess`, or any other module).
- Save the improved chart to "{output_path}" using `plt.savefig("{output_path}", bbox_inches="tight")` and close with `plt.close()`.
- Return the improved code inside <execute_python> and </execute_python> tags.
"""

    response = generate_with_image(
        prompt=prompt,
        image_path=chart_path,
        model=model,
    )

    code_match = re.search(
        r"<execute_python>[\s\S]*?</execute_python>",
        response,
    )
    if not code_match:
        raise ValueError(
            "Could not find <execute_python> code block in reflection response."
        )

    code_v2 = code_match.group(0).strip()
    response_without_code = response[:code_match.start()] + response[code_match.end():]
    feedback = _extract_feedback(response_without_code)

    return feedback, code_v2
