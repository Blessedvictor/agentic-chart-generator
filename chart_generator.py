import re
from pathlib import Path
import pandas as pd
from llm_client import generate_text

# Model used for chart generation
MODEL_NAME = "gemini-3.8-flash"


def build_chart_prompt(
    instruction: str,
    df: pd.DataFrame,
    output_path: str,
) -> str:
    """
    Build the prompt that instructs Gemini
    to generate Matplotlib chart code.
    """
    # Describe the DataFrame columns and their data types
    schema = "\n".join(
        f"- {column}: {dtype}"
        for column, dtype in df.dtypes.items()
    )

    # Show a small sample of the dataset
    sample = df.head(3).to_string(index=False)

    prompt = f"""You are an expert Python data visualization developer.
Your task is to generate Python code using matplotlib
to visualize the supplied DataFrame.

The DataFrame is already loaded as `df` with the following schema:
{schema}

Sample rows from `df`:
{sample}

User instruction:
{instruction}

Requirements:
- Use `df` directly (do not reload any CSV file).
- Only import `pandas` and `matplotlib.pyplot` (do NOT import `os`, `sys`, `pathlib`, `subprocess`, or any other module; assume the `outputs` folder already exists).
- Use matplotlib (and pandas if needed) to create a clean, readable chart with a title and axis labels.
- Save the chart to "{output_path}" using `plt.savefig("{output_path}", bbox_inches="tight")` and close the figure with `plt.close()`.
- Return ONLY the Python code wrapped inside <execute_python> and </execute_python> tags.
"""
    return prompt


def generate_chart_code(
    instruction: str,
    df: pd.DataFrame,
    output_path: str,
    model: str = MODEL_NAME,
) -> str:
    """
    Ask Gemini to generate Matplotlib code and extract it
    from the <execute_python> tags.
    """
    prompt = build_chart_prompt(
        instruction=instruction,
        df=df,
        output_path=output_path,
    )

    response = generate_text(
        prompt=prompt,
        model=model,
    )

    match = re.search(
        r"<execute_python>([\s\S]*?)</execute_python>",
        response,
    )
    if not match:
        raise ValueError(
            "Could not find <execute_python> code block in model response."
        )

    return match.group(1).strip()
